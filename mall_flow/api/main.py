"""API网关主模块"""

import asyncio
import time
import threading
import json
from typing import List, Dict, Optional, Any, Set
from datetime import datetime, timedelta
import zmq
import msgpack
import duckdb
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from contextlib import asynccontextmanager

from ..utils import get_logger, config_manager, Timer, MetricsLogger


# Pydantic模型
class HealthResponse(BaseModel):
    ok: bool
    timestamp: float
    ducks: str
    services: Dict[str, str]


class MetricsResponse(BaseModel):
    timestamp: float
    total_people: int
    active_tracks: int
    avg_velocity: float
    cross_camera_tracks: int


class HotspotData(BaseModel):
    x: float
    y: float
    density: float


class ResidenceEventData(BaseModel):
    global_id: int
    location: Dict[str, float]  # {"x": float, "y": float}
    duration: float
    area: str


class AnalyticsData(BaseModel):
    timestamp: float
    metrics: MetricsResponse
    hotspots: List[HotspotData]
    flow_directions: Dict[str, int]
    residence_events: List[ResidenceEventData]
    heatmaps: Dict[str, str]  # base64编码的图像


class HistoryQuery(BaseModel):
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    camera_ids: Optional[List[str]] = None
    global_ids: Optional[List[int]] = None


class WebSocketManager:
    """WebSocket连接管理器"""
    
    def __init__(self):
        self.active_connections: Set[WebSocket] = set()
        self.logger = get_logger("websocket_manager")
    
    async def connect(self, websocket: WebSocket) -> None:
        """接受WebSocket连接"""
        await websocket.accept()
        self.active_connections.add(websocket)
        self.logger.info(f"WebSocket连接已建立，当前连接数: {len(self.active_connections)}")
    
    def disconnect(self, websocket: WebSocket) -> None:
        """断开WebSocket连接"""
        self.active_connections.discard(websocket)
        self.logger.info(f"WebSocket连接已断开，当前连接数: {len(self.active_connections)}")
    
    async def send_personal_message(self, message: str, websocket: WebSocket) -> None:
        """发送个人消息"""
        try:
            await websocket.send_text(message)
        except Exception as e:
            self.logger.error(f"发送WebSocket消息失败: {e}")
            self.disconnect(websocket)
    
    async def broadcast(self, message: str) -> None:
        """广播消息给所有连接"""
        if not self.active_connections:
            return
        
        disconnected = set()
        for connection in self.active_connections.copy():
            try:
                await connection.send_text(message)
            except Exception as e:
                self.logger.error(f"广播消息失败: {e}")
                disconnected.add(connection)
        
        # 清理断开的连接
        for connection in disconnected:
            self.disconnect(connection)


class APIGateway:
    """API网关"""
    
    def __init__(self, zmq_uri: str = "ipc:///tmp/mall.zmq", db_path: str = "./data/mall.duckdb"):
        self.zmq_uri = zmq_uri
        self.db_path = db_path
        self.logger = get_logger("api_gateway")
        self.metrics_logger = MetricsLogger("api_gateway")
        
        # WebSocket管理器
        self.websocket_manager = WebSocketManager()
        
        # 数据库连接
        self.db_conn: Optional[duckdb.DuckDBPyConnection] = None
        
        # ZMQ
        self.zmq_context = zmq.Context()
        self.zmq_subscriber = self.zmq_context.socket(zmq.SUB)
        
        # 最新数据缓存
        self.latest_analytics: Optional[Dict[str, Any]] = None
        self.latest_update_time = 0.0
        self.latest_detections: Dict[str, Any] = {}
        self.latest_frames: Dict[str, Any] = {}
        
        # 运行控制
        self.running = False
        self.data_thread: Optional[threading.Thread] = None
        
        # 统计
        self.total_messages_received = 0
        self.websocket_broadcasts = 0
    
    def start(self) -> None:
        """启动API网关"""
        self.logger.info("启动API网关")
        
        # 初始化数据库
        self._setup_database()
        
        # 连接ZMQ - 订阅多个话题
        self.zmq_subscriber.connect(self.zmq_uri)
        self.zmq_subscriber.setsockopt(zmq.SUBSCRIBE, b"detections.")
        self.zmq_subscriber.setsockopt(zmq.SUBSCRIBE, b"tracks.")
        self.zmq_subscriber.setsockopt(zmq.SUBSCRIBE, b"frame.")  # 注意：是frame不是frames
        
        # 订阅坐标数据
        try:
            coord_uri = self.zmq_uri.replace("mall.zmq", "coordinates.zmq")
            self.zmq_coord_subscriber = self.zmq_context.socket(zmq.SUB)
            self.zmq_coord_subscriber.connect(coord_uri)
            self.zmq_coord_subscriber.setsockopt(zmq.SUBSCRIBE, b"coordinates.")
        except:
            self.zmq_coord_subscriber = None
        
        # 如果有analytics服务，也订阅
        try:
            analytics_uri = self.zmq_uri.replace("mall.zmq", "analytics.zmq")
            analytics_sub = self.zmq_context.socket(zmq.SUB)
            analytics_sub.connect(analytics_uri)
            analytics_sub.setsockopt(zmq.SUBSCRIBE, b"analytics.results")
        except:
            pass
        
        # 启动数据接收线程
        self.running = True
        self.data_thread = threading.Thread(
            target=self._data_loop,
            daemon=True
        )
        self.data_thread.start()
        
        self.logger.info("API网关已启动")
    
    def stop(self) -> None:
        """停止API网关"""
        self.logger.info("停止API网关")
        
        self.running = False
        
        if self.data_thread:
            self.data_thread.join(timeout=5.0)
        
        # 关闭数据库
        if self.db_conn:
            self.db_conn.close()
        
        # 关闭ZMQ
        self.zmq_subscriber.close()
        self.zmq_context.term()
        
        self.logger.info("API网关已停止")
    
    def _setup_database(self) -> None:
        """设置数据库连接"""
        try:
            # 使用只读连接避免锁冲突
            self.db_conn = duckdb.connect(self.db_path, read_only=True)
            self.logger.info("数据库只读连接已建立")
        except Exception as e:
            self.logger.error(f"数据库连接失败: {e}")
            # 如果只读连接失败，尝试创建临时连接
            try:
                # 创建新的临时数据库路径
                import tempfile
                temp_db = tempfile.mktemp(suffix='.duckdb')
                self.db_conn = duckdb.connect(temp_db)
                self.logger.warning(f"使用临时数据库: {temp_db}")
            except Exception as e2:
                self.logger.error(f"临时数据库创建失败: {e2}")
                self.db_conn = None
    
    def _data_loop(self) -> None:
        """数据接收循环"""
        while self.running:
            try:
                # 检查常规数据
                if self.zmq_subscriber.poll(timeout=100):
                    parts = self.zmq_subscriber.recv_multipart(zmq.NOBLOCK)
                    if len(parts) < 2:
                        continue
                    topic, data = parts[0], parts[1]
                    topic_str = topic.decode()
                    
                    try:
                        message_data = msgpack.unpackb(data, strict_map_key=False)
                        self.total_messages_received += 1
                    except (msgpack.exceptions.ExtraData, ValueError) as e:
                        self.logger.warning(f"消息解包失败 {topic_str}: {e}")
                        continue
                    
                    # 根据话题类型处理数据
                    if topic_str.startswith("detections."):
                        camera_id = topic_str.split(".", 1)[1]
                        self.latest_detections[camera_id] = message_data
                        self._broadcast_data("detection_update", {
                            "camera_id": camera_id,
                            "detections": message_data.get("detections", [])
                        })
                    
                    elif topic_str.startswith("tracks."):
                        camera_id = topic_str.split(".", 1)[1]
                        tracks = message_data.get("tracks", [])
                        
                        # 转换bbox到位置点
                        positions = []
                        for track in tracks:
                            if "bbox" in track:
                                bbox = track["bbox"]
                                # 计算bbox中心点
                                center_x = (bbox[0] + bbox[2]) / 2
                                center_y = (bbox[1] + bbox[3]) / 2
                                
                                # 创建位置数据 (简化版，暂时使用像素坐标)
                                position = {
                                    "global_id": track.get("track_id", 0),
                                    "x": center_x / 10,  # 简单缩放到地图坐标
                                    "y": center_y / 10,
                                    "timestamp": track.get("timestamp", time.time()),
                                    "confidence": track.get("confidence", 0.0),
                                    "camera_id": camera_id
                                }
                                positions.append(position)
                        
                        if positions:
                            self._broadcast_data("trajectory_update", {
                                "camera_id": camera_id,
                                "positions": positions
                            })
                    
                    elif topic_str.startswith("frame."):
                        camera_id = topic_str.split(".", 1)[1]
                        # 存储帧数据，转换为base64格式供API使用
                        if "jpeg_data" in message_data:
                            import base64
                            frame_b64 = base64.b64encode(message_data["jpeg_data"]).decode('utf-8')
                            self.latest_frames[camera_id] = {
                                "timestamp": message_data.get("timestamp", time.time()),
                                "frame": frame_b64,
                                "width": message_data.get("width", 0),
                                "height": message_data.get("height", 0)
                            }
                        # 不广播帧数据，太大了
                    
                    elif topic_str == "analytics.results":
                        self.latest_analytics = message_data
                        self.latest_update_time = time.time()
                        self._broadcast_data("analytics_update", message_data)
                
                # 检查坐标数据
                if self.zmq_coord_subscriber and self.zmq_coord_subscriber.poll(timeout=100):
                    try:
                        parts = self.zmq_coord_subscriber.recv_multipart(zmq.NOBLOCK)
                        if len(parts) < 2:
                            continue
                        topic, data = parts[0], parts[1]
                        topic_str = topic.decode()
                        
                        try:
                            coord_data = msgpack.unpackb(data, strict_map_key=False)
                        except (msgpack.exceptions.ExtraData, ValueError) as e:
                            self.logger.warning(f"坐标消息解包失败 {topic_str}: {e}")
                            continue
                        
                        if topic_str.startswith("coordinates."):
                            camera_id = topic_str.split(".", 1)[1]
                            positions = coord_data.get("positions", [])
                            
                            # 直接使用世界坐标数据
                            if positions:
                                self._broadcast_data("trajectory_update", {
                                    "camera_id": camera_id,
                                    "positions": positions
                                })
                    except zmq.Again:
                        pass
                    except Exception as e:
                        self.logger.error(f"坐标数据接收异常: {e}")
                    
            except zmq.Again:
                continue
            except Exception as e:
                self.logger.error(f"数据接收异常: {e}")
    
    def _broadcast_data(self, data_type: str, data: Dict[str, Any]) -> None:
        """广播数据到WebSocket（线程安全）"""
        if hasattr(asyncio, '_get_running_loop'):
            try:
                loop = asyncio._get_running_loop()
                if loop:
                    asyncio.run_coroutine_threadsafe(
                        self._async_broadcast_data(data_type, data), loop
                    )
            except RuntimeError:
                # 没有运行的事件循环，跳过广播
                pass
    
    async def _async_broadcast_data(self, data_type: str, data: Dict[str, Any]) -> None:
        """异步广播数据到WebSocket"""
        try:
            message = json.dumps({
                "type": data_type,
                "data": data
            })
            await self.websocket_manager.broadcast(message)
            self.websocket_broadcasts += 1
        except Exception as e:
            self.logger.error(f"WebSocket广播失败: {e}")
    
    def get_latest_analytics(self) -> Optional[AnalyticsData]:
        """获取最新分析数据"""
        if not self.latest_analytics:
            return None
        
        try:
            data = self.latest_analytics
            
            metrics = MetricsResponse(
                timestamp=data["timestamp"],
                total_people=data["metrics"]["total_people"],
                active_tracks=data["metrics"]["active_tracks"],
                avg_velocity=data["metrics"]["avg_velocity"],
                cross_camera_tracks=data["metrics"]["cross_camera_tracks"]
            )
            
            hotspots = [
                HotspotData(x=h["x"], y=h["y"], density=h["density"])
                for h in data["hotspots"]
            ]
            
            residence_events = [
                ResidenceEventData(
                    global_id=e["global_id"],
                    location=e["location"],
                    duration=e["duration"],
                    area=e["area"]
                )
                for e in data["residence_events"]
            ]
            
            return AnalyticsData(
                timestamp=data["timestamp"],
                metrics=metrics,
                hotspots=hotspots,
                flow_directions=data["flow_directions"],
                residence_events=residence_events,
                heatmaps=data["heatmaps"]
            )
            
        except Exception as e:
            self.logger.error(f"分析数据解析失败: {e}")
            return None
    
    def query_history(self, query: HistoryQuery) -> Dict[str, Any]:
        """查询历史数据"""
        if not self.db_conn:
            raise HTTPException(status_code=500, detail="数据库连接未建立")
        
        try:
            # 构建查询条件
            conditions = []
            params = []
            
            if query.start_time:
                conditions.append("timestamp >= ?")
                params.append(query.start_time)
            
            if query.end_time:
                conditions.append("timestamp <= ?")
                params.append(query.end_time)
            
            if query.camera_ids:
                placeholders = ",".join(["?" for _ in query.camera_ids])
                conditions.append(f"camera_id IN ({placeholders})")
                params.extend(query.camera_ids)
            
            if query.global_ids:
                placeholders = ",".join(["?" for _ in query.global_ids])
                conditions.append(f"global_id IN ({placeholders})")
                params.extend(query.global_ids)
            
            where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""
            
            # 查询位置数据
            position_query = f"""
                SELECT global_id, x, y, camera_id, timestamp, confidence
                FROM positions
                {where_clause}
                ORDER BY timestamp DESC
                LIMIT 1000
            """
            
            positions = self.db_conn.execute(position_query, params).fetchall()
            
            # 查询轨迹数据
            trajectory_query = f"""
                SELECT global_id, start_time, end_time, duration, distance, velocity, cameras
                FROM trajectory_segments
                {where_clause.replace('timestamp', 'start_time')}
                ORDER BY start_time DESC
                LIMIT 100
            """
            
            trajectories = self.db_conn.execute(trajectory_query, params[:2]).fetchall()
            
            return {
                "positions": [
                    {
                        "global_id": row[0],
                        "x": row[1],
                        "y": row[2],
                        "camera_id": row[3],
                        "timestamp": row[4],
                        "confidence": row[5]
                    }
                    for row in positions
                ],
                "trajectories": [
                    {
                        "global_id": row[0],
                        "start_time": row[1],
                        "end_time": row[2],
                        "duration": row[3],
                        "distance": row[4],
                        "velocity": row[5],
                        "cameras": row[6]
                    }
                    for row in trajectories
                ]
            }
            
        except Exception as e:
            self.logger.error(f"历史数据查询失败: {e}")
            raise HTTPException(status_code=500, detail=f"查询失败: {str(e)}")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取API网关统计"""
        return {
            "total_messages_received": self.total_messages_received,
            "websocket_broadcasts": self.websocket_broadcasts,
            "active_websockets": len(self.websocket_manager.active_connections),
            "latest_update_time": self.latest_update_time,
            "has_db_connection": self.db_conn is not None
        }


# 创建API网关实例
gateway = APIGateway()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动
    env_config = config_manager.env_config
    gateway.zmq_uri = env_config["zmq_uri"]
    gateway.db_path = env_config["duckdb_path"]
    gateway.start()
    
    yield
    
    # 关闭
    gateway.stop()


# 创建FastAPI应用
app = FastAPI(
    title="Mall Flow Tracking API",
    description="商场人流追踪系统API",
    version="1.0.0",
    lifespan=lifespan
)

# 设置模板和静态文件
from pathlib import Path
api_dir = Path(__file__).parent
templates = Jinja2Templates(directory=str(api_dir / "templates"))
app.mount("/static", StaticFiles(directory=str(api_dir / "static")), name="static")

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 在生产环境中应该限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/healthz", response_model=HealthResponse)
async def health_check():
    """健康检查端点"""
    try:
        # 检查数据库连接
        db_status = "rw" if gateway.db_conn else "none"
        
        # 检查各服务状态
        services = {
            "database": "ok" if gateway.db_conn else "error",
            "zmq": "ok" if gateway.running else "error",
            "websocket": "ok"
        }
        
        return HealthResponse(
            ok=True,
            timestamp=time.time(),
            ducks=db_status,
            services=services
        )
    except Exception as e:
        return HealthResponse(
            ok=False,
            timestamp=time.time(),
            ducks="error",
            services={"error": str(e)}
        )


@app.get("/api/analytics/latest", response_model=Optional[AnalyticsData])
async def get_latest_analytics():
    """获取最新分析数据"""
    return gateway.get_latest_analytics()


@app.post("/api/analytics/history")
async def get_analytics_history(query: HistoryQuery):
    """获取历史分析数据"""
    return gateway.query_history(query)


@app.get("/api/stats")
async def get_api_stats():
    """获取API统计信息"""
    return gateway.get_stats()


@app.get("/api/cameras")
async def get_cameras():
    """获取摄像头列表"""
    try:
        camera_list = config_manager.get_camera_list()
        camera_configs = {}
        
        for camera_id in camera_list:
            config = config_manager.get_camera_config(camera_id)
            camera_configs[camera_id] = {
                "url": config.get("url", ""),
                "fps": config.get("fps", 10),
                "roi": config.get("roi", None),
                "homography": config.get("homography", "")
            }
        
        return {
            "cameras": camera_configs,
            "total": len(camera_list)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取摄像头配置失败: {str(e)}")


@app.get("/api/floor-layout")
async def get_floor_layout():
    """获取楼层布局"""
    try:
        layout = config_manager.get_floor_layout()
        if not layout:
            # 返回默认布局
            layout = {
                "width": 60.0,
                "height": 40.0,
                "areas": {
                    "entrance": {
                        "bounds": [[25, 0], [35, 10]],
                        "type": "entrance"
                    },
                    "main_aisle": {
                        "bounds": [[20, 10], [40, 30]],
                        "type": "walkway"
                    },
                    "exit": {
                        "bounds": [[25, 30], [35, 40]],
                        "type": "exit"
                    }
                }
            }
        
        return layout
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取楼层布局失败: {str(e)}")


@app.get("/api/cameras/{camera_id}/frame")
async def get_camera_frame(camera_id: str):
    """获取指定摄像头的最新帧"""
    try:
        frame_data = gateway.latest_frames.get(camera_id)
        if not frame_data:
            raise HTTPException(status_code=404, detail=f"摄像头 {camera_id} 无帧数据")
        
        return {
            "camera_id": camera_id,
            "timestamp": frame_data.get("timestamp", time.time()),
            "frame": frame_data.get("frame", ""),
            "detections": gateway.latest_detections.get(camera_id, {}).get("detections", [])
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取帧数据失败: {str(e)}")


@app.get("/api/cameras/{camera_id}/detections")
async def get_camera_detections(camera_id: str):
    """获取指定摄像头的最新检测结果"""
    try:
        detection_data = gateway.latest_detections.get(camera_id, {})
        return {
            "camera_id": camera_id,
            "timestamp": detection_data.get("timestamp", time.time()),
            "detections": detection_data.get("detections", [])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取检测数据失败: {str(e)}")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket端点"""
    await gateway.websocket_manager.connect(websocket)
    
    try:
        # 发送初始数据
        if gateway.latest_analytics:
            initial_message = json.dumps({
                "type": "initial_data",
                "data": gateway.latest_analytics
            })
            await websocket.send_text(initial_message)
        
        # 保持连接
        while True:
            # 接收客户端消息（心跳等）
            try:
                data = await websocket.receive_text()
                message = json.loads(data)
                
                if message.get("type") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
                    
            except WebSocketDisconnect:
                break
            except Exception as e:
                gateway.logger.error(f"WebSocket消息处理异常: {e}")
                break
    
    except WebSocketDisconnect:
        pass
    finally:
        gateway.websocket_manager.disconnect(websocket)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """主页面"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/api")
async def api_root():
    """API根端点"""
    return {
        "message": "Mall Flow Tracking API",
        "version": "1.0.0",
        "timestamp": time.time(),
        "endpoints": {
            "health": "/healthz",
            "latest_analytics": "/api/analytics/latest",
            "history": "/api/analytics/history",
            "stats": "/api/stats",
            "cameras": "/api/cameras",
            "floor_layout": "/api/floor-layout",
            "websocket": "/ws"
        }
    }


if __name__ == "__main__":
    import uvicorn
    from ..utils import setup_logging
    
    # 设置日志
    env_config = config_manager.env_config
    setup_logging(env_config.get("log_level", "INFO"))
    
    # 运行服务器
    uvicorn.run(
        "mall_flow.api.main:app",
        host="127.0.0.1",
        port=8000,
        log_level="info",
        access_log=True,
        reload=False
    )
