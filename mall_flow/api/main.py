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
from fastapi import FastAPI
from fastapi import WebSocket, WebSocketDisconnect, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from contextlib import asynccontextmanager

from ..utils import get_logger, config_manager, Timer, MetricsLogger
from ..utils.zmq_utils import create_sub_socket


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
        self.last_broadcast_time = 0
        self.min_broadcast_interval = 0.1  # 最小广播间隔100ms
    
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
        """广播消息给所有连接（并发、带超时）"""
        if not self.active_connections:
            return

        # 速率限制
        current_time = time.time()
        if current_time - self.last_broadcast_time < self.min_broadcast_interval:
            return  # 跳过太频繁的广播
        self.last_broadcast_time = current_time

        # self.logger.info(f"Broadcasting to {len(self.active_connections)} clients...")
        start_time = time.time()

        connection_list = list(self.active_connections)
        tasks = [
            self._send_with_timeout(connection, message)
            for connection in connection_list
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        duration = time.time() - start_time
        # self.logger.info(f"Broadcast finished in {duration:.4f} seconds.")

        # 检查结果并断开失败的连接
        for connection, result in zip(connection_list, results):
            if isinstance(result, Exception):
                client_info = f"{connection.client.host}:{connection.client.port}"
                self.logger.warning(
                    f"WebSocket sending to {client_info} failed after {duration:.4f}s. Disconnecting. Error: {result}"
                )
                self.disconnect(connection)

    async def _send_with_timeout(self, websocket: WebSocket, message: str):
        """带超时发送消息"""
        try:
            # 检查WebSocket状态
            if websocket.application_state != websocket.application_state.CONNECTED:
                raise WebSocketDisconnect()
            
            # 设置一个合理的超时时间，例如1秒(降低到1秒以快速检测问题连接)
            await asyncio.wait_for(websocket.send_text(message), timeout=1.0)
        except (asyncio.TimeoutError, WebSocketDisconnect):
            # 将超时或断开连接视为异常，由上层处理
            raise
        except Exception as e:
            self.logger.error(f"发送WebSocket消息时发生未知错误: {e}")
            raise


class APIGateway:
    """API网关"""
    
    def __init__(self, db_path: str = "./data/mall.duckdb"):
        self.db_path = db_path
        self.logger = get_logger("api_gateway")
        self.metrics_logger = MetricsLogger("api_gateway")
        
        # WebSocket管理器
        self.websocket_manager = WebSocketManager()
        
        # 数据库连接
        self.db_conn: Optional[duckdb.DuckDBPyConnection] = None
        
        # ZMQ - 使用辅助函数创建订阅端
        self.zmq_context = zmq.Context()
        
        # 订阅所有主题
        self.zmq_subscriber = create_sub_socket(self.zmq_context, ["frames.", "tracks.", "coordinates.all"])
        
        # 最新数据缓存
        self.latest_analytics: Optional[Dict[str, Any]] = None
        self.latest_update_time = 0.0
        self.latest_detections: Dict[str, Any] = {}
        self.latest_frames: Dict[str, Any] = {}
        self.latest_tracks: Dict[str, Any] = {}
        
        # 运行控制
        self.running = False
        self.data_thread: Optional[threading.Thread] = None
        
        # 统计
        self.total_messages_received = 0
        self.websocket_broadcasts = 0
        
        # Rate limiting for broadcasts
        self.last_broadcast_time = 0
        self.min_broadcast_interval = 0.05  # 50ms = 20 FPS max broadcast rate
        
        # Queue for thread-safe communication
        self.broadcast_queue = asyncio.Queue(maxsize=100)
        
        # 初始化数据库
        self._setup_database()
        
        # ZMQ连接已在初始化时通过辅助函数完成
        self.logger.info(f"API网关已连接到ZMQ代理后端，订阅所有主题")

        # 短暂等待以确保连接建立
        time.sleep(1)
        
        # 启动数据接收线程
        self.running = True
        self.data_thread = threading.Thread(
            target=self._data_loop,
            daemon=True
        )
        self.data_thread.start()
        
        self.logger.info(f"API网关已启动，数据线程状态: {self.data_thread.is_alive()}")
    
    def start(self) -> None:
        """启动API网关 - 已在__init__中启动，这里只是保持兼容"""
        pass
    
    def stop(self) -> None:
        """停止API网关"""
        self.logger.info("停止API网关")
        
        self.running = False
        
        if self.data_thread:
            self.data_thread.join(timeout=2.0)
        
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
        """数据接收循环 - 运行在独立线程中"""
        self.logger.info("API网关数据接收循环已启动")
        
        while self.running:
            try:
                if self.zmq_subscriber.poll(timeout=100):
                    topic, payload = self.zmq_subscriber.recv_multipart()
                    topic_str = topic.decode()
                    
                    try:
                        data = msgpack.unpackb(payload, raw=False, strict_map_key=False)
                    except (msgpack.UnpackException, ValueError) as e:
                        self.logger.warning(f"无法解析来自 {topic_str} 的MsgPack数据: {e}")
                        continue

                    self.total_messages_received += 1
                    self.latest_update_time = time.time()
                    
                    if topic_str.startswith("frames."):
                        cam_id = topic_str.split('.')[1]
                        # 优化：存储原始JPEG数据，延迟Base64编码到请求时
                        if "jpeg_data" in data:
                            frame_data = {
                                "timestamp": data.get("timestamp", time.time()),
                                "jpeg_data": data["jpeg_data"],  # 保存原始bytes
                                "width": data.get("width", 0),
                                "height": data.get("height", 0)
                            }
                            self.latest_frames[cam_id] = frame_data
                            # 不再广播帧数据，减少WebSocket负载
                    
                    elif topic_str.startswith("tracks."):
                        cam_id = topic_str.split('.')[1]
                        self.latest_tracks[cam_id] = data
                        self._broadcast_data("tracks", data)

                    elif topic_str == "coordinates.all":
                        self.latest_detections = data
                        self._broadcast_data("detections", data)
                        
                    elif topic_str == "fusion.global_tracks":
                        # 处理融合轨迹数据，转换为前端期望的world_trajectory_update格式
                        self.logger.info(f"收到融合轨迹数据: {len(data.get('global_tracks', []))} 轨迹")
                        trajectory_data = self._process_fusion_tracks(data)
                        if trajectory_data:
                            self.logger.info(f"发送轨迹更新: {len(trajectory_data.get('trajectories', {}))} 轨迹")
                            self._broadcast_data("world_trajectory_update", trajectory_data)
                        else:
                            self.logger.warning("融合轨迹数据处理失败或为空")

                    # 记录收到的消息（仅用于调试）
                    if self.total_messages_received % 100 == 0:
                        self.logger.info(f"已接收 {self.total_messages_received} 条ZMQ消息")

            except zmq.Again:
                # 超时，继续下一次循环
                continue
            except Exception as e:
                self.logger.error(f"ZMQ数据接收循环发生严重错误: {e}", exc_info=True)
                if not self.running:
                    break
                time.sleep(1)
        
        self.logger.info("API网关数据接收循环已停止")
    
    def _process_fusion_tracks(self, fusion_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """处理融合轨迹数据，转换为前端期望的轨迹更新格式"""
        try:
            global_tracks = fusion_data.get("global_tracks", [])
            if not global_tracks:
                return None
            
            # 转换为前端期望的格式
            trajectory_update = {
                "trajectories": {},
                "timestamp": fusion_data.get("timestamp", time.time())
            }

            # 从配置中获取楼层尺寸
            floor_layout = config_manager.get_floor_layout()
            floor_width = floor_layout.get("width", 30.6)
            floor_height = floor_layout.get("height", 16.2)

            if floor_width <= 0 or floor_height <= 0:
                self.logger.warning(f"楼层尺寸配置无效，将使用默认值。W:{floor_width}, H:{floor_height}")
                floor_width = 30.6
                floor_height = 16.2

            for track in global_tracks:
                global_id = track.get("global_id")
                trajectory_data = track.get("trajectory", {})
                
                if global_id is not None and trajectory_data:
                    # 从trajectory.points获取轨迹点
                    trajectory_points_raw = trajectory_data.get("points", [])
                    
                    if trajectory_points_raw:
                        # 将轨迹点转换为前端坐标系
                        trajectory_points = []
                        
                        for point_data in trajectory_points_raw[-50:]:  # 只保留最近50个点
                            # 处理融合系统的轨迹点格式: {"t": timestamp, "pos": [x, y], "v": [vx, vy]}
                            if isinstance(point_data, dict):
                                pos = point_data.get("pos", [0, 0])
                                timestamp = point_data.get("t", time.time())
                                
                                if len(pos) >= 2:
                                    x, y = pos[0], pos[1]
                                else:
                                    continue
                            else:
                                continue
                                
                            # 转换到前端坐标系 (765x405像素的地图)
                            map_x = (x / floor_width) * 765
                            map_y = (y / floor_height) * 405
                            
                            trajectory_points.append({
                                "x": map_x,
                                "y": map_y,
                                "timestamp": timestamp
                            })
                        
                        if trajectory_points:
                            trajectory_update["trajectories"][str(global_id)] = {
                                "points": trajectory_points,
                                "color": self._get_trajectory_color(global_id),
                                "active": True
                            }
            
            return trajectory_update if trajectory_update["trajectories"] else None
            
        except Exception as e:
            self.logger.error(f"处理融合轨迹数据失败: {e}", exc_info=True)
            return None
    
    def _get_trajectory_color(self, global_id: int) -> str:
        """为轨迹生成颜色"""
        colors = [
            "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7",
            "#DDA0DD", "#98D8C8", "#F7DC6F", "#BB8FCE", "#85C1E9"
        ]
        return colors[global_id % len(colors)]

    def _broadcast_data(self, data_type: str, data: Dict[str, Any]) -> None:
        """将广播任务安全地提交到事件循环，并进行速率限制"""
        
        # Rate limit here, before scheduling anything on the event loop
        current_time = time.time()
        if current_time - self.last_broadcast_time < self.min_broadcast_interval:
            return
        self.last_broadcast_time = current_time

        message_data = json.dumps({"type": data_type, "data": data, "timestamp": time.time()})
        try:
            loop = asyncio.get_running_loop()
            asyncio.run_coroutine_threadsafe(
                self.websocket_manager.broadcast(message_data),
                loop
            )
        except RuntimeError:
            # self.logger.warning("事件循环未运行，无法广播WebSocket消息。")
            pass # 在关闭时可能会发生
        except Exception as e:
            self.logger.error(f"提交WebSocket广播任务时出错: {e}")

    async def _async_broadcast_data(self, data_type: str, data: Dict[str, Any]) -> None:
        """(已废弃) 异步广播数据 - 现在由WebSocketManager处理"""
        pass

    def get_latest_analytics(self) -> Optional[Dict[str, Any]]:
        return self.latest_analytics

    def query_history(self, query: HistoryQuery) -> Dict[str, Any]:
        return {}

    def get_stats(self) -> Dict[str, Any]:
        """获取API网关统计信息"""
        # 缓存统计信息，避免频繁计算
        current_time = time.time()
        if not hasattr(self, '_stats_cache') or current_time - getattr(self, '_stats_last_update', 0) > 1.0:
            active_cameras = list(self.latest_frames.keys())
            self._stats_cache = {
                "total_messages_received": self.total_messages_received,
                "websocket_broadcasts": self.websocket_broadcasts,
                "active_websockets": len(self.websocket_manager.active_connections),
                "active_cameras": active_cameras,
                "latest_update_time": self.latest_update_time,
                "has_db_connection": self.db_conn is not None,
                "running": self.running,
                "data_thread_alive": self.data_thread.is_alive() if self.data_thread else False
            }
            self._stats_last_update = current_time
        return self._stats_cache

    async def _broadcaster_loop(self):
        """广播循环 - 运行在主事件循环中"""
        self.logger.info("广播循环已启动")
        while self.running:
            try:
                message = await self.broadcast_queue.get()
                await self.websocket_manager.broadcast(message)
                self.broadcast_queue.task_done()
            except asyncio.CancelledError:
                self.logger.info("广播循环被取消。")
                break
            except Exception as e:
                self.logger.error(f"广播循环发生错误: {e}", exc_info=True)


# ------------------- FastAPI App -------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时
    global gateway
    try:
        logger = get_logger("api_lifespan")
        logger.info("正在启动API网关...")
        
        gateway = APIGateway()
        
        # Start the broadcaster loop as a background task
        broadcaster_task = asyncio.create_task(gateway._broadcaster_loop())
        
        logger.info("API网关启动完成")
        yield
        
    except Exception as e:
        logger = get_logger("api_lifespan")
        logger.error(f"API网关启动失败: {e}", exc_info=True)
        raise
    finally:
        # 关闭时
        logger = get_logger("api_lifespan")
        logger.info("正在停止API网关...")
        
        if gateway:
            gateway.stop()
        if 'broadcaster_task' in locals():
            broadcaster_task.cancel()
            try:
                await broadcaster_task
            except asyncio.CancelledError:
                pass
        
        logger.info("API网关已停止")

app = FastAPI(lifespan=lifespan)
gateway: Optional[APIGateway] = None

# CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件和模板
app.mount("/static", StaticFiles(directory="mall_flow/api/static"), name="static")
templates = Jinja2Templates(directory="mall_flow/api/templates")


# --- API Endpoints ---

@app.get("/healthz", response_model=HealthResponse)
async def health_check():
    """健康检查端点"""
    try:
        if not gateway:
            return HealthResponse(
                ok=False,
                timestamp=time.time(),
                ducks="No gateway",
                services={"error": "API网关未初始化"}
            )
        
        # 快速健康检查，避免复杂计算
        services = {
            "api": "ok",
            "data_thread": "running" if gateway.data_thread and gateway.data_thread.is_alive() else "stopped",
            "running": str(gateway.running)
        }
        
        # 检查数据线程是否活跃
        data_thread_ok = gateway.data_thread and gateway.data_thread.is_alive()
        
        return HealthResponse(
            ok=gateway.running and data_thread_ok,
            timestamp=time.time(),
            ducks="Quack!" if gateway.running else "Silent",
            services=services
        )
    except Exception as e:
        return HealthResponse(
            ok=False,
            timestamp=time.time(),
            ducks="Error",
            services={"error": str(e)}
        )

@app.get("/api/analytics/latest")
async def get_latest_analytics_endpoint():
    return gateway.get_latest_analytics()

@app.post("/api/analytics/history")
async def get_analytics_history(query: HistoryQuery):
    return gateway.query_history(query)

@app.get("/api/stats")
async def get_api_stats():
    return gateway.get_stats()

@app.get("/api/cameras")
async def get_cameras():
    try:
        cam_ids = config_manager.get_camera_list()
        # 创建前端期望的cameras对象格式
        cameras = {}
        for cam_id in cam_ids:
            try:
                cam_config = config_manager.get_camera_config(cam_id)
                cameras[cam_id] = cam_config
            except:
                # 如果配置不存在，创建基本配置
                cameras[cam_id] = {"name": cam_id, "enabled": True}
        
        return {"cameras": cameras}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取摄像头列表失败: {str(e)}")

@app.get("/api/floor-layout")
async def get_floor_layout():
    """获取楼层布局配置"""
    try:
        layout = config_manager.get_floor_layout()
        return layout
    except Exception as e:
        # 如果没有配置，返回默认布局
        return {
            "width": 1000,
            "height": 800,
            "zones": [],
            "reference_points": []
        }

@app.get("/api/cameras/{camera_id}/frame")
async def get_camera_frame(camera_id: str):
    """获取指定摄像头的最新帧数据"""
    try:
        if not gateway or not gateway.running:
            raise HTTPException(status_code=503, detail="API网关未运行")
        
        frame_data = gateway.latest_frames.get(camera_id)
        if not frame_data:
            raise HTTPException(status_code=404, detail=f"摄像头 {camera_id} 无帧数据")
        
        track_data = gateway.latest_tracks.get(camera_id, {})
        
        # 按需进行Base64编码
        jpeg_data = frame_data.get("jpeg_data", b"")
        if isinstance(jpeg_data, bytes):
            import base64
            frame_b64 = base64.b64encode(jpeg_data).decode('utf-8')
        else:
            frame_b64 = jpeg_data  # 已经是字符串
        
        return {
            "camera_id": camera_id,
            "timestamp": frame_data.get("timestamp", time.time()),
            "frame": frame_b64,  # base64编码的JPEG数据
            "width": frame_data.get("width", 0),
            "height": frame_data.get("height", 0),
            "tracks": track_data.get("tracks", []),
            "sync_status": "synced"
        }
    except HTTPException:
        raise
    except Exception as e:
        gateway.logger.error(f"获取摄像头 {camera_id} 帧数据失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取帧数据失败: {str(e)}")

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """主WebSocket端点，用于流式传输所有实时数据"""
    await gateway.websocket_manager.connect(websocket)
    try:
        # 保持连接开放以接收广播
        while True:
            # 这个循环主要是为了保持连接，实际数据由后台线程广播
            await websocket.receive_text()

    except WebSocketDisconnect:
        gateway.logger.info(f"客户端 {websocket.client.host}:{websocket.client.port} 主动断开连接。")
    except Exception as e:
        gateway.logger.error(f"WebSocket连接发生未知错误: {e}", exc_info=True)
    finally:
        gateway.websocket_manager.disconnect(websocket)
        gateway.logger.info(f"WebSocket连接已清理 for {websocket.client.host}:{websocket.client.port}")

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/api")
async def api_root():
    """API根节点，提供基本信息"""
    return {
        "message": "Welcome to the Mall Flow API",
        "version": "1.0",
        "docs": "/docs",
    }

# --- Uvicorn Server ---
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
