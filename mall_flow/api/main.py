"""API网关主模块"""

import asyncio
import time
import threading
import json
import queue
from typing import List, Dict, Optional, Any, Set
from datetime import datetime, timedelta
import zmq
import msgpack
import duckdb
from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect, HTTPException, Query, Request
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
        self.zmq_subscriber = create_sub_socket(self.zmq_context, ["frames.", "tracks.", "reid.", "projection.", "fusion.global_tracks"])
        
        # 最新数据缓存
        self.latest_analytics: Optional[Dict[str, Any]] = None
        self.latest_update_time = 0.0
        self.latest_detections: Dict[str, Any] = {}
        self.latest_frames: Dict[str, Any] = {}
        self.latest_tracks: Dict[str, Any] = {}
        self.latest_projections: Dict[str, Any] = {}
        
        # 运行控制
        self.running = False
        self.data_thread: Optional[threading.Thread] = None
        
        # 统计
        self.total_messages_received = 0
        self.websocket_broadcasts = 0
        
        # Rate limiting for broadcasts
        self.last_broadcast_time = 0
        self.min_broadcast_interval = 0.05  # 50ms = 20 FPS max broadcast rate
        
        # 队列用于线程间通信 (初始化为None，在async context中创建)
        self.broadcast_queue = None
        
        # 初始化数据库
        self._setup_database()
        
        # ZMQ连接已在初始化时通过辅助函数完成
        self.logger.info(f"API网关已连接到ZMQ代理后端，订阅所有主题")

        # 短暂等待以确保连接建立
        time.sleep(1)
        
        # 初始化但不立即启动数据线程
        self.running = False
        
        self.logger.info("API网关已初始化")
    
    def start(self) -> None:
        """启动API网关数据线程"""
        if not self.running:
            self.running = True
            self.data_thread = threading.Thread(
                target=self._data_loop,
                daemon=True
            )
            self.data_thread.start()
            self.logger.info(f"API网关数据线程已启动，状态: {self.data_thread.is_alive()}")
    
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
            self.db_conn = None
    
    def _data_loop(self) -> None:
        """数据接收和处理循环（在独立线程中运行）"""
        self.logger.info("启动数据处理循环...")
        poller = zmq.Poller()
        poller.register(self.zmq_subscriber, zmq.POLLIN)
        
        while self.running:
            try:
                # 使用 poller 等待消息，避免阻塞
                sockets = dict(poller.poll(timeout=100))
                if self.zmq_subscriber in sockets:
                    # 使用 recv_multipart() 接收消息
                    message = self.zmq_subscriber.recv_multipart()
                    if len(message) < 2:
                        self.logger.warning(f"接收到格式不正确的消息，部分数量少于2: {len(message)}")
                        continue

                    # 只取最后两部分，以兼容可能由代理增加的帧
                    topic_bytes, packed_data = message[-2:]
                    topic = topic_bytes.decode('utf-8')

                    self.total_messages_received += 1
                    
                    # 记录接收到的消息主题（限制频率）
                    if self.total_messages_received % 100 == 0:
                        self.logger.info(f"收到消息 #{self.total_messages_received}: 主题={topic}")

                    # 根据主题处理数据
                    camera_id = topic.split('.')[-1]
                    
                    if topic.startswith("frames."):
                        # 对于帧数据，直接缓存打包好的bytes
                        self.latest_frames[camera_id] = packed_data
                    elif topic.startswith("reid."):
                        # 对于reid数据，解包并缓存
                        data = msgpack.loads(packed_data, raw=False)
                        self.latest_tracks[camera_id] = data
                        # 添加摄像头ID到数据中
                        data["camera_id"] = camera_id
                        global_tracks = data.get("global_tracks", [])
                        self.logger.info(f"API收到Reid数据: {camera_id}, 全局轨迹数: {len(global_tracks)}")
                        # 简化：不使用WebSocket，让前端通过REST API获取
                        # self._broadcast_data("local_tracks_update", data)
                    elif topic.startswith("projection."):
                        # 对于投影数据，解包并缓存 (包含世界坐标)
                        data = msgpack.loads(packed_data, raw=False)
                        self.latest_projections[camera_id] = data
                        projected_tracks = data.get("tracks", [])
                        self.logger.info(f"API收到投影数据: {camera_id}, 投影轨迹数: {len(projected_tracks)}")
                    elif topic.startswith("fusion.global_tracks"):
                        # 对于融合轨迹，解包并处理
                        self.logger.info(f"API收到fusion.global_tracks消息")
                        data = msgpack.loads(packed_data, raw=False)
                        self.logger.info(f"融合数据: 全局轨迹数={len(data.get('global_tracks', []))}")
                        processed_data = self._process_fusion_tracks(data)
                        if processed_data:
                            self.logger.info(f"处理后的轨迹数: {len(processed_data.get('trajectories', {}))}")
                            self._broadcast_data("world_trajectory_update", processed_data)
                        else:
                            self.logger.warning("融合轨迹处理结果为空")

            except zmq.ZMQError as e:
                if e.errno == zmq.ETERM:
                    self.logger.info("ZMQ context terminated, stopping data loop.")
                    break
                else:
                    self.logger.error(f"ZMQ错误: {e}")
                    time.sleep(1)
            except Exception as e:
                self.logger.error(f"数据处理循环发生严重错误: {e}")
                self.logger.exception("详细错误信息:")
                time.sleep(1)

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
        """将广播数据放入队列，由主事件循环处理"""
        
        # Rate limit here
        current_time = time.time()
        if current_time - self.last_broadcast_time < self.min_broadcast_interval:
            self.logger.debug(f"广播被限流: {data_type}")
            return
        self.last_broadcast_time = current_time

        self.logger.info(f"队列WebSocket消息: {data_type}, 数据keys: {list(data.keys())}")
        
        if self.broadcast_queue is not None:
            try:
                # 非阻塞放入队列
                broadcast_item = {
                    "type": data_type,
                    "data": data,
                    "timestamp": time.time()
                }
                
                # 使用线程安全的方式向asyncio队列添加项
                def put_in_queue():
                    try:
                        self.broadcast_queue.put_nowait(broadcast_item)
                        self.logger.info(f"WebSocket消息已入队: {data_type}")
                        return True
                    except:
                        self.logger.warning(f"队列已满，丢弃广播: {data_type}")
                        return False
                
                # 在事件循环中执行
                try:
                    loop = asyncio.get_running_loop()
                    # 使用call_soon_threadsafe来线程安全地操作队列
                    loop.call_soon_threadsafe(put_in_queue)
                except RuntimeError:
                    self.logger.warning("事件循环未运行，无法入队WebSocket消息")
                    
            except Exception as e:
                self.logger.warning(f"无法入队广播消息: {data_type}, 错误: {e}")
        else:
            self.logger.warning("广播队列未初始化")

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
                # 从队列获取广播项
                broadcast_item = await self.broadcast_queue.get()
                
                # 转换为JSON字符串
                message_data = json.dumps(broadcast_item)
                
                # 广播给所有WebSocket连接
                await self.websocket_manager.broadcast(message_data)
                self.websocket_broadcasts += 1
                
                self.logger.info(f"已广播WebSocket消息: {broadcast_item['type']}")
                
                self.broadcast_queue.task_done()
            except asyncio.CancelledError:
                self.logger.info("广播循环被取消。")
                break
            except Exception as e:
                self.logger.error(f"广播循环发生错误: {e}", exc_info=True)
                await asyncio.sleep(0.1)  # 发生错误时短暂等待


# ------------------- FastAPI App -------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时
    global gateway
    try:
        logger = get_logger("api_lifespan")
        logger.info("正在启动API网关...")
        
        gateway = APIGateway()
        
        # 创建async队列用于线程间通信
        gateway.broadcast_queue = asyncio.Queue(maxsize=100)
        
        # 等待一下确保FastAPI完全启动
        await asyncio.sleep(1)
        
        # 启动数据线程 (现在事件循环已经运行)
        gateway.start()
        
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
    """获取指定摄像头的最新帧"""
    try:
        frame_data_packed = gateway.latest_frames.get(camera_id)

        if not frame_data_packed:
            return Response(status_code=404, media_type="image/jpeg")

        # 修复：解码 msgpack 数据
        frame_data = msgpack.loads(frame_data_packed, raw=False)
        jpeg_data = frame_data.get("frame")

        if not jpeg_data:
            return Response(status_code=404, media_type="image/jpeg")

        return Response(content=jpeg_data, media_type="image/jpeg")
    except Exception as e:
        gateway.logger.error(f"获取摄像头 {camera_id} 帧数据失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/cameras/{camera_id}/detections")
async def get_camera_detections(camera_id: str):
    """获取指定摄像头的最新检测数据（包含全局ID）"""
    try:
        track_data = gateway.latest_tracks.get(camera_id)
        
        if not track_data:
            return JSONResponse(content={
                "camera_id": camera_id,
                "global_tracks": [],
                "timestamp": time.time()
            })
        
        # 返回Reid数据（包含全局ID和帧尺寸）
        result = {
            "camera_id": camera_id,
            "global_tracks": track_data.get("global_tracks", []),
            "timestamp": track_data.get("timestamp", time.time()),
            "frame_width": track_data.get("frame_width", 1920),  # 默认值
            "frame_height": track_data.get("frame_height", 1080)  # 默认值
        }
        
        gateway.logger.debug(f"返回摄像头 {camera_id} 检测数据: {len(result['global_tracks'])} 个轨迹")
        return JSONResponse(content=result)
        
    except Exception as e:
        gateway.logger.error(f"获取摄像头 {camera_id} 检测数据失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/debug/projections")
async def debug_projections():
    """调试：查看投影数据状态"""
    try:
        debug_info = {
            "latest_projections_keys": list(gateway.latest_projections.keys()),
            "projection_data_sample": {},
            "latest_tracks_keys": list(gateway.latest_tracks.keys()),
            "tracks_data_sample": {}
        }
        
        # 获取投影数据样本
        for camera_id, data in list(gateway.latest_projections.items())[:2]:
            debug_info["projection_data_sample"][camera_id] = {
                "keys": list(data.keys()),
                "projection_count": len(data.get("projections", [])),
                "sample_projection": data.get("projections", [])[:1] if data.get("projections") else []
            }
        
        # 获取轨迹数据样本  
        for camera_id, data in list(gateway.latest_tracks.items())[:2]:
            debug_info["tracks_data_sample"][camera_id] = {
                "keys": list(data.keys()),
                "global_tracks_count": len(data.get("global_tracks", [])),
                "sample_track": data.get("global_tracks", [])[:1] if data.get("global_tracks") else []
            }
            
        return debug_info
    except Exception as e:
        return {"error": str(e)}

@app.get("/api/trajectories")
async def get_trajectories():
    """获取当前的世界轨迹数据"""
    try:
        # 从latest_projections构建轨迹数据
        trajectories = {}
        
        for camera_id, projection_data in gateway.latest_projections.items():
            projected_tracks = projection_data.get("projections", [])
            for track in projected_tracks:
                global_id = track.get("global_id")
                world_position = track.get("world_position")
                if global_id and world_position and len(world_position) >= 2:
                    # 将世界坐标转换为前端地图坐标（假设30.6x16.2米对应765x405像素）
                    world_x, world_y = world_position[0], world_position[1]
                    map_x = (world_x / 30.6) * 765
                    map_y = (world_y / 16.2) * 405
                    
                    trajectories[str(global_id)] = {
                        "points": [{"x": map_x, "y": map_y}],
                        "color": f"hsl({(global_id * 137) % 360}, 70%, 50%)",
                        "active": True,
                        "last_camera": camera_id
                    }
        
        result = {
            "trajectories": trajectories,
            "timestamp": time.time()
        }
        
        return JSONResponse(content=result)
        
    except Exception as e:
        gateway.logger.error(f"获取轨迹数据失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))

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
