"""异步流水线兼容的API网关"""

import asyncio
import time
import json
from typing import Dict, Any, Optional, List, Set
import cv2
import numpy as np
from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from contextlib import asynccontextmanager

from ..utils import get_logger, config_manager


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


class PipelineAPIGateway:
    """异步流水线API网关"""
    
    def __init__(self):
        self.logger = get_logger("pipeline_api")
        self.websocket_manager = WebSocketManager()
        self.pipeline = None  # 将由外部设置
        
        # 统计数据
        self.total_requests = 0
        self.websocket_broadcasts = 0
        self.total_messages_received = 0
        self.latest_analytics: Optional[Dict[str, Any]] = None
        self.latest_update_time = 0.0
        
        # Rate limiting for broadcasts
        self.last_broadcast_time = 0
        self.min_broadcast_interval = 0.05  # 50ms = 20 FPS max broadcast rate
    
    def set_pipeline(self, pipeline):
        """设置流水线引用"""
        self.pipeline = pipeline
        self.logger.info("流水线引用已设置")
    
    async def start_websocket_broadcaster(self):
        """启动WebSocket广播器"""
        if not self.pipeline:
            self.logger.warning("流水线未设置，跳过WebSocket广播")
            return
        
        self.logger.info("启动WebSocket广播器")
        
        while self.pipeline.running:
            try:
                # 等待融合队列中的更新
                if self.pipeline.fusion_queue:
                    try:
                        fusion_update = await asyncio.wait_for(
                            self.pipeline.fusion_queue.get(),
                            timeout=1.0
                        )
                        
                        # 转换为前端兼容格式
                        message_data = self._format_trajectory_update(fusion_update)
                        message_json = json.dumps(message_data)
                        
                        # 广播给所有WebSocket连接
                        await self.websocket_manager.broadcast(message_json)
                        self.websocket_broadcasts += 1
                        
                        self.pipeline.fusion_queue.task_done()
                        
                    except asyncio.TimeoutError:
                        # 超时，继续下一轮
                        continue
                        
            except Exception as e:
                self.logger.error(f"WebSocket广播器异常: {e}")
                await asyncio.sleep(1)
    
    def _format_trajectory_update(self, fusion_update) -> Dict[str, Any]:
        """格式化轨迹更新为前端兼容格式"""
        return {
            "type": "trajectory_update",
            "timestamp": fusion_update.timestamp,
            "data": {
                "global_tracks": [
                    {
                        "global_id": track.get("global_id"),
                        "world_position": track.get("world_position", {"x": 0, "y": 0}),
                        "velocity": track.get("velocity", {"vx": 0, "vy": 0}),
                        "cameras": track.get("cameras", []),
                        "confidence": track.get("confidence", 0.0),
                        "last_seen": fusion_update.timestamp
                    }
                    for track in fusion_update.global_tracks
                ],
                "removed_tracks": fusion_update.removed_tracks,
                "id_mapping": {f"{k[0]}-{k[1]}": v for k, v in fusion_update.id_mapping.items()},
            }
        }
    
    def get_latest_frame_jpeg(self, camera_id: str) -> Optional[bytes]:
        """获取最新帧的JPEG数据 - 添加缓存机制避免卡顿"""
        if not self.pipeline or camera_id not in self.pipeline.latest_frames:
            return None
        
        frame_packet = self.pipeline.latest_frames[camera_id]
        
        # 检查帧是否太旧（超过2秒则跳过，避免显示过时帧）
        current_time = time.time()
        if current_time - frame_packet.timestamp > 2.0:
            self.logger.debug(f"跳过过时帧: {camera_id}, 时间差: {current_time - frame_packet.timestamp:.1f}s")
            return None
        
        # 将numpy数组编码为JPEG
        try:
            # 确保是BGR格式
            frame_bgr = frame_packet.frame
            if len(frame_bgr.shape) == 3 and frame_bgr.shape[2] == 3:
                # 降低JPEG质量以提高编码速度，减少卡顿
                encode_param = [cv2.IMWRITE_JPEG_QUALITY, 60]  # 从80降到60
                ret, jpeg_buffer = cv2.imencode('.jpg', frame_bgr, encode_param)
                
                if ret and jpeg_buffer is not None:
                    return jpeg_buffer.tobytes()
                    
        except Exception as e:
            self.logger.error(f"JPEG编码失败: {e}")
        
        return None
    
    def _find_nearest_global_track(self, detection: Dict, camera_id: str) -> Optional[int]:
        """基于位置寻找最近的全局轨迹"""
        if not self.pipeline.latest_global_tracks:
            return None
            
        det_world_pos = detection.get("world_position")
        if not det_world_pos:
            return None
            
        det_x = det_world_pos.get("x", 0) if isinstance(det_world_pos, dict) else det_world_pos[0]
        det_y = det_world_pos.get("y", 0) if isinstance(det_world_pos, dict) else det_world_pos[1]
        
        nearest_track = None
        min_distance = float('inf')
        
        for track in self.pipeline.latest_global_tracks.global_tracks:
            track_x = track["world_position"]["x"]
            track_y = track["world_position"]["y"]
            
            distance = ((det_x - track_x)**2 + (det_y - track_y)**2)**0.5
            
            # 只考虑1.5米内的轨迹
            if distance < 1.5 and distance < min_distance:
                min_distance = distance
                nearest_track = track
        
        if nearest_track:
            self.logger.debug(f"为 {camera_id} 检测匹配到最近轨迹: local_id={detection.get('local_track_id')} -> global_id={nearest_track['global_id']}, 距离={min_distance:.2f}m")
            return nearest_track["global_id"]
            
        return None

    def get_latest_detections(self, camera_id: str) -> Optional[Dict[str, Any]]:
        """获取最新检测数据 - 使用流水线缓存的全局ID映射"""
        if not self.pipeline:
            return None
        
        # 获取基础检测数据（用于bbox）
        detection_packet = self.pipeline.latest_detections.get(camera_id)
        if not detection_packet or not detection_packet.detections:
            return {
                "camera_id": camera_id,
                "global_tracks": [],
                "frame_info": {"width": 1280, "height": 720},
                "timestamp": time.time()
            }
        
        # 使用来自流水线的ID映射缓存
        id_mapping = self.pipeline.id_mapping_cache
        global_tracks = []

        for det in detection_packet.detections:
            local_id = det.get("local_track_id")
            if local_id is None:
                continue

            mapping_key = (camera_id, local_id)
            global_id = id_mapping.get(mapping_key)

            # 如果没有映射，分配一个临时的负数ID以便前端识别
            if global_id is None:
                global_id = -local_id
            
            track_data = {
                "local_track_id": local_id,
                "global_id": global_id,
                "bbox": det.get("bbox"),
                "confidence": det.get("confidence"),
                "class_name": "person",
                "world_position": det.get("world_position"),
                "color": self._get_trajectory_color(global_id)
            }
            global_tracks.append(track_data)
        
        return {
            "camera_id": camera_id,
            "global_tracks": global_tracks,
            "frame_info": {
                "width": detection_packet.width,
                "height": detection_packet.height
            },
            "frame_width": detection_packet.width,
            "frame_height": detection_packet.height,
            "timestamp": detection_packet.timestamp
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """获取系统统计"""
        # 缓存统计信息，避免频繁计算
        current_time = time.time()
        if not hasattr(self, '_stats_cache') or current_time - getattr(self, '_stats_last_update', 0) > 1.0:
            stats = {
                "total_requests": self.total_requests,
                "websocket_broadcasts": self.websocket_broadcasts,
                "total_messages_received": self.total_messages_received,
                "active_websockets": len(self.websocket_manager.active_connections),
                "latest_update_time": self.latest_update_time,
                "running": self.pipeline.running if self.pipeline else False
            }
            
            if self.pipeline:
                # 调试信息
                detection_cameras = list(self.pipeline.latest_detections.keys())
                detection_counts = {cam: len(self.pipeline.latest_detections[cam].detections) 
                                  for cam in detection_cameras}
                
                stats.update({
                    "active_cameras": list(self.pipeline.latest_frames.keys()),
                    "detection_cameras": detection_cameras,
                    "detection_counts": detection_counts,
                    "latest_global_tracks": len(self.pipeline.latest_global_tracks.global_tracks) if self.pipeline.latest_global_tracks else 0
                })
            
            self._stats_cache = stats
            self._stats_last_update = current_time
        
        return self._stats_cache
    
    def get_latest_analytics(self) -> Optional[Dict[str, Any]]:
        """获取最新分析数据"""
        return self.latest_analytics

    def query_history(self, query: HistoryQuery) -> Dict[str, Any]:
        """查询历史数据（简化版本）"""
        # 异步流水线版本暂不支持历史查询
        return {
            "message": "历史查询功能在异步流水线版本中暂不支持",
            "query": query.dict(),
            "timestamp": time.time()
        }
    
    def _get_trajectory_color(self, global_id: int) -> str:
        """为轨迹生成颜色"""
        colors = [
            "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7",
            "#DDA0DD", "#98D8C8", "#F7DC6F", "#BB8FCE", "#85C1E9"
        ]
        # 负数ID使用不同的颜色
        if global_id < 0:
            return colors[(-global_id) % len(colors)]
        return colors[global_id % len(colors)]


# 创建全局实例
gateway = PipelineAPIGateway()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    logger = get_logger("api_lifespan")
    logger.info("API服务启动")
    
    # 启动WebSocket广播器
    broadcaster_task = asyncio.create_task(gateway.start_websocket_broadcaster())
    
    yield
    
    # 清理
    broadcaster_task.cancel()
    try:
        await broadcaster_task
    except asyncio.CancelledError:
        pass
    
    logger.info("API服务停止")


# 创建FastAPI应用
app = FastAPI(lifespan=lifespan)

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


# API端点
@app.get("/healthz", response_model=HealthResponse)
async def health_check():
    """健康检查端点"""
    return HealthResponse(
        ok=gateway.pipeline.running if gateway.pipeline else False,
        timestamp=time.time(),
        ducks="Quack!" if gateway.pipeline and gateway.pipeline.running else "Silent",
        services={
            "api": "ok",
            "pipeline": "running" if gateway.pipeline and gateway.pipeline.running else "stopped"
        }
    )


@app.get("/api/stats")
async def get_api_stats():
    """获取API统计"""
    gateway.total_requests += 1
    return gateway.get_stats()


@app.get("/api/analytics/latest")
async def get_latest_analytics_endpoint():
    """获取最新分析数据"""
    return gateway.get_latest_analytics()


@app.post("/api/analytics/history")
async def get_analytics_history(query: HistoryQuery):
    """获取历史分析数据"""
    return gateway.query_history(query)


@app.get("/api/debug/projections")
async def debug_projections():
    """调试：查看投影数据状态"""
    try:
        if not gateway.pipeline:
            return {"error": "流水线未运行"}
            
        debug_info = {
            "latest_detections_keys": list(gateway.pipeline.latest_detections.keys()),
            "detection_data_sample": {},
            "latest_global_tracks": gateway.pipeline.latest_global_tracks.global_tracks if gateway.pipeline.latest_global_tracks else []
        }
        
        # 获取检测数据样本
        for camera_id in list(gateway.pipeline.latest_detections.keys())[:2]:
            detection_packet = gateway.pipeline.latest_detections[camera_id]
            debug_info["detection_data_sample"][camera_id] = {
                "detection_count": len(detection_packet.detections),
                "sample_detection": detection_packet.detections[:1] if detection_packet.detections else []
            }
            
        return debug_info
    except Exception as e:
        return {"error": str(e)}


@app.get("/api/cameras")
async def get_cameras():
    """获取摄像头配置"""
    try:
        camera_config = config_manager.get_cameras_config()
        cameras = {}
        for cam_id, config in camera_config.items():
            # 直接使用原始的米坐标，前端会自动转换
            visibility_polygon = config.get("visibility_polygon", [])
            
            cameras[cam_id] = {
                "name": config.get("name", cam_id),
                "enabled": True,
                "position": config.get("position", [0, 0, 0]),
                "model_key": config.get("model_key", "yolov8n"),
                "visibility_polygon": visibility_polygon  # 米为单位的原始坐标
            }
        
        return {"cameras": cameras}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取摄像头列表失败: {str(e)}")


@app.get("/api/floor-layout")
async def get_floor_layout():
    """获取楼层布局配置"""
    try:
        layout = config_manager.get_floor_layout()
        return layout
    except Exception:
        # 返回默认布局
        return {
            "map_info": {
                "width": 765,
                "height": 405,
                "scale": 25.0,  # 25像素/米
                "real_world_bounds": {
                    "min_x": 0, "max_x": 30.6,
                    "min_y": 0, "max_y": 16.2
                }
            },
            "zones": [],
            "overlap_regions": [],
            "reference_points": []
        }


@app.get("/api/cameras/{camera_id}/frame")
async def get_camera_frame(camera_id: str):
    """获取指定摄像头的最新帧"""
    gateway.total_requests += 1
    
    jpeg_data = gateway.get_latest_frame_jpeg(camera_id)
    if jpeg_data:
        return Response(content=jpeg_data, media_type="image/jpeg")
    else:
        return Response(status_code=404, media_type="image/jpeg")


@app.get("/api/cameras/{camera_id}/detections")
async def get_camera_detections(camera_id: str):
    """获取指定摄像头的最新检测数据"""
    gateway.total_requests += 1
    
    detection_data = gateway.get_latest_detections(camera_id)
    if detection_data:
        return JSONResponse(content=detection_data)
    else:
        return JSONResponse(content={
            "camera_id": camera_id,
            "global_tracks": [],
            "frame_info": {"width": 1280, "height": 720},
            "timestamp": time.time()
        })


@app.get("/api/global-tracks")
async def get_global_tracks():
    """获取当前的全局轨迹数据（用于测试）"""
    if not gateway.pipeline or not gateway.pipeline.latest_global_tracks:
        return JSONResponse(content={
            "global_tracks": [],
            "timestamp": time.time()
        })
    
    fusion_update = gateway.pipeline.latest_global_tracks
    return JSONResponse(content={
        "global_tracks": fusion_update.global_tracks,
        "timestamp": fusion_update.timestamp,
        "removed_tracks": fusion_update.removed_tracks,
        "fusion_info": fusion_update.fusion_info
    })


@app.get("/api/trajectories")
async def get_trajectories():
    """获取当前的世界轨迹数据"""
    if not gateway.pipeline or not gateway.pipeline.latest_global_tracks:
        return JSONResponse(content={
            "trajectories": {},
            "timestamp": time.time()
        })
    
    # 从最新的全局轨迹构建轨迹数据
    trajectories = {}
    fusion_update = gateway.pipeline.latest_global_tracks
    
    for track in fusion_update.global_tracks:
        global_id = track.get("global_id")
        world_pos = track.get("world_position")
        
        if not global_id or not world_pos:
            continue
            
        # 处理不同的坐标格式
        if isinstance(world_pos, (tuple, list)) and len(world_pos) >= 2:
            # 列表格式 [x, y]
            world_x, world_y = world_pos[0], world_pos[1]
        elif isinstance(world_pos, dict):
            # 字典格式 {"x": value, "y": value}
            world_x = world_pos.get("x", 0)
            world_y = world_pos.get("y", 0)
        else:
            continue
            
        # 世界坐标转换为像素坐标
        # 实际楼层尺寸: 30.6m × 16.2m
        # 地图尺寸: 765px × 405px
        # 比例: 765/30.6 = 25px/m, 405/16.2 = 25px/m
        
        # 限制世界坐标在合理范围内
        world_x = max(0, min(world_x, 30.6))
        world_y = max(0, min(world_y, 16.2))
        
        # 转换为像素坐标
        map_x = world_x * 25  # 25像素/米
        map_y = world_y * 25  # 25像素/米
        
        # 确保坐标在画布范围内
        map_x = max(0, min(map_x, 765))
        map_y = max(0, min(map_y, 405))
        
        trajectories[str(global_id)] = {
            "points": [{"x": map_x, "y": map_y}],
            "color": f"hsl({(global_id * 137) % 360}, 70%, 50%)",
            "active": True,
            "cameras": track.get("cameras", [])
        }
    
    return JSONResponse(content={
        "trajectories": trajectories,
        "timestamp": fusion_update.timestamp
    })


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """主WebSocket端点"""
    await gateway.websocket_manager.connect(websocket)
    try:
        while True:
            # 保持连接开放
            await websocket.receive_text()
    except WebSocketDisconnect:
        gateway.websocket_manager.disconnect(websocket)
    except Exception as e:
        gateway.logger.error(f"WebSocket异常: {e}")
        gateway.websocket_manager.disconnect(websocket)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """主页"""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api")
async def api_root():
    """API根节点"""
    return {
        "message": "Welcome to the Mall Flow Async Pipeline API",
        "version": "2.0",
        "docs": "/docs",
    }