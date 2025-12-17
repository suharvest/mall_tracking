#!/usr/bin/env python3
"""异步流水线主启动脚本 - 单进程高性能版本"""

import asyncio
import time
import signal
import sys
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
from dataclasses import dataclass
import queue
import threading

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from mall_flow.utils import setup_logging, get_logger, config_manager
from mall_flow.api.async_main import app as fastapi_app, gateway as api_gateway

# 定义数据包结构
@dataclass
class FramePacket:
    """帧数据包 - 使用numpy数组而非JPEG"""
    camera_id: str
    timestamp: float
    frame_number: int
    frame: np.ndarray  # 直接传递numpy数组 (BGR格式)
    width: int
    height: int
    fps: float


@dataclass 
class DetectionPacket:
    """检测数据包"""
    camera_id: str
    timestamp: float
    frame_number: int
    frame: np.ndarray  # 保留原始帧用于特征提取
    detections: List[Dict[str, Any]]  # 检测结果
    width: int
    height: int


@dataclass
class DetectionWithFeature:
    """带特征的检测数据包"""
    camera_id: str
    timestamp: float
    frame_number: int
    detections: List[Dict[str, Any]]  # 检测结果，每个包含feature向量
    width: int
    height: int




@dataclass
class GlobalTrackUpdate:
    """全局轨迹更新包"""
    timestamp: float
    global_tracks: List[Dict[str, Any]]
    removed_tracks: List[int]
    fusion_info: Dict[str, Any]
    id_mapping: Dict[Tuple[str, int], int] # (camera_id, local_id) -> global_id


class AsyncPipeline:
    """异步流水线管理器"""
    
    def __init__(self):
        self.logger = get_logger("async_pipeline")
        self.running = False
        
        # 队列配置 - 使用合理的队列大小避免内存爆炸
        self.queue_maxsize = 3  # 减小队列大小，避免积压
        
        # 创建异步队列
        self.frame_queue: Optional[asyncio.Queue[FramePacket]] = None
        self.detection_queue: Optional[asyncio.Queue[DetectionPacket]] = None
        self.feature_queue: Optional[asyncio.Queue[DetectionWithFeature]] = None
        self.fusion_queue: Optional[asyncio.Queue[GlobalTrackUpdate]] = None
        
        # 最新数据缓存 - 用于API网关
        self.latest_frames: Dict[str, FramePacket] = {}
        self.latest_detections: Dict[str, DetectionPacket] = {}
        self.latest_global_tracks: Optional[GlobalTrackUpdate] = None
        self.id_mapping_cache: Dict[Tuple[str, int], int] = {} # 新增ID映射缓存
        
        # 任务引用
        self.tasks: List[asyncio.Task] = []
        
        # 加载摄像头配置
        self.camera_config = config_manager.get_cameras_config()
        self.camera_ids = list(self.camera_config.keys())
        
        self.logger.info(f"初始化异步流水线, 摄像头: {self.camera_ids}")

    async def setup_queues(self):
        """创建异步队列"""
        self.frame_queue = asyncio.Queue(maxsize=self.queue_maxsize)
        self.detection_queue = asyncio.Queue(maxsize=self.queue_maxsize)
        self.feature_queue = asyncio.Queue(maxsize=self.queue_maxsize)
        self.fusion_queue = asyncio.Queue(maxsize=self.queue_maxsize)
        
        self.logger.info("异步队列已创建")

    async def start_frame_generators(self):
        """启动所有摄像头帧生成器"""
        for camera_id in self.camera_ids:
            task = asyncio.create_task(
                self.frame_generator(camera_id),
                name=f"frame_gen_{camera_id}"
            )
            self.tasks.append(task)
        
        self.logger.info(f"启动了 {len(self.camera_ids)} 个帧生成器")

    async def frame_generator(self, camera_id: str):
        """PyAV异步帧生成器 - 单个摄像头（支持循环播放）"""
        import av
        
        config = self.camera_config[camera_id]
        url = config["url"]
        target_fps = min(config.get("fps", 10), 6)  # 降低到6fps减少负载和卡顿
        frame_interval = 1.0 / target_fps
        
        self.logger.info(f"启动摄像头 {camera_id}: {url} @ {target_fps}fps")
        
        frame_number = 0
        last_time = time.time()
        
        container = None
        
        while self.running:
            try:
                # 使用PyAV打开视频流 (延迟打开)
                if container is None:
                    container = av.open(url)
                    video_stream = container.streams.video[0]
                    
                    # 配置硬件解码器 (Apple Silicon/VideoToolbox)
                    try:
                        if hasattr(video_stream.codec_context, 'options'):
                            video_stream.codec_context.options = {
                                'hwaccel': 'videotoolbox'  # macOS硬件加速
                            }
                    except Exception:
                        # 硬件加速失败，使用软件解码
                        pass
                
                # 处理视频中的每一帧
                for frame in container.decode(video_stream):
                    if not self.running:
                        break
                    
                    current_time = time.time()
                    
                    # 帧率控制 - 更精确的时间控制
                    time_elapsed = current_time - last_time
                    if time_elapsed < frame_interval:
                        # 短暂的异步等待，保持响应性
                        sleep_time = min(frame_interval - time_elapsed, 0.01)
                        await asyncio.sleep(sleep_time)
                        continue
                    
                    # 转换为numpy数组 (BGR格式)
                    frame_array = frame.to_ndarray(format='bgr24')
                    
                    # 创建帧数据包
                    frame_packet = FramePacket(
                        camera_id=camera_id,
                        timestamp=current_time,
                        frame_number=frame_number,
                        frame=frame_array,
                        width=frame_array.shape[1],
                        height=frame_array.shape[0],
                        fps=target_fps
                    )
                    
                    # 尝试放入队列，如果队列满了则清理旧帧
                    try:
                        # 先更新缓存（总是保留最新帧）
                        self.latest_frames[camera_id] = frame_packet
                        
                        # 非阻塞放入队列
                        try:
                            self.frame_queue.put_nowait(frame_packet)
                        except asyncio.QueueFull:
                            # 队列满了，清理多个旧帧并放入新帧
                            clear_count = 0
                            while not self.frame_queue.empty() and clear_count < 2:
                                try:
                                    self.frame_queue.get_nowait()
                                    clear_count += 1
                                except asyncio.QueueEmpty:
                                    break
                            
                            # 再次尝试放入新帧
                            try:
                                self.frame_queue.put_nowait(frame_packet)
                                if clear_count > 0:
                                    self.logger.debug(f"清理 {clear_count} 个旧帧，保留 {camera_id} 新帧")
                            except asyncio.QueueFull:
                                # 队列仍然满，跳过此帧
                                self.logger.debug(f"队列仍满，跳过 {camera_id} 帧 {frame_number}")
                        
                    except Exception as e:
                        self.logger.error(f"帧入队异常: {e}")
                    
                    frame_number += 1
                    last_time = current_time
                    
                    # 每100帧记录一次
                    if frame_number % 100 == 0:
                        self.logger.debug(f"摄像头 {camera_id} 已生成 {frame_number} 帧")
                
                # 视频播放完毕，关闭容器准备重新开始
                if container:
                    container.close()
                    container = None  # 重置容器，下次循环时重新打开
                self.logger.info(f"摄像头 {camera_id} 视频播放完毕，重新开始循环")
                
                # 短暂等待后重新开始
                await asyncio.sleep(0.5)  # 增加等待时间
                
            except Exception as e:
                self.logger.error(f"摄像头 {camera_id} 帧生成器异常: {e}, 1秒后重试")
                await asyncio.sleep(1.0)
        
        self.logger.info(f"摄像头 {camera_id} 帧生成器停止")

    async def detection_worker(self):
        """异步检测工作器 - 多模型路由"""
        from mall_flow.detect.yolo import YOLODetector
        import torch
        
        try:
            # 加载YOLO模型
            device_str = config_manager.env_config.get("REMOTE_TORCH_DEVICE", "cpu")
            # 确保MPS可用
            if device_str == "mps" and not torch.backends.mps.is_available():
                self.logger.warning("MPS不可用，使用CPU")
                device_str = "cpu"
            device = torch.device(device_str)
            self.logger.info(f"YOLO将使用设备: {device}")
            
            confidence = float(config_manager.env_config.get("YOLO_CONFIDENCE", 0.25))
            iou_threshold = float(config_manager.env_config.get("YOLO_IOU_THRESHOLD", 0.5))
            
            # 创建检测器映射 - 支持多模型
            detectors = {}
            
            # 为每个摄像头创建对应的检测器
            for camera_id in self.camera_ids:
                model_key = self.camera_config[camera_id].get("model_key", "yolov8n")
                model_name = f"models/{model_key}.pt"

                if model_key not in detectors:
                    self.logger.info(f"加载YOLO模型 {model_name}")
                    detectors[model_key] = YOLODetector(
                        model_name=model_name,
                        device=device,
                        confidence_threshold=confidence,
                        iou_threshold=iou_threshold,
                        target_classes=[0]  # person class
                    )
            
            self.logger.info("检测工作器已启动")
            
            while self.running:
                # 获取帧数据包
                frame_packet = await self.frame_queue.get()
                
                # 简化的积压处理：只清理过多的积压
                queue_size = self.frame_queue.qsize()
                if queue_size > 2:  # 如果积压超过2帧，清理一些
                    self.logger.debug(f"检测队列积压 {queue_size} 帧，清理旧帧")
                    # 清理一半的积压帧
                    clear_count = min(queue_size // 2, 3)
                    for _ in range(clear_count):
                        try:
                            old_frame = self.frame_queue.get_nowait()
                            self.frame_queue.task_done()
                        except asyncio.QueueEmpty:
                            break
                
                try:
                    # 根据摄像头选择模型
                    model_key = self.camera_config[frame_packet.camera_id].get("model_key", "yolov8n")
                    detector = detectors[model_key]
                    
                    # 执行检测和跟踪
                    results = detector.track(frame_packet.frame)
                    
                    # 提取检测结果
                    tracks_data = detector.extract_tracks(
                        results, 
                        frame_packet.camera_id, 
                        frame_packet.timestamp,
                        frame_packet.width,
                        frame_packet.height
                    )
                    
                    # 恢复投影功能：检测结果立即投影到世界坐标
                    detections_with_world = []
                    
                    # 创建投影器实例（如果不存在）
                    if not hasattr(self, 'projector'):
                        from mall_flow.calib.projector import CoordinateProjector
                        self.projector = CoordinateProjector()
                    
                    for track in tracks_data.get("tracks", []):
                        bbox = track.get("bbox", [0, 0, 0, 0])
                        
                        # 投影到世界坐标（米为单位）
                        world_pos = self.projector.project_to_world(bbox, frame_packet.camera_id)
                        
                        # 处理投影结果
                        if world_pos:
                            track_with_world = track.copy()
                            track_with_world["world_position"] = {"x": world_pos[0], "y": world_pos[1]}
                            track_with_world["local_track_id"] = track.get("local_track_id", 0)
                            detections_with_world.append(track_with_world)
                        else:
                            # 投影失败，仍然保留检测但标记world_position为None
                            track_with_world = track.copy()
                            track_with_world["world_position"] = None
                            track_with_world["local_track_id"] = track.get("local_track_id", 0)
                            detections_with_world.append(track_with_world)
                            self.logger.debug(f"投影失败: {frame_packet.camera_id}, bbox: {bbox}")
                    
                    # 创建检测数据包（包含世界坐标）
                    detection_packet = DetectionPacket(
                        camera_id=frame_packet.camera_id,
                        timestamp=frame_packet.timestamp,
                        frame_number=frame_packet.frame_number,
                        frame=frame_packet.frame,  # 保留原始帧
                        detections=detections_with_world,
                        width=frame_packet.width,
                        height=frame_packet.height
                    )
                    
                    # 放入检测队列
                    await self.detection_queue.put(detection_packet)
                    
                    # 更新缓存
                    self.latest_detections[frame_packet.camera_id] = detection_packet
                    
                    # 不再在检测工作器中生成全局轨迹
                    # 融合服务会处理所有的全局ID分配和轨迹管理
                    
                except Exception as e:
                    self.logger.error(f"检测处理异常: {e}", exc_info=True)
                finally:
                    self.frame_queue.task_done()
                    
        except Exception as e:
            self.logger.error(f"检测工作器严重异常: {e}", exc_info=True)

    async def reid_feature_worker(self):
        """异步ReID特征提取工作器"""
        try:
            from mall_flow.reid.torchreid_extractor import TorchReidExtractor
            
            # 使用torchreid的OSNet特征提取器（完整加载预训练模型）
            device = config_manager.env_config.get("REID_DEVICE", "mps")
            extractor = TorchReidExtractor(
                model_name="osnet_x0_5",
                model_path="models/reid/osnet_x0_5_msmt17_combineall_256x128.pth",
                device=device
            )
            
            self.logger.info("ReID特征提取工作器已启动")
            
            while self.running:
                # 获取检测数据包
                detection_packet = await self.detection_queue.get()
                
                try:
                    # 为每个检测框提取特征
                    detections_with_features = []
                    
                    # --- Start of Optimized Batch Processing ---
                    crops_to_process = []
                    valid_detections = []

                    for detection in detection_packet.detections:
                        bbox = detection.get("bbox")
                        if not bbox:
                            continue
                        
                        x1, y1, x2, y2 = map(int, bbox)
                        crop = detection_packet.frame[y1:y2, x1:x2]
                        
                        if crop.size > 0:
                            crops_to_process.append(crop)
                            valid_detections.append(detection)
                        else:
                            # If crop is invalid, we still pass the detection through without a feature
                            detections_with_features.append(detection.copy())

                    # Perform batched feature extraction if there are valid crops
                    if crops_to_process:
                        features_list = extractor.extract_features_batched(crops_to_process)
                        
                        for i, detection in enumerate(valid_detections):
                            detection_with_feature = detection.copy()
                            detection_with_feature["feature"] = features_list[i]
                            detections_with_features.append(detection_with_feature)
                    
                    # --- End of Optimized Batch Processing ---
                    
                    # 创建带特征的数据包
                    feature_packet = DetectionWithFeature(
                        camera_id=detection_packet.camera_id,
                        timestamp=detection_packet.timestamp,
                        frame_number=detection_packet.frame_number,
                        detections=detections_with_features,
                        width=detection_packet.width,
                        height=detection_packet.height
                    )
                    
                    # 放入特征队列
                    await self.feature_queue.put(feature_packet)
                    
                except Exception as e:
                    self.logger.error(f"特征提取异常: {e}", exc_info=True)
                finally:
                    self.detection_queue.task_done()
                    
        except Exception as e:
            self.logger.error(f"ReID特征工作器严重异常: {e}", exc_info=True)


    async def fusion_worker(self):
        """异步融合工作器"""
        try:
            from mall_flow.fusion.async_service import AsyncFusionCore
            from mall_flow.fusion.async_service import AsyncCameraObservation
            
            # 初始化完整融合器（使用更严格的参数）
            fusion = AsyncFusionCore(
                max_distance=1.5,       # 1.5米内认为是同一人（更严格）
                feature_threshold=0.75  # ReID特征相似度阈值（更严格）
            )
            
            self.logger.info("完整融合工作器已启动")
            
            while self.running:
                # 直接从特征队列获取数据
                feature_packet = await self.feature_queue.get()
                
                try:
                    # 处理观测数据（特征数据包包含检测+特征）
                    observations = []
                    for detection in feature_packet.detections:
                        # 从检测数据中获取世界坐标（在检测工作器中已经计算）
                        world_pos = detection.get("world_position")
                        if world_pos:
                            # 转换世界坐标格式
                            if isinstance(world_pos, dict):
                                world_position = [world_pos["x"], world_pos["y"]]
                            else:
                                world_position = world_pos
                            
                            # 过滤异常坐标（CITIC楼层范围：30.6×16.2米）
                            if (0 <= world_position[0] <= 30.6 and 
                                0 <= world_position[1] <= 16.2):
                                
                                obs = AsyncCameraObservation(
                                    camera_id=feature_packet.camera_id,
                                    local_track_id=detection["local_track_id"],
                                    timestamp=feature_packet.timestamp,
                                    bbox=detection["bbox"],
                                    world_position=world_position,
                                    feature=detection.get("feature"),  # ReID特征
                                    confidence=detection["confidence"],
                                    class_name=detection.get("class_name", "person")
                                )
                                observations.append(obs)
                            else:
                                self.logger.warning(
                                    f"过滤异常世界坐标: {world_position} from {feature_packet.camera_id}"
                                )
                    
                    if observations:
                        self.logger.debug(f"处理 {len(observations)} 个观测，来自 {feature_packet.camera_id}")
                    
                    # 执行异步融合
                    fusion_result = await fusion.process_observations(observations)
                    
                    # 转换融合结果为全局轨迹格式
                    global_tracks = []
                    for track in fusion_result.global_tracks:
                        global_tracks.append({
                            "global_id": track.global_id,
                            "world_position": {"x": track.world_position[0], "y": track.world_position[1]},
                            "velocity": {"vx": track.velocity[0], "vy": track.velocity[1]},
                            "cameras": track.cameras,
                            "confidence": track.confidence,
                            "age": track.age,
                            "hit_streak": track.hit_streak
                        })
                    
                    # 创建全局轨迹更新包
                    fusion_update = GlobalTrackUpdate(
                        timestamp=fusion_result.timestamp,
                        global_tracks=global_tracks,
                        removed_tracks=fusion_result.removed_tracks,
                        fusion_info=fusion_result.fusion_info,
                        id_mapping=fusion_result.id_mapping, # 传递映射
                    )
                    
                    # 更新全局轨迹缓存
                    self.latest_global_tracks = fusion_update
                    # 更新ID映射缓存
                    self.id_mapping_cache.update(fusion_result.id_mapping)
                    
                    if global_tracks:
                        self.logger.info(f"融合生成 {len(global_tracks)} 个全局轨迹, 映射了 {len(fusion_result.id_mapping)} 个ID")
                    
                    # 放入融合队列用于WebSocket广播
                    try:
                        await asyncio.wait_for(
                            self.fusion_queue.put(fusion_update), 
                            timeout=0.01
                        )
                    except asyncio.TimeoutError:
                        self.logger.debug("融合队列满，跳过广播")
                    
                except Exception as e:
                    self.logger.error(f"融合处理异常: {e}", exc_info=True)
                finally:
                    self.feature_queue.task_done()
                    
        except Exception as e:
            self.logger.error(f"融合工作器严重异常: {e}", exc_info=True)

    async def start_workers(self):
        """启动所有工作器"""
        # 创建工作器任务 - 移除投影工作器
        worker_tasks = [
            asyncio.create_task(self.detection_worker(), name="detection_worker"),
            asyncio.create_task(self.reid_feature_worker(), name="reid_worker"),
            asyncio.create_task(self.fusion_worker(), name="fusion_worker"),
        ]
        
        self.tasks.extend(worker_tasks)
        self.logger.info("所有工作器已启动")

    async def start_api_server(self):
        """启动FastAPI服务器"""
        import uvicorn
        
        # 将流水线引用注入到API网关
        api_gateway.set_pipeline(self)
        
        # 在后台运行uvicorn
        config = uvicorn.Config(
            app=fastapi_app,
            host="127.0.0.1",
            port=8000,
            log_level="info"
        )
        server = uvicorn.Server(config)
        
        # 创建服务器任务
        server_task = asyncio.create_task(server.serve(), name="api_server")
        self.tasks.append(server_task)
        
        self.logger.info("API服务器已启动: http://127.0.0.1:8000")

    async def start(self):
        """启动异步流水线"""
        self.running = True
        
        # 1. 创建队列
        await self.setup_queues()
        
        # 2. 启动帧生成器
        await self.start_frame_generators()
        
        # 3. 启动工作器
        await self.start_workers()
        
        # 4. 启动API服务器
        await self.start_api_server()
        
        self.logger.info("🎉 异步流水线启动完成")

    async def stop(self):
        """停止异步流水线"""
        self.running = False
        
        self.logger.info("停止异步流水线...")
        
        # 取消所有任务
        for task in self.tasks:
            task.cancel()
        
        # 等待任务完成
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)
        
        self.logger.info("异步流水线已停止")


async def main():
    """主函数"""
    # 设置日志
    setup_logging("INFO")
    logger = get_logger("main")
    
    # 创建流水线
    pipeline = AsyncPipeline()
    
    # 设置信号处理
    def signal_handler():
        logger.info("收到停止信号")
        asyncio.create_task(pipeline.stop())
    
    # 注册信号处理器
    import signal
    signal.signal(signal.SIGINT, lambda s, f: signal_handler())
    signal.signal(signal.SIGTERM, lambda s, f: signal_handler())
    
    try:
        # 启动流水线
        await pipeline.start()
        
        # 保持运行
        while pipeline.running:
            await asyncio.sleep(1)
            
    except KeyboardInterrupt:
        logger.info("收到键盘中断")
    except Exception as e:
        logger.error(f"流水线运行异常: {e}", exc_info=True)
    finally:
        await pipeline.stop()


if __name__ == "__main__":
    asyncio.run(main())