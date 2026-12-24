#!/usr/bin/env python3
"""异步流水线主启动脚本 - 单进程高性能版本"""

import asyncio
import ipaddress
import os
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
from mall_flow.utils.config import resolve_fusion_feature_threshold, validate_camera_sources
from mall_flow.api.async_main import app as fastapi_app, gateway as api_gateway

_STREAM_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://", "rtmp://", "rtmps://")


def is_loopback_host(host: str) -> bool:
    """Return True if host resolves syntactically to a loopback interface."""
    norm = (host or "").strip().lower().strip("[]")
    if norm == "localhost":
        return True
    try:
        return ipaddress.ip_address(norm).is_loopback
    except ValueError:
        return False


def resolve_api_bind(
    cli_host: Optional[str] = None,
    cli_port: Optional[int] = None,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[str, int]:
    """Resolve API host/port with precedence: CLI > env > safe loopback default."""
    source = os.environ if env is None else env
    raw_host = cli_host if cli_host is not None else source.get("API_HOST", "127.0.0.1")
    host = (raw_host or "").strip()
    if not host:
        raise ValueError("API_HOST must be a non-empty hostname or IP address")

    raw_port = cli_port if cli_port is not None else source.get("API_PORT", "8000")
    try:
        port = int(raw_port)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"API_PORT must be an integer, got {raw_port!r}") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"API_PORT must be in 1..65535, got {port}")
    return host, port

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
    wall_timestamp: float = 0.0  # 采集时的单调时钟(time.monotonic)，用于JPEG接口帧龄判断
    media_pts: float = 0.0       # 原始媒体PTS（单独保留，不参与多路混跑墙钟比较）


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
    seq: int = 0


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
    seq: int = 0


class AsyncPipeline:
    """异步流水线管理器"""
    
    def __init__(
        self,
        backend: Optional[str] = None,
        board: Optional[str] = None,
        api_host: Optional[str] = None,
        api_port: Optional[int] = None,
        cameras_config: Optional[str] = None,
    ):
        import uuid
        self.logger = get_logger("async_pipeline")
        self.running = False
        self.epoch: str = uuid.uuid4().hex
        if cameras_config:
            config_manager.set_cameras_config_path(cameras_config)
        self.world_bounds: Tuple[float, float, float, float] = config_manager.get_resolved_floor_bounds()
        self._fusion_seq_counter: int = 0
        self._det_seq_counters: Dict[str, int] = {}
        _ = config_manager.env_config
        self.api_host, self.api_port = resolve_api_bind(cli_host=api_host, cli_port=api_port)
        cli_norm = (backend or "").strip().lower()
        env_norm = (os.getenv("INFERENCE_BACKEND") or "").strip().lower()
        eff_backend = cli_norm or env_norm
        if eff_backend and eff_backend not in ("tensorrt", "rknn", "auto"):
            raise ValueError(
                f"run_pipeline.py 仅支持 opt-in 后端 tensorrt|rknn|auto（PyTorch 默认路径无需 --backend），实际: {eff_backend!r}"
            )
        board_norm = (board or "").strip() or (os.getenv("BOARD") or "").strip()
        self.backend_arg = cli_norm or None
        self.board_arg = board_norm or None
        self._use_backend_bundle = bool(eff_backend or board_norm)
        self.backend_bundle = None
        self.optin_trackers: Dict[str, Any] = {}
        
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
        for issue in validate_camera_sources(self.camera_config):
            self.logger.warning(f"摄像头源配置警告: {issue}")
        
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
        last_time = time.monotonic()
        last_capture_ts = 0.0
        
        container = None
        
        while self.running:
            try:
                # 使用PyAV打开视频流 (延迟打开)
                if container is None:
                    if not url.lower().startswith(_STREAM_SCHEMES) and not Path(url).exists():
                        self.logger.error(
                            f"摄像头 {camera_id} 本地视频文件不存在: {url} "
                            "(请配置 RTSP 流、设置对应 CAM_*_URL 环境变量或使用 CAMERAS_CONFIG=configs/cameras_demo.yaml)"
                        )
                        await asyncio.sleep(5.0)
                        continue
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
                
                # 处理视频中的每一帧（全链路统一使用单调时钟 time.monotonic()，media_pts单独保留）
                for frame in container.decode(video_stream):
                    if not self.running:
                        break
                    
                    current_time = time.monotonic()
                    
                    # 帧率控制 - 更精确的时间控制
                    time_elapsed = current_time - last_time
                    if time_elapsed < frame_interval:
                        # 短暂的异步等待，保持响应性
                        sleep_time = min(frame_interval - time_elapsed, 0.01)
                        await asyncio.sleep(sleep_time)
                        continue
                    
                    # 转换为numpy数组 (BGR格式)
                    frame_array = frame.to_ndarray(format='bgr24')
                    media_pts = (
                        float(frame.pts * video_stream.time_base)
                        if (frame.pts is not None and video_stream.time_base is not None)
                        else 0.0
                    )
                    capture_ts = max(current_time, last_capture_ts + 1e-4)
                    last_capture_ts = capture_ts
                    
                    # 创建帧数据包
                    frame_packet = FramePacket(
                        camera_id=camera_id,
                        timestamp=capture_ts,
                        frame_number=frame_number,
                        frame=frame_array,
                        width=frame_array.shape[1],
                        height=frame_array.shape[0],
                        fps=target_fps,
                        wall_timestamp=current_time,
                        media_pts=media_pts,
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

    def _resolve_active_reid_backend(self) -> str:
        """Resolve the active Re-ID backend name for calibrated default fusion thresholds."""
        if self._use_backend_bundle and self.backend_bundle is not None:
            from mall_flow.backends.base import HistogramReIDExtractor, ONNXReIDExtractor

            ext = self.backend_bundle.reid_extractor
            if isinstance(ext, HistogramReIDExtractor):
                return "histogram"
            if isinstance(ext, ONNXReIDExtractor):
                return "onnx"
            env_reid = (os.getenv("REID_BACKEND") or "").strip().lower()
            if env_reid:
                return env_reid
            if self.board_arg:
                from mall_flow.backends import load_board_config
                try:
                    bcfg = load_board_config(self.board_arg)
                    reid_path = str(bcfg.get("reid_model_path", "")).lower()
                    if "osnet" in reid_path:
                        return "osnet"
                    return str(bcfg.get("reid_backend", "model")).strip().lower()
                except Exception:
                    pass
            return "model"
        env_reid = (os.getenv("REID_BACKEND") or "").strip().lower()
        return env_reid or "osnet"

    def initialize_backends(self) -> None:
        """显式指定 --backend/--board 时，在启动工作器前 fail-closed 初始化推理后端与局部跟踪器"""
        if not self._use_backend_bundle:
            return
        from mall_flow.backends import create_backend_bundle
        from mall_flow.detect.local_tracker import LocalTracker

        confidence = float(config_manager.env_config.get("yolo_confidence", 0.4))
        iou_threshold = float(config_manager.env_config.get("yolo_iou_threshold", 0.5))
        self.backend_bundle = create_backend_bundle(
            camera_configs=self.camera_config,
            backend=self.backend_arg,
            board=self.board_arg,
            confidence=confidence,
            iou_threshold=iou_threshold,
        )
        try:
            self.optin_trackers = {}
            for cam_id in self.camera_ids:
                trk = LocalTracker()
                trk.track_high_thresh = max(trk.track_high_thresh, confidence)
                trk.new_track_thresh = max(trk.new_track_thresh, confidence)
                trk.track_low_thresh = min(
                    trk.track_high_thresh,
                    max(trk.track_low_thresh, round(confidence * 0.4, 3)),
                )
                self.optin_trackers[cam_id] = trk
        except Exception:
            self.backend_bundle.close()
            self.backend_bundle = None
            raise
        self.logger.info(
            f"多平台推理后端初始化成功: {self.backend_bundle.backend_name} "
            f"(yolo_confidence={confidence}, yolo_iou_threshold={iou_threshold})"
        )

    async def detection_worker(self):
        """异步检测工作器 - 多模型路由"""
        try:
            if self._use_backend_bundle and self.backend_bundle is not None:
                trackers = self.optin_trackers
                detectors = self.backend_bundle.detectors
                use_bundle = True
            else:
                from mall_flow.detect.yolo import YOLODetector
                import torch
                use_bundle = False
                device_str = config_manager.env_config.get("torch_device", "cpu")
                if device_str == "mps" and not torch.backends.mps.is_available():
                    self.logger.warning("MPS不可用，使用CPU")
                    device_str = "cpu"
                device = torch.device(device_str)
                self.logger.info(f"YOLO将使用设备: {device}")

                confidence = float(config_manager.env_config.get("yolo_confidence", 0.4))
                iou_threshold = float(config_manager.env_config.get("yolo_iou_threshold", 0.5))

                detectors = {}

                for camera_id in self.camera_ids:
                    model_key = self.camera_config[camera_id].get("model_key", "yolov8n")
                    model_name = f"models/{model_key}.pt"
                    self.logger.info(f"为摄像头 {camera_id} 加载独立YOLO+ByteTrack实例: {model_name}")
                    det = YOLODetector(
                        model_name=model_name,
                        device=device,
                        confidence_threshold=confidence,
                        iou_threshold=iou_threshold,
                        target_classes=[0]  # person class
                    )
                    # 预热初始化ByteTrack，避免后启动的摄像头重置进程共享BaseTrack._count
                    det.track(np.zeros((64, 64, 3), dtype=np.uint8))
                    detectors[camera_id] = det
            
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
                    # 使用摄像头专属检测器实例（独立局部跟踪状态）
                    detector = detectors[frame_packet.camera_id]
                    if use_bundle:
                        tracker = trackers[frame_packet.camera_id]
                        boxes = detector.detect(frame_packet.frame, conf_thresh=tracker.track_low_thresh)
                        tracks = tracker.update(boxes, frame_packet.timestamp)
                        tracks_data = {"tracks": tracks}
                    else:
                        results = detector.track(frame_packet.frame)
                        tracks_data = detector.extract_tracks(
                            results,
                            frame_packet.camera_id,
                            frame_packet.timestamp,
                            frame_packet.width,
                            frame_packet.height,
                        )
                    
                    # 恢复投影功能：检测结果立即投影到世界坐标
                    detections_with_world = []
                    
                    # 创建投影器实例（如果不存在）
                    if not hasattr(self, 'projector'):
                        from mall_flow.calib.projector import CoordinateProjector
                        self.projector = CoordinateProjector()
                    
                    for track in tracks_data.get("tracks", []):
                        bbox = track.get("bbox", [0, 0, 0, 0])
                        
                        # 投影到世界坐标并传播单应性雅可比协方差
                        proj = self.projector.project_with_covariance(
                            bbox,
                            frame_packet.camera_id,
                            confidence=track.get("confidence", 1.0),
                            frame_width=frame_packet.width,
                            frame_height=frame_packet.height,
                        )
                        
                        track_with_world = track.copy()
                        track_with_world["local_track_id"] = track.get("local_track_id", 0)
                        if proj is not None:
                            world_pos, cov_world, obs_quality = proj
                            track_with_world["world_position"] = {"x": world_pos[0], "y": world_pos[1]}
                            track_with_world["world_covariance"] = cov_world
                            track_with_world["observation_quality"] = obs_quality
                        else:
                            track_with_world["world_position"] = None
                            track_with_world["world_covariance"] = None
                            # 无世界坐标（纯Re-ID模式）时保留检测置信度，不误杀外观特征更新
                            track_with_world["observation_quality"] = float(track.get("confidence", 0.8))
                            self.logger.debug(f"投影失败: {frame_packet.camera_id}, bbox: {bbox}")
                        detections_with_world.append(track_with_world)
                    
                    # 创建检测数据包（发布时分配不可变单调序号）
                    det_seq = self._det_seq_counters.get(frame_packet.camera_id, 0) + 1
                    self._det_seq_counters[frame_packet.camera_id] = det_seq
                    detection_packet = DetectionPacket(
                        camera_id=frame_packet.camera_id,
                        timestamp=frame_packet.timestamp,
                        frame_number=frame_packet.frame_number,
                        frame=frame_packet.frame,  # 保留原始帧
                        detections=detections_with_world,
                        width=frame_packet.width,
                        height=frame_packet.height,
                        seq=det_seq,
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
            if self._use_backend_bundle and self.backend_bundle is not None:
                extractor = self.backend_bundle.reid_extractor
                extract_batch_fn = extractor.extract_batch
            else:
                from mall_flow.reid.torchreid_extractor import TorchReidExtractor
                device = config_manager.env_config.get("reid_device", "mps")
                extractor = TorchReidExtractor(
                    model_name="osnet_x0_5",
                    model_path="models/reid/osnet_x0_5_msmt17_combineall_256x128.pth",
                    device=device
                )
                extract_batch_fn = extractor.extract_features_batched
            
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
                        features_list = extract_batch_fn(crops_to_process)
                        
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
        """异步融合工作器（固定时间窗聚合，避免逐帧单路直融导致时序错位）"""
        try:
            from mall_flow.fusion.async_service import (
                AsyncCameraObservation,
                AsyncFusionCore,
                AsyncFusionResult,
                AsyncFusionService,
            )

            adjacent_map = {
                cid: cfg.get("adjacent_cameras", [])
                for cid, cfg in self.camera_config.items()
            }
            world_bounds = self.world_bounds
            fusion_cfg = config_manager.fusion_config
            active_reid_backend = self._resolve_active_reid_backend()
            feature_threshold = resolve_fusion_feature_threshold(
                reid_backend=active_reid_backend,
                fusion_cfg=fusion_cfg,
            )
            fusion_core = AsyncFusionCore(
                max_distance=float(os.getenv("FUSION_MAX_DISTANCE", fusion_cfg.get("max_position_error", 1.5))),
                feature_threshold=feature_threshold,
                spatial_weight=float(fusion_cfg.get("spatial_weight", 0.65)),
                appearance_weight=float(fusion_cfg.get("appearance_weight", 0.35)),
                min_hits=int(fusion_cfg.get("track_min_length", 3)),
                max_speed=float(fusion_cfg.get("max_speed", 3.0)),
                world_bounds=world_bounds,
                adjacent_cameras=adjacent_map,
            )

            async def _on_fusion_result(fusion_result: AsyncFusionResult):
                global_tracks = [
                    {
                        "global_id": track.global_id,
                        "world_position": (
                            {"x": track.world_position[0], "y": track.world_position[1]}
                            if track.world_position is not None else None
                        ),
                        "velocity": {"vx": track.velocity[0], "vy": track.velocity[1]},
                        "cameras": track.cameras,
                        "confidence": track.confidence,
                        "age": track.age,
                        "hit_streak": track.hit_streak,
                        "trajectory": list(track.trajectory),
                    }
                    for track in fusion_result.global_tracks
                ]

                self._fusion_seq_counter += 1
                fusion_update = GlobalTrackUpdate(
                    timestamp=fusion_result.timestamp,
                    global_tracks=global_tracks,
                    removed_tracks=fusion_result.removed_tracks,
                    fusion_info=fusion_result.fusion_info,
                    id_mapping=fusion_result.id_mapping,
                    seq=self._fusion_seq_counter,
                )

                self.latest_global_tracks = fusion_update
                # 使用融合核心的完整活跃映射替换缓存，避免过期/合并后的旧ID残留
                self.id_mapping_cache = dict(fusion_result.id_mapping)

                try:
                    await asyncio.wait_for(self.fusion_queue.put(fusion_update), timeout=0.01)
                except asyncio.TimeoutError:
                    self.logger.debug("融合队列满，跳过广播")

            fusion_service = AsyncFusionService(
                fusion_interval=0.1,
                fusion_core=fusion_core,
                on_result=_on_fusion_result,
                clock_domain="monotonic",
            )
            await fusion_service.start()
            self.logger.info("时间窗异步融合工作器已启动 (interval=0.1s)")

            try:
                while self.running:
                    feature_packet = await self.feature_queue.get()
                    try:
                        observations = []
                        for detection in feature_packet.detections:
                            world_pos = detection.get("world_position")
                            if isinstance(world_pos, dict):
                                world_position = [world_pos["x"], world_pos["y"]]
                            else:
                                world_position = world_pos

                            observations.append(
                                AsyncCameraObservation(
                                    camera_id=feature_packet.camera_id,
                                    local_track_id=detection["local_track_id"],
                                    timestamp=feature_packet.timestamp,
                                    bbox=detection["bbox"],
                                    world_position=world_position,
                                    feature=detection.get("feature"),
                                    confidence=detection["confidence"],
                                    class_name=detection.get("class_name", "person"),
                                    quality=detection.get("observation_quality", 1.0),
                                    world_covariance=detection.get("world_covariance"),
                                )
                            )

                        if observations:
                            await fusion_service.add_observations(observations)
                    except Exception as e:
                        self.logger.error(f"融合入队异常: {e}", exc_info=True)
                    finally:
                        self.feature_queue.task_done()
            finally:
                await fusion_service.stop()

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

        api_host = self.api_host
        api_port = self.api_port
        if not is_loopback_host(api_host):
            self.logger.warning(
                f"API 服务器监听非回环地址 ({api_host}:{api_port}) 且无内置鉴权；"
                "请确保仅在受信任局域网内暴露或前置反向代理/防火墙限制访问。"
            )

        # 在后台运行uvicorn
        config = uvicorn.Config(
            app=fastapi_app,
            host=api_host,
            port=api_port,
            log_level="info"
        )
        server = uvicorn.Server(config)
        
        # 创建服务器任务
        server_task = asyncio.create_task(server.serve(), name="api_server")
        self.tasks.append(server_task)
        
        self.logger.info(f"API服务器已启动: http://{api_host}:{api_port}")

    async def start(self):
        """启动异步流水线"""
        try:
            self.initialize_backends()
            self.running = True
            await self.setup_queues()
            await self.start_frame_generators()
            await self.start_workers()
            await self.start_api_server()
            self.logger.info("🎉 异步流水线启动完成")
        except Exception:
            await self.stop()
            raise

    async def stop(self):
        """停止异步流水线并幂等释放后端资源"""
        self.running = False

        self.logger.info("停止异步流水线...")

        for task in self.tasks:
            task.cancel()

        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)

        if self.backend_bundle is not None:
            self.backend_bundle.close()

        self.logger.info("异步流水线已停止")


async def main():
    """主函数"""
    import argparse
    import signal

    parser = argparse.ArgumentParser(description="Mall Flow Async Pipeline")
    parser.add_argument("--backend", type=str, choices=["tensorrt", "rknn", "auto"], default=None, help="opt-in: tensorrt | rknn | auto")
    parser.add_argument("--board", type=str, default=None, help="boards/<name>.yaml")
    parser.add_argument("--host", type=str, default=None, help="API bind host (default: API_HOST env or 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="API bind port (default: API_PORT env or 8000)")
    parser.add_argument("--cameras-config", type=str, default=None, help="Path to cameras YAML (default: CAMERAS_CONFIG env or configs/cameras_enhanced.yaml)")
    args = parser.parse_args()

    setup_logging("INFO")
    logger = get_logger("main")

    pipeline = AsyncPipeline(
        backend=args.backend,
        board=args.board,
        api_host=args.host,
        api_port=args.port,
        cameras_config=args.cameras_config,
    )

    def signal_handler():
        logger.info("收到停止信号")
        asyncio.create_task(pipeline.stop())

    signal.signal(signal.SIGINT, lambda s, f: signal_handler())
    signal.signal(signal.SIGTERM, lambda s, f: signal_handler())

    exit_code = 0
    try:
        await pipeline.start()
        while pipeline.running:
            await asyncio.sleep(1)
    except KeyboardInterrupt:
        logger.info("收到键盘中断")
    except Exception as e:
        logger.error(f"流水线启动或运行异常: {e}", exc_info=True)
        exit_code = 1
    finally:
        await pipeline.stop()
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    asyncio.run(main())