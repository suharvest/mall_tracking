"""YOLO目标检测模块"""

import asyncio
import time
import threading
from typing import List, Tuple, Optional, Dict, Any
import cv2
import numpy as np
import torch
import zmq
import msgpack
from ultralytics import YOLO
from dataclasses import dataclass
from pathlib import Path

from ..utils import get_logger, config_manager, Timer, MetricsLogger
from ..utils.zmq_utils import create_pub_socket, create_sub_socket


@dataclass
class Detection:
    """检测结果"""
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str
    track_id: Optional[int] = None


@dataclass
class DetectionResult:
    """检测结果集合"""
    camera_id: str
    timestamp: float
    frame_number: int
    detections: List[Detection]
    inference_time_ms: float
    width: int
    height: int


class YOLODetector:
    """YOLO检测器"""
    
    def __init__(
        self,
        model_name: str = "yolo11n.pt",  # 改用YOLO11
        device: str = "cpu",
        confidence_threshold: float = 0.5,  # 提高置信度阈值，减少误检
        iou_threshold: float = 0.45,
        target_classes: Optional[List[int]] = None
    ):
        self.model_name = model_name
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.target_classes = target_classes or [0]  # 默认只检测人
        
        self.logger = get_logger("yolo_detector")
        self.metrics_logger = MetricsLogger("yolo_detector")
        
        self.model: Optional[YOLO] = None
        self.class_names: Dict[int, str] = {}
        
        # 简单的轨迹记忆（用于在没有真实Track IDs时保持ID稳定）
        self.previous_detections: List[Detection] = []
        self.next_track_id = 1
        self.max_distance_threshold = 100  # 像素距离阈值
        
        # 性能统计
        self.total_detections = 0
        self.total_inference_time = 0.0
        self.frame_count = 0
    
    def load_model(self) -> None:
        """加载YOLO模型"""
        try:
            self.logger.info(f"正在加载YOLO模型: {self.model_name}")
            
            # 尝试加载YOLO11，如果失败回退到YOLOv8
            try:
                self.model = YOLO(self.model_name)
                self.logger.info(f"成功加载YOLO11模型: {self.model_name}")
            except Exception as e:
                self.logger.warning(f"加载YOLO11失败: {e}，回退到YOLOv8")
                self.model_name = "yolov8n.pt"
                self.model = YOLO(self.model_name)
                self.logger.info(f"成功加载YOLOv8模型: {self.model_name}")
            
            # 将模型移动到指定设备
            self.model.to(self.device)
            
            # 获取类别名称
            self.class_names = self.model.names
            
            self.logger.info(f"YOLO模型加载完成，支持类别: {list(self.class_names.values())}")
            
        except Exception as e:
            self.logger.error(f"加载YOLO模型失败: {e}")
            raise
    
    def _warmup(self) -> None:
        """模型预热"""
        if self.model is None:
            self.logger.warning("模型未加载，跳过预热")
            return
            
        self.logger.info("模型预热中...")
        
        # 创建虚拟输入
        dummy_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
        # 进行几次推理
        for i in range(3):
            try:
                with Timer() as timer:
                    results = self.model(dummy_image, verbose=False)
                self.logger.info(f"预热 {i+1}/3: {timer.elapsed_ms:.1f}ms")
            except Exception as e:
                self.logger.warning(f"预热失败: {e}")
        
        self.logger.info("模型预热完成")
    
    def track(self, image: np.ndarray) -> List[Detection]:
        """使用跟踪器检测和跟踪图像中的目标"""
        if self.model is None:
            raise RuntimeError("模型未加载")
        
        detections = []
        
        try:
            with Timer() as timer:
                # 尝试多种跟踪器配置策略
                results = None
                
                # 策略1: 使用默认ByteTrack
                try:
                    results = self.model.track(
                        image,
                        tracker="bytetrack.yaml",
                        conf=self.confidence_threshold,  # 使用更高的置信度阈值
                        iou=self.iou_threshold,
                        classes=self.target_classes,
                        verbose=False,
                        persist=True,
                        save=False,
                        show=False
                    )
                except Exception as e:
                    self.logger.warning(f"默认ByteTrack失败: {e}")
                
                # 策略2: 如果策略1失败，尝试不指定跟踪器（使用默认）
                if results is None or not hasattr(results[0], 'boxes') or results[0].boxes is None:
                    try:
                        results = self.model.track(
                            image,
                            conf=self.confidence_threshold,  # 使用更高的置信度阈值
                            iou=self.iou_threshold,
                            classes=self.target_classes,
                            verbose=False,
                            persist=True,
                            save=False,
                            show=False
                        )
                    except Exception as e:
                        self.logger.warning(f"默认跟踪器失败: {e}")
                
                # 策略3: 如果前面都失败，使用普通检测
                if results is None or not hasattr(results[0], 'boxes') or results[0].boxes is None:
                    try:
                        results = self.model(
                            image,
                            conf=self.confidence_threshold,  # 使用更高的置信度阈值
                            iou=self.iou_threshold,
                            classes=self.target_classes,
                            verbose=False
                        )
                    except Exception as e:
                        self.logger.error(f"普通检测也失败: {e}")
                        return []
            
            inference_time = timer.elapsed_ms
            self.total_inference_time += inference_time
            self.frame_count += 1
            
            # 解析结果 - 只保留高置信度的检测
            if results and len(results) > 0:
                result = results[0]
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes
                    
                    # 获取Track IDs（如果有的话）
                    track_ids = None
                    if hasattr(result.boxes, 'id') and result.boxes.id is not None:
                        track_ids = result.boxes.id.int().cpu().tolist()
                    
                    for i in range(len(boxes)):
                        xyxy = boxes.xyxy[i].cpu().numpy()
                        conf = float(boxes.conf[i].cpu().numpy())
                        cls_id = int(boxes.cls[i].cpu().numpy())
                        
                        # 额外过滤：只保留置信度足够高的检测
                        if conf < self.confidence_threshold:
                            continue
                        
                        # 使用Track ID（如果有），否则暂时设为None
                        track_id = track_ids[i] if track_ids is not None else None
                        
                        detection = Detection(
                            bbox=(float(xyxy[0]), float(xyxy[1]), 
                                  float(xyxy[2]), float(xyxy[3])),
                            confidence=conf,
                            class_id=cls_id,
                            class_name=self.class_names.get(cls_id, "unknown"),
                            track_id=track_id
                        )
                        detections.append(detection)
            
            # 如果没有真实的Track IDs，使用我们的位置匹配算法
            if detections and all(det.track_id is None for det in detections):
                detections = self._assign_track_ids(detections)
            
            self.total_detections += len(detections)
            
            # 记录性能指标
            if self.frame_count % 30 == 0:
                avg_inference = self.total_inference_time / self.frame_count
                self.metrics_logger.log_detection(
                    "detector", 
                    len(detections), 
                    avg_inference
                )
            
            return detections
            
        except Exception as e:
            self.logger.error(f"跟踪失败: {e}")
            return []

    def track_from_jpeg(self, jpeg_data: bytes) -> List[Detection]:
        """从JPEG数据跟踪"""
        try:
            nparr = np.frombuffer(jpeg_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                raise ValueError("JPEG解码失败")
            
            # 关键修复: 强制拷贝以确保内存布局连续
            image = image.copy()
            
            return self.track(image)
            
        except Exception as e:
            self.logger.error(f"JPEG跟踪失败: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        avg_inference = 0.0
        if self.frame_count > 0:
            avg_inference = self.total_inference_time / self.frame_count
        
        return {
            "total_frames": self.frame_count,
            "total_detections": self.total_detections,
            "avg_inference_ms": avg_inference,
            "avg_detections_per_frame": self.total_detections / max(1, self.frame_count),
            "device": self.device
        }

    def _calculate_distance(self, bbox1: Tuple[float, float, float, float], 
                           bbox2: Tuple[float, float, float, float]) -> float:
        """计算两个边界框中心点的距离"""
        x1_center = (bbox1[0] + bbox1[2]) / 2
        y1_center = (bbox1[1] + bbox1[3]) / 2
        x2_center = (bbox2[0] + bbox2[2]) / 2
        y2_center = (bbox2[1] + bbox2[3]) / 2
        
        return ((x1_center - x2_center) ** 2 + (y1_center - y2_center) ** 2) ** 0.5
    
    def _assign_track_ids(self, current_detections: List[Detection]) -> List[Detection]:
        """基于位置匹配分配Track IDs"""
        if not self.previous_detections:
            # 第一帧，直接分配新ID
            for i, detection in enumerate(current_detections):
                detection.track_id = self.next_track_id
                self.next_track_id += 1
            self.previous_detections = current_detections.copy()
            return current_detections
        
        # 匹配当前检测与之前的检测
        used_prev_ids = set()
        for current_det in current_detections:
            best_match_id = None
            min_distance = float('inf')
            
            for prev_det in self.previous_detections:
                if prev_det.track_id in used_prev_ids:
                    continue
                    
                distance = self._calculate_distance(current_det.bbox, prev_det.bbox)
                if distance < min_distance and distance < self.max_distance_threshold:
                    min_distance = distance
                    best_match_id = prev_det.track_id
            
            if best_match_id is not None:
                current_det.track_id = best_match_id
                used_prev_ids.add(best_match_id)
            else:
                # 新目标，分配新ID
                current_det.track_id = self.next_track_id
                self.next_track_id += 1
        
        self.previous_detections = current_detections.copy()
        return current_detections


class PersonDetector:
    """人体检测器（专门检测人的YOLODetector包装器）"""
    
    def __init__(
        self,
        device: str = "cpu",
        confidence_threshold: float = 0.4,
        iou_threshold: float = 0.45
    ):
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        
        self.logger = get_logger("person_detector")
        
        # YOLO检测器
        self.detector = YOLODetector(
            model_name="yolo11n.pt",
            device=self.device,
            confidence_threshold=0.3,  # 降低置信度阈值以检测更多目标
            iou_threshold=self.iou_threshold,
            target_classes=[0]  # 只检测人（class_id=0）
        )
        
        # ZMQ - 使用辅助函数创建套接字
        self.zmq_context = zmq.Context()
        # 订阅帧数据 (从代理后端)
        self.zmq_subscriber = create_sub_socket(self.zmq_context, ["frames."])
        # 发布检测结果 (到代理前端)
        self.zmq_publisher = create_pub_socket(self.zmq_context)
        
        # 添加缺失的帧计数器
        self.total_frames_processed = 0
        
        self.running = False
        self.processing_thread: Optional[threading.Thread] = None
    
    def start(self) -> None:
        """启动检测器"""
        self.logger.info("启动人体检测器")
        
        # ZMQ连接已在初始化时通过辅助函数完成
        self.logger.info(f"检测器订阅端已连接到ZMQ代理后端")
        self.logger.info(f"检测器发布端已连接到ZMQ代理前端")
        
        # 短暂等待以确保连接建立
        time.sleep(1)
        
        # 启动处理线程
        self.running = True
        self.processing_thread = threading.Thread(
            target=self._processing_loop,
            daemon=True
        )
        self.processing_thread.start()
        
        self.logger.info("人体检测器已启动")
    
    def stop(self) -> None:
        """停止检测器"""
        self.logger.info("停止人体检测器")
        
        self.running = False
        
        if self.processing_thread:
            self.processing_thread.join(timeout=5.0)
        
        # 关闭ZMQ
        self.zmq_subscriber.close()
        self.zmq_publisher.close()
        self.zmq_context.term()
        
        self.logger.info("人体检测器已停止")
    
    def _processing_loop(self) -> None:
        """处理循环"""
        # --- 关键修复：在工作线程内部加载模型 ---
        self.logger.info("工作线程启动，正在加载模型...")
        try:
            self.detector.load_model()
            self.logger.info("模型在工作线程中加载成功。")
        except Exception as e:
            self.logger.error(f"在工作线程中加载模型失败，线程退出: {e}")
            return
            
        while self.running:
            try:
                # 接收帧数据
                if self.zmq_subscriber.poll(timeout=1000):  # 1秒超时
                    try:
                        parts = self.zmq_subscriber.recv_multipart(zmq.NOBLOCK)
                        
                        if len(parts) < 2:
                            self.logger.warning(f"收到不完整的ZMQ消息: {len(parts)} 部分")
                            continue
                        
                        topic, data = parts[0], parts[1]
                        
                        # 检查数据长度 - msgpack序列化的帧数据应该至少几KB
                        if len(data) < 1000:  # 合理的最小长度
                            self.logger.warning(f"数据太短，可能不完整: {len(data)} bytes，跳过")
                            continue
                        
                        # 安全解包数据
                        try:
                            frame_data = msgpack.unpackb(data, raw=False, strict_map_key=False)
                        except (msgpack.exceptions.ExtraData, msgpack.exceptions.UnpackException) as e:
                            self.logger.warning(f"msgpack解包失败: {e}, 数据长度: {len(data)}")
                            # 尝试清理接收缓冲区
                            while self.zmq_subscriber.poll(timeout=10):
                                try:
                                    self.zmq_subscriber.recv_multipart(zmq.NOBLOCK)
                                except zmq.Again:
                                    break
                            continue
                        except Exception as e:
                            self.logger.error(f"未知解包错误: {e}")
                            continue
                    except zmq.Again:
                        continue
                    except Exception as e:
                        self.logger.error(f"接收ZMQ消息失败: {e}")
                        continue
                    
                    # 验证数据完整性
                    required_fields = ["camera_id", "timestamp", "frame_number", "jpeg_data", "width", "height"]
                    if not all(field in frame_data for field in required_fields):
                        missing = [f for f in required_fields if f not in frame_data]
                        self.logger.warning(f"帧数据缺少字段: {missing}")
                        continue
                    
                    camera_id = frame_data["camera_id"]
                    
                    # 检测
                    detections = self.detector.track_from_jpeg(frame_data["jpeg_data"])
                    
                    # 创建检测结果
                    detection_result = DetectionResult(
                        camera_id=frame_data["camera_id"],
                        timestamp=frame_data["timestamp"],
                        frame_number=frame_data["frame_number"],
                        detections=detections,
                        inference_time_ms=0.0,  # 从detector获取
                        width=frame_data["width"],
                        height=frame_data["height"]
                    )
                    
                    # 增加帧计数器
                    self.total_frames_processed += 1
                    
                    # 调试：记录检测结果
                    # 减少日志频率 - 每50帧输出一次
                    if self.total_frames_processed % 50 == 0:
                        self.logger.info(f"摄像头 {frame_data['camera_id']} 追踪到 {len(detections)} 个目标")
                    
                    # 发布检测结果
                    self._publish_tracks(detection_result)
                    
            except zmq.Again:
                continue
            except Exception as e:
                self.logger.error(f"处理异常: {e}")
                time.sleep(0.1)
    
    def _publish_tracks(self, detection_result: DetectionResult) -> None:
        """发布追踪结果"""
        try:
            # 序列化检测结果
            data = {
                "camera_id": detection_result.camera_id,
                "timestamp": detection_result.timestamp,
                "frame_number": detection_result.frame_number,
                "inference_time_ms": detection_result.inference_time_ms,
                "width": detection_result.width,
                "height": detection_result.height,
                "tracks": [
                    {
                        "bbox": det.bbox,
                        "confidence": det.confidence,
                        "class_id": det.class_id,
                        "class_name": det.class_name,
                        "track_id": det.track_id
                    }
                    for det in detection_result.detections
                ]
            }
            
            packed_data = msgpack.packb(data)
            
            # 发送
            topic = f"tracks.{detection_result.camera_id}".encode()
            self.zmq_publisher.send_multipart([topic, packed_data], zmq.NOBLOCK)
            
            # 调试日志 (减少输出频率) - 使用detector的帧计数器
            if len(detection_result.detections) > 0 and detection_result.frame_number % 50 == 0:
                self.logger.info(f"发布追踪结果: {detection_result.camera_id}, {len(detection_result.detections)} 个轨迹")
            
        except zmq.Again:
            self.logger.warning("追踪结果发送队列满")
        except Exception as e:
            self.logger.error(f"发送追踪结果失败: {e}")


async def main() -> None:
    """主函数"""
    from ..utils import setup_logging
    
    # 设置日志
    env_config = config_manager.env_config
    setup_logging(env_config.get("log_level", "INFO"))
    
    # 创建检测器
    detector = PersonDetector(
        device=env_config.get("torch_device", "cpu"),
        confidence_threshold=env_config.get("yolo_confidence", 0.4),
        iou_threshold=env_config.get("yolo_iou", 0.45)
    )
    
    try:
        detector.start()
        
        # 保持运行
        while True:
            await asyncio.sleep(1.0)
            
            # 定期打印统计
            stats = detector.detector.get_stats()
            detector.logger.info(f"检测器统计: {stats}")
            
    except KeyboardInterrupt:
        print("\n收到停止信号")
    finally:
        detector.stop()


if __name__ == "__main__":
    asyncio.run(main())
