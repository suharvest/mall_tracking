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

from ..utils import get_logger, config_manager, Timer, MetricsLogger


@dataclass
class Detection:
    """检测结果"""
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str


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
        model_name: str = "yolov8n.pt",
        device: str = "cpu",
        confidence_threshold: float = 0.5,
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
        
        # 性能统计
        self.total_detections = 0
        self.total_inference_time = 0.0
        self.frame_count = 0
    
    def load_model(self) -> None:
        """加载模型"""
        try:
            self.logger.info(f"加载YOLO模型: {self.model_name}")
            
            # 检查MPS支持
            if self.device == "mps" and not torch.backends.mps.is_available():
                self.logger.warning("MPS不可用，回退到CPU")
                self.device = "cpu"
            
            # 加载模型
            self.model = YOLO(self.model_name)
            
            # 移动到指定设备
            if self.device != "cpu":
                self.model.to(self.device)
            
            # 获取类别名称
            self.class_names = self.model.names
            
            # 预热模型
            self._warmup()
            
            self.logger.info(f"模型加载完成，设备: {self.device}")
            
        except Exception as e:
            self.logger.error(f"模型加载失败: {e}")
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
    
    def detect(self, image: np.ndarray) -> List[Detection]:
        """检测图像中的目标"""
        if self.model is None:
            raise RuntimeError("模型未加载")
        
        detections = []
        
        try:
            with Timer() as timer:
                # YOLO推理
                results = self.model(
                    image,
                    conf=self.confidence_threshold,
                    iou=self.iou_threshold,
                    classes=self.target_classes,
                    verbose=False
                )
            
            inference_time = timer.elapsed_ms
            self.total_inference_time += inference_time
            self.frame_count += 1
            
            # 解析结果
            if results and len(results) > 0:
                result = results[0]
                if result.boxes is not None:
                    boxes = result.boxes
                    
                    for i in range(len(boxes)):
                        # 获取边界框
                        xyxy = boxes.xyxy[i].cpu().numpy()
                        conf = float(boxes.conf[i].cpu().numpy())
                        cls_id = int(boxes.cls[i].cpu().numpy())
                        
                        detection = Detection(
                            bbox=(float(xyxy[0]), float(xyxy[1]), 
                                  float(xyxy[2]), float(xyxy[3])),
                            confidence=conf,
                            class_id=cls_id,
                            class_name=self.class_names.get(cls_id, "unknown")
                        )
                        detections.append(detection)
            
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
            self.logger.error(f"检测失败: {e}")
            return []
    
    def detect_from_jpeg(self, jpeg_data: bytes) -> List[Detection]:
        """从JPEG数据检测"""
        try:
            # 解码JPEG
            nparr = np.frombuffer(jpeg_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                raise ValueError("JPEG解码失败")
            
            # RGB转换
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            return self.detect(image)
            
        except Exception as e:
            self.logger.error(f"JPEG检测失败: {e}")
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


class PersonDetector:
    """人体检测器（专门检测人的YOLODetector包装器）"""
    
    def __init__(
        self,
        device: str = "cpu",
        confidence_threshold: float = 0.5,
        zmq_backend_uri: str = "ipc:///tmp/mall_backend.zmq",
        zmq_frontend_uri: str = "ipc:///tmp/mall_frontend.zmq"
    ):
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.zmq_backend_uri = zmq_backend_uri
        self.zmq_frontend_uri = zmq_frontend_uri
        
        self.logger = get_logger("person_detector")
        
        # YOLO检测器
        self.detector = YOLODetector(
            model_name="yolov8n.pt",
            device=device,
            confidence_threshold=confidence_threshold,
            target_classes=[0]  # 只检测人（class_id=0）
        )
        
        # ZMQ - 订阅者和发布者分离
        self.zmq_context = zmq.Context()
        self.zmq_subscriber = self.zmq_context.socket(zmq.SUB)  # 从后端接收
        self.zmq_publisher = self.zmq_context.socket(zmq.PUB)   # 发布到前端
        
        self.running = False
        self.processing_thread: Optional[threading.Thread] = None
    
    def start(self) -> None:
        """启动检测器"""
        self.logger.info("启动人体检测器")
        
        # 加载模型
        self.detector.load_model()
        
        # 连接ZMQ - 从后端订阅帧数据
        self.zmq_subscriber.connect(self.zmq_backend_uri)
        self.zmq_subscriber.setsockopt(zmq.SUBSCRIBE, b"frames.")  # 订阅所有帧
        self.logger.info(f"检测器订阅端连接到: {self.zmq_backend_uri}")
        
        # 连接ZMQ - 向前端发布检测结果
        self.zmq_publisher.connect(self.zmq_frontend_uri)
        self.logger.info(f"检测器发布端连接到: {self.zmq_frontend_uri}")
        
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
                    
                    # 检测
                    detections = self.detector.detect_from_jpeg(frame_data["jpeg_data"])
                    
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
                    
                    # 调试：记录检测结果
                    self.logger.info(f"摄像头 {frame_data['camera_id']} 检测到 {len(detections)} 个目标")
                    
                    # 发布检测结果
                    self._publish_detections(detection_result)
                    
            except zmq.Again:
                continue
            except Exception as e:
                self.logger.error(f"处理异常: {e}")
                time.sleep(0.1)
    
    def _publish_detections(self, detection_result: DetectionResult) -> None:
        """发布检测结果"""
        try:
            # 序列化检测结果
            data = {
                "camera_id": detection_result.camera_id,
                "timestamp": detection_result.timestamp,
                "frame_number": detection_result.frame_number,
                "inference_time_ms": detection_result.inference_time_ms,
                "width": detection_result.width,
                "height": detection_result.height,
                "detections": [
                    {
                        "bbox": det.bbox,
                        "confidence": det.confidence,
                        "class_id": det.class_id,
                        "class_name": det.class_name
                    }
                    for det in detection_result.detections
                ]
            }
            
            packed_data = msgpack.packb(data)
            
            # 发送
            topic = f"detections.{detection_result.camera_id}".encode()
            self.zmq_publisher.send_multipart([topic, packed_data], zmq.NOBLOCK)
            
            # 调试日志
            if len(detection_result.detections) > 0:
                self.logger.info(f"发布检测结果: {detection_result.camera_id}, {len(detection_result.detections)} 个检测")
            
        except zmq.Again:
            self.logger.warning("检测结果发送队列满")
        except Exception as e:
            self.logger.error(f"发送检测结果失败: {e}")


async def main() -> None:
    """主函数"""
    from ..utils import setup_logging
    
    # 设置日志
    env_config = config_manager.env_config
    setup_logging(env_config["log_level"])
    
    # 创建检测器
    zmq_backend_uri = env_config.get("zmq_backend_uri", "ipc:///tmp/mall_backend.zmq")
    zmq_frontend_uri = env_config.get("zmq_frontend_uri", "ipc:///tmp/mall_frontend.zmq")
    detector = PersonDetector(
        device=env_config["torch_device"],
        zmq_backend_uri=zmq_backend_uri,
        zmq_frontend_uri=zmq_frontend_uri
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
