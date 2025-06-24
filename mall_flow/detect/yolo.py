"""YOLO目标检测模块"""

import time
from typing import List, Tuple, Optional, Dict, Any
import cv2
import numpy as np
import torch
import zmq
import msgpack
from ultralytics import YOLO
from dataclasses import dataclass
import os

from ..utils import get_logger, config_manager, Timer, MetricsLogger
from ..utils.zmq_utils import create_sub_socket, create_pub_socket
from ..utils.timing import FPSCounter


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
    """封装YOLOv8模型和ByteTrack跟踪器"""
    def __init__(
        self,
        model_name: str,
        device: torch.device,
        confidence_threshold: float,
        iou_threshold: float,
        target_classes: List[int]
    ):
        self.model = YOLO(model_name)
        self.device = device
        self.model.to(self.device)
        self.conf = confidence_threshold
        self.iou = iou_threshold
        self.target_classes = target_classes
        self.logger = get_logger("yolo_detector")
        self.logger.info(f"YOLO detector initialized with model '{model_name}' on device '{self.device}'")

    def track(self, frame: np.ndarray) -> List[Any]:
        """对单帧进行检测和跟踪"""
        # 强制重置tracker每n帧以确保正确初始化
        if not hasattr(self, '_frame_count'):
            self._frame_count = 0
            self.logger.info(f"初始化ByteTrack tracker，配置文件: /Users/harvest/project/mall_tracking/configs/bytetrack_custom.yaml")
            
        self._frame_count += 1
        
        # 每30帧重置一次tracker来强制重新初始化
        if self._frame_count % 30 == 1:
            persist = False  # 强制重启tracker
            self.logger.info(f"重置ByteTrack tracker (帧 {self._frame_count})")
        else:
            persist = True
        
        results = self.model.track(
            source=frame,
            persist=persist,
            conf=self.conf,
            iou=self.iou,
            classes=self.target_classes,
            tracker='/Users/harvest/project/mall_tracking/configs/bytetrack_custom.yaml',
            verbose=False,
            device=self.device
        )
        return results

    def extract_tracks(self, results: List[Any], camera_id: str, timestamp: float, frame_width: int, frame_height: int) -> Dict[str, Any]:
        """从跟踪结果中提取结构化数据"""
        if not results or results[0].boxes is None:
            return {
                "camera_id": camera_id,
                "timestamp": timestamp,
                "tracks": [],
                "frame_width": frame_width,
                "frame_height": frame_height
            }

        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        
        # 处理轨迹ID，如果没有则使用临时ID（从1000000开始）
        if results[0].boxes.id is not None:
            track_ids = results[0].boxes.id.int().cpu().tolist()
            self.logger.info(f"✅ ByteTrack生成了真实ID: {track_ids} for {camera_id}, 置信度: {confs.tolist()}")
        else:
            # ByteTrack前几帧可能没有ID，使用临时ID（避免与真实ID冲突）
            track_ids = list(range(1000000, 1000000 + len(boxes)))
            if len(boxes) > 0:
                self.logger.warning(f"❌ ByteTrack没有生成ID，使用临时ID for {camera_id}, 检测数量: {len(boxes)}, 置信度: {confs.tolist()}")
            
            # 调试：检查results对象的详细信息
            if len(boxes) > 0:
                self.logger.debug(f"ByteTrack调试 {camera_id}: boxes.shape={boxes.shape}, conf.shape={confs.shape}, id存在={results[0].boxes.id is not None}")
                if hasattr(results[0], 'track_id'):
                    self.logger.debug(f"results[0].track_id: {results[0].track_id}")
                self.logger.debug(f"results[0].boxes属性: {dir(results[0].boxes)}")
        
        tracks_list = []
        for i, track_id in enumerate(track_ids):
            tracks_list.append({
                "local_track_id": track_id,
                "bbox": tuple(map(float, boxes[i])),
                "confidence": float(confs[i]),
                "timestamp": timestamp
            })

        return {
            "camera_id": camera_id,
            "timestamp": timestamp,
            "tracks": tracks_list,
            "frame_width": frame_width,
            "frame_height": frame_height
        }


class PersonDetector:
    """人员检测服务 - 封装YOLO检测器和ZMQ通信 (同步模式)"""

    def __init__(
        self,
        device: str = "cpu",
        confidence_threshold: float = 0.4,
        iou_threshold: float = 0.45,
    ):
        self.device = torch.device(device)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        
        self.logger = get_logger("person_detector")
        
        self.detector = YOLODetector(
            model_name=config_manager.get_yolo_model(),
            device=self.device,
            confidence_threshold=self.confidence_threshold,
            iou_threshold=self.iou_threshold,
            target_classes=[0]
        )
        
        cameras_config = config_manager.get_cameras_config()
        self.camera_ids = list(cameras_config.keys())

        self.zmq_context = zmq.Context()
        self.zmq_subscriber = create_sub_socket(
            self.zmq_context,
            [f"frames.{cam_id}" for cam_id in self.camera_ids],
            conflate=True
        )
        self.zmq_publisher = create_pub_socket(self.zmq_context)
        
        self.running = False
        self.logger.info("PersonDetector (sync) initialized.")

    def run(self):
        """运行检测主循环"""
        self.running = True
        self.logger.info("启动检测主循环 (同步模式)...")
        fps_counter = FPSCounter()
        metrics_logger = MetricsLogger("detection_sync")

        while self.running:
            try:
                # 修复: 接收可能包含订阅信息的3部分消息
                message_parts = self.zmq_subscriber.recv_multipart()
                
                # 取最后两部分，即 topic 和 msg
                if len(message_parts) < 2:
                    continue
                
                topic, msg = message_parts[-2:]

                topic = topic.decode('utf-8')
                camera_id = topic.split('.')[-1]
                
                frame_data = msgpack.loads(msg, raw=False)
                # 使用帧数据中的时间戳，保持时间同步
                timestamp = frame_data.get("timestamp", time.time())
                frame_bytes = frame_data.get("frame")
                
                if frame_bytes is None:
                    continue
                
                frame = cv2.imdecode(np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR)
                
                results = self.detector.track(frame)
                
                tracks_data = self.detector.extract_tracks(
                    results, camera_id, timestamp, frame.shape[1], frame.shape[0]
                )

                # 始终发布消息，即使没有轨迹
                if tracks_data:
                    # 添加JPEG数据到tracks_data，避免Reid帧不匹配
                    tracks_data["jpeg_bytes"] = frame_bytes
                    pub_topic = f"tracks.{camera_id}"
                    self.zmq_publisher.send_multipart([
                        pub_topic.encode('utf-8'),
                        msgpack.dumps(tracks_data)
                    ])
                    
                    # 记录轨迹数量（包括0）
                    track_count = len(tracks_data.get("tracks", []))
                    if track_count > 0:
                        self.logger.debug(f"发布 {track_count} 个轨迹 from {camera_id}")
                    elif fps_counter.frame_count % 50 == 0:
                        self.logger.debug(f"处理帧但无轨迹 from {camera_id}")
                
                fps_counter.tick()
                if fps_counter.frame_count % 100 == 0:
                    metrics_logger.log_metric("fps", fps_counter.fps)
                    self.logger.info(f"Detection performance: {fps_counter.fps:.2f} FPS")

            except zmq.ZMQError as e:
                if e.errno == zmq.ETERM:
                    self.logger.info("ZMQ context terminated, stopping detection loop.")
                    break
                else:
                    self.logger.error(f"ZMQ error in detection loop: {e}")
            except Exception as e:
                self.logger.error(f"处理帧时发生未知错误: {e}", exc_info=True)

    def stop(self):
        """停止服务"""
        self.running = False
        self.logger.info("正在停止 PersonDetector...")
        self.zmq_subscriber.close()
        self.zmq_publisher.close()
        self.zmq_context.term()
        self.logger.info("PersonDetector 已停止。")


def main():
    """模块主入口"""
    try:
        device_str = os.getenv("REMOTE_TORCH_DEVICE", "cpu")
        confidence = config_manager.env_config.get("yolo_confidence", 0.4)
        
        detector = PersonDetector(
            device=device_str,
            confidence_threshold=float(confidence),
        )
        
        # 设置信号处理器以实现优雅关闭
        def signal_handler(sig, frame):
            detector.stop()
        
        import signal
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        detector.run()

    except Exception as e:
        get_logger("yolo_main").error(f"启动检测服务时发生未捕获的异常: {e}", exc_info=True)


if __name__ == "__main__":
    main()
