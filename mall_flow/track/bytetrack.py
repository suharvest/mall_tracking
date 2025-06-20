"""ByteTrack目标跟踪模块"""

import asyncio
import time
import threading
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import zmq
import msgpack
from dataclasses import dataclass
from collections import defaultdict
from scipy.optimize import linear_sum_assignment

from ..utils import get_logger, config_manager, Timer, MetricsLogger
from ..detect.yolo import Detection


@dataclass
class Track:
    """跟踪轨迹"""
    track_id: int
    camera_id: str
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    timestamp: float
    frame_number: int
    state: str  # "confirmed", "tentative", "lost"
    age: int  # 轨迹存在的帧数
    hits: int  # 检测匹配次数
    time_since_update: int  # 自上次更新后的帧数
    
    def center(self) -> Tuple[float, float]:
        """获取边界框中心点"""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    def area(self) -> float:
        """获取边界框面积"""
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


def iou(bbox1: Tuple[float, float, float, float], 
        bbox2: Tuple[float, float, float, float]) -> float:
    """计算两个边界框的IoU"""
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # 计算交集
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # 计算并集
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    if union <= 0:
        return 0.0
    
    return intersection / union


class KalmanFilter:
    """简化的卡尔曼滤波器用于轨迹预测"""
    
    def __init__(self):
        # 状态向量: [x, y, w, h, vx, vy, vw, vh]
        self.state = np.zeros(8)
        self.covariance = np.eye(8) * 1000
        
        # 状态转移矩阵
        self.F = np.eye(8)
        self.F[0, 4] = 1  # x += vx
        self.F[1, 5] = 1  # y += vy
        self.F[2, 6] = 1  # w += vw
        self.F[3, 7] = 1  # h += vh
        
        # 观测矩阵
        self.H = np.eye(4, 8)
        
        # 过程噪声
        self.Q = np.eye(8) * 0.1
        
        # 观测噪声
        self.R = np.eye(4) * 1.0
    
    def predict(self) -> np.ndarray:
        """预测下一个状态"""
        # 添加数值稳定性检查
        if np.any(np.isnan(self.state)) or np.any(np.isinf(self.state)):
            self.state = np.zeros(8)
        
        if np.any(np.isnan(self.covariance)) or np.any(np.isinf(self.covariance)):
            self.covariance = np.eye(8) * 1000
        
        self.state = self.F @ self.state
        
        # 安全的协方差更新
        try:
            self.covariance = self.F @ self.covariance @ self.F.T + self.Q
            # 确保协方差矩阵是正定的
            self.covariance = (self.covariance + self.covariance.T) / 2
            eigenvals = np.linalg.eigvals(self.covariance)
            if np.any(eigenvals <= 0):
                self.covariance += np.eye(8) * 1e-6
        except:
            # 如果计算失败，重置协方差矩阵
            self.covariance = np.eye(8) * 1000
            
        return self.state[:4]  # 返回 [x, y, w, h]
    
    def update(self, measurement: np.ndarray) -> None:
        """用观测值更新状态"""
        # 计算卡尔曼增益
        S = self.H @ self.covariance @ self.H.T + self.R
        K = self.covariance @ self.H.T @ np.linalg.inv(S)
        
        # 更新状态和协方差
        residual = measurement - self.H @ self.state
        self.state = self.state + K @ residual
        self.covariance = (np.eye(8) - K @ self.H) @ self.covariance
    
    def init_from_bbox(self, bbox: Tuple[float, float, float, float]) -> None:
        """从边界框初始化状态"""
        x1, y1, x2, y2 = bbox
        x = (x1 + x2) / 2
        y = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        
        self.state[:4] = [x, y, w, h]
        self.state[4:] = 0  # 初始速度为0
    
    def get_bbox(self) -> Tuple[float, float, float, float]:
        """从状态获取边界框"""
        x, y, w, h = self.state[:4]
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2
        return (float(x1), float(y1), float(x2), float(y2))


class ByteTracker:
    """ByteTrack跟踪器"""
    
    def __init__(
        self,
        camera_id: str,
        high_threshold: float = 0.6,
        low_threshold: float = 0.1,
        match_threshold: float = 0.8,
        max_time_lost: int = 30,
        min_hits: int = 3
    ):
        self.camera_id = camera_id
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.match_threshold = match_threshold
        self.max_time_lost = max_time_lost
        self.min_hits = min_hits
        
        self.logger = get_logger(f"bytetrack.{camera_id}")
        self.metrics_logger = MetricsLogger(f"bytetrack.{camera_id}")
        
        # 轨迹管理
        self.tracks: List[Track] = []
        self.track_id_counter = 1
        self.frame_count = 0
        
        # 卡尔曼滤波器
        self.kalman_filters: Dict[int, KalmanFilter] = {}
        
        # 性能统计
        self.total_tracks = 0
        self.active_tracks = 0
    
    def predict(self) -> None:
        """预测所有轨迹的下一个状态"""
        for track in self.tracks:
            if track.track_id in self.kalman_filters:
                predicted_bbox = self.kalman_filters[track.track_id].predict()
                # 更新轨迹的预测位置（可选）
    
    def update(
        self, 
        detections: List[Detection],
        timestamp: float,
        frame_number: int
    ) -> List[Track]:
        """更新跟踪器"""
        self.frame_count += 1
        
        # 预测所有轨迹
        self.predict()
        
        # 分离高置信度和低置信度检测
        high_detections = [d for d in detections if d.confidence >= self.high_threshold]
        low_detections = [d for d in detections if self.low_threshold <= d.confidence < self.high_threshold]
        
        # 第一次匹配：确认的轨迹 vs 高置信度检测
        confirmed_tracks = [t for t in self.tracks if t.state == "confirmed"]
        matches_1, unmatched_tracks_1, unmatched_dets_1 = self._associate(
            confirmed_tracks, high_detections
        )
        
        # 更新匹配的轨迹
        for track_idx, det_idx in matches_1:
            track = confirmed_tracks[track_idx]
            detection = high_detections[det_idx]
            self._update_track(track, detection, timestamp, frame_number)
        
        # 第二次匹配：未匹配的轨迹 vs 低置信度检测
        unmatched_tracks = [confirmed_tracks[i] for i in unmatched_tracks_1]
        unmatched_detections = [high_detections[i] for i in unmatched_dets_1] + low_detections
        
        matches_2, unmatched_tracks_2, unmatched_dets_2 = self._associate(
            unmatched_tracks, unmatched_detections
        )
        
        # 更新第二次匹配的轨迹
        for track_idx, det_idx in matches_2:
            track = unmatched_tracks[track_idx]
            detection = unmatched_detections[det_idx]
            self._update_track(track, detection, timestamp, frame_number)
        
        # 处理未匹配的轨迹
        all_unmatched_tracks = (
            [confirmed_tracks[i] for i in unmatched_tracks_1 if i not in [m[0] for m in matches_2]] +
            [unmatched_tracks[i] for i in unmatched_tracks_2]
        )
        
        for track in all_unmatched_tracks:
            track.time_since_update += 1
            if track.time_since_update > self.max_time_lost:
                track.state = "lost"
        
        # 创建新轨迹
        remaining_detections = [unmatched_detections[i] for i in unmatched_dets_2]
        for detection in remaining_detections:
            if detection.confidence >= self.high_threshold:
                self._create_track(detection, timestamp, frame_number)
        
        # 删除丢失的轨迹
        self.tracks = [t for t in self.tracks if t.state != "lost"]
        
        # 更新统计
        self.active_tracks = len([t for t in self.tracks if t.state == "confirmed"])
        
        return self.tracks
    
    def _associate(
        self, 
        tracks: List[Track], 
        detections: List[Detection]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """关联轨迹和检测"""
        if len(tracks) == 0 or len(detections) == 0:
            return [], list(range(len(tracks))), list(range(len(detections)))
        
        # 计算IoU矩阵
        iou_matrix = np.zeros((len(tracks), len(detections)))
        for i, track in enumerate(tracks):
            for j, detection in enumerate(detections):
                iou_matrix[i, j] = iou(track.bbox, detection.bbox)
        
        # 匈牙利算法匹配
        if iou_matrix.max() > 0:
            matched_indices = linear_sum_assignment(-iou_matrix)
            matches = list(zip(matched_indices[0], matched_indices[1]))
            
            # 过滤低IoU匹配
            matches = [(i, j) for i, j in matches 
                      if iou_matrix[i, j] >= self.match_threshold]
        else:
            matches = []
        
        # 未匹配的轨迹和检测
        unmatched_tracks = [i for i in range(len(tracks)) 
                           if i not in [m[0] for m in matches]]
        unmatched_detections = [j for j in range(len(detections)) 
                               if j not in [m[1] for m in matches]]
        
        return matches, unmatched_tracks, unmatched_detections
    
    def _update_track(
        self, 
        track: Track, 
        detection: Detection, 
        timestamp: float,
        frame_number: int
    ) -> None:
        """更新轨迹"""
        track.bbox = detection.bbox
        track.confidence = detection.confidence
        track.timestamp = timestamp
        track.frame_number = frame_number
        track.hits += 1
        track.time_since_update = 0
        track.age += 1
        
        # 状态转换
        if track.state == "tentative" and track.hits >= self.min_hits:
            track.state = "confirmed"
        
        # 更新卡尔曼滤波器
        if track.track_id in self.kalman_filters:
            kf = self.kalman_filters[track.track_id]
            x1, y1, x2, y2 = detection.bbox
            x = (x1 + x2) / 2
            y = (y1 + y2) / 2
            w = x2 - x1
            h = y2 - y1
            kf.update(np.array([x, y, w, h]))
    
    def _create_track(
        self, 
        detection: Detection, 
        timestamp: float,
        frame_number: int
    ) -> Track:
        """创建新轨迹"""
        track = Track(
            track_id=self.track_id_counter,
            camera_id=self.camera_id,
            bbox=detection.bbox,
            confidence=detection.confidence,
            timestamp=timestamp,
            frame_number=frame_number,
            state="tentative",
            age=1,
            hits=1,
            time_since_update=0
        )
        
        # 创建卡尔曼滤波器
        kf = KalmanFilter()
        kf.init_from_bbox(detection.bbox)
        self.kalman_filters[track.track_id] = kf
        
        self.tracks.append(track)
        self.track_id_counter += 1
        self.total_tracks += 1
        
        return track
    
    def get_confirmed_tracks(self) -> List[Track]:
        """获取确认的轨迹"""
        return [t for t in self.tracks if t.state == "confirmed"]
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "total_tracks": self.total_tracks,
            "active_tracks": self.active_tracks,
            "tentative_tracks": len([t for t in self.tracks if t.state == "tentative"]),
            "frame_count": self.frame_count
        }


class MultiCameraTracker:
    """多摄像头跟踪器协调器"""
    
    def __init__(
        self, 
        zmq_backend_uri: str = "ipc:///tmp/mall_backend.zmq",
        zmq_frontend_uri: str = "ipc:///tmp/mall_frontend.zmq"
    ):
        self.zmq_backend_uri = zmq_backend_uri
        self.zmq_frontend_uri = zmq_frontend_uri
        self.logger = get_logger("multi_camera_tracker")
        
        # 每个摄像头的跟踪器
        self.trackers: Dict[str, ByteTracker] = {}
        
        # ZMQ - 订阅者和发布者分离
        self.zmq_context = zmq.Context()
        self.zmq_subscriber = self.zmq_context.socket(zmq.SUB)  # 从后端接收检测结果
        self.zmq_publisher = self.zmq_context.socket(zmq.PUB)   # 发布到前端
        
        self.running = False
        self.processing_thread: Optional[threading.Thread] = None
    
    def start(self) -> None:
        """启动跟踪器"""
        self.logger.info("启动多摄像头跟踪器")
        
        # 初始化摄像头跟踪器
        camera_list = config_manager.get_camera_list()
        for camera_id in camera_list:
            self.trackers[camera_id] = ByteTracker(camera_id)
        
        # 连接ZMQ - 从后端订阅检测结果
        self.zmq_subscriber.connect(self.zmq_backend_uri)
        self.zmq_subscriber.setsockopt(zmq.SUBSCRIBE, b"detections.")
        self.logger.info(f"跟踪器订阅端连接到: {self.zmq_backend_uri}")
        
        # 连接ZMQ - 向前端发布跟踪结果
        self.zmq_publisher.connect(self.zmq_frontend_uri)
        self.logger.info(f"跟踪器发布端连接到: {self.zmq_frontend_uri}")
        
        # 启动处理线程
        self.running = True
        self.processing_thread = threading.Thread(
            target=self._processing_loop,
            daemon=True
        )
        self.processing_thread.start()
        
        self.logger.info("多摄像头跟踪器已启动")
    
    def stop(self) -> None:
        """停止跟踪器"""
        self.logger.info("停止多摄像头跟踪器")
        
        self.running = False
        
        if self.processing_thread:
            self.processing_thread.join(timeout=5.0)
        
        # 关闭ZMQ
        self.zmq_subscriber.close()
        self.zmq_publisher.close()
        self.zmq_context.term()
        
        self.logger.info("多摄像头跟踪器已停止")
    
    def _processing_loop(self) -> None:
        """处理循环"""
        while self.running:
            try:
                # 接收检测数据
                if self.zmq_subscriber.poll(timeout=1000):
                    topic, data = self.zmq_subscriber.recv_multipart(zmq.NOBLOCK)
                    
                    # 解包数据
                    detection_data = msgpack.unpackb(data)
                    camera_id = detection_data["camera_id"]
                    
                    # 调试日志
                    num_detections = len(detection_data.get("detections", []))
                    if num_detections > 0:
                        self.logger.info(f"接收到检测数据: {camera_id}, {num_detections} 个检测")
                    
                    if camera_id not in self.trackers:
                        continue
                    
                    # 转换检测结果
                    detections = []
                    for det_dict in detection_data["detections"]:
                        detection = Detection(
                            bbox=tuple(det_dict["bbox"]),
                            confidence=det_dict["confidence"],
                            class_id=det_dict["class_id"],
                            class_name=det_dict["class_name"]
                        )
                        detections.append(detection)
                    
                    # 更新跟踪器
                    tracker = self.trackers[camera_id]
                    tracks = tracker.update(
                        detections,
                        detection_data["timestamp"],
                        detection_data["frame_number"]
                    )
                    
                    # 发布跟踪结果
                    self._publish_tracks(camera_id, tracks)
                    
            except zmq.Again:
                continue
            except Exception as e:
                self.logger.error(f"处理异常: {e}")
                time.sleep(0.1)
    
    def _publish_tracks(self, camera_id: str, tracks: List[Track]) -> None:
        """发布跟踪结果"""
        try:
            # 发布所有轨迹，包括tentative的，用于调试和坐标变换
            valid_tracks = [t for t in tracks if t.state in ["confirmed", "tentative"]]
            
            data = {
                "camera_id": camera_id,
                "timestamp": time.time(),
                "tracks": [
                    {
                        "track_id": track.track_id,
                        "bbox": track.bbox,
                        "confidence": track.confidence,
                        "timestamp": track.timestamp,
                        "frame_number": track.frame_number,
                        "state": track.state,
                        "age": track.age,
                        "hits": track.hits
                    }
                    for track in valid_tracks
                ]
            }
            
            packed_data = msgpack.packb(data)
            
            # 发送
            topic = f"tracks.{camera_id}".encode()
            self.zmq_publisher.send_multipart([topic, packed_data], zmq.NOBLOCK)
            
        except zmq.Again:
            self.logger.warning("跟踪结果发送队列满")
        except Exception as e:
            self.logger.error(f"发送跟踪结果失败: {e}")


async def main() -> None:
    """主函数"""
    from ..utils import setup_logging
    
    # 设置日志
    env_config = config_manager.env_config
    setup_logging(env_config["log_level"])
    
    # 创建跟踪器
    zmq_backend_uri = env_config.get("zmq_backend_uri", "ipc:///tmp/mall_backend.zmq")
    zmq_frontend_uri = env_config.get("zmq_frontend_uri", "ipc:///tmp/mall_frontend.zmq")
    tracker = MultiCameraTracker(
        zmq_backend_uri=zmq_backend_uri,
        zmq_frontend_uri=zmq_frontend_uri
    )
    
    try:
        tracker.start()
        
        # 保持运行
        while True:
            await asyncio.sleep(10.0)
            
            # 定期打印统计
            for camera_id, bytetracker in tracker.trackers.items():
                stats = bytetracker.get_stats()
                tracker.logger.info(f"摄像头 {camera_id} 跟踪统计: {stats}")
            
    except KeyboardInterrupt:
        print("\n收到停止信号")
    finally:
        tracker.stop()


if __name__ == "__main__":
    asyncio.run(main())
