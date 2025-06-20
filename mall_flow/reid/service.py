"""ReID重识别服务模块"""

import asyncio
import time
import threading
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
import cv2
import zmq
import msgpack
import faiss
from dataclasses import dataclass
from collections import defaultdict
import grpc
from concurrent import futures

from ..utils import get_logger, config_manager, Timer, MetricsLogger
from ..track.bytetrack import Track


@dataclass
class GlobalTrack:
    """全局轨迹"""
    global_id: int
    local_tracks: Dict[str, int]  # camera_id -> local_track_id
    feature: np.ndarray
    last_seen: float
    first_seen: float
    cameras: List[str]
    positions: Dict[str, Tuple[float, float]]  # camera_id -> (x, y)
    confidence: float


class FeatureExtractor:
    """简化的特征提取器（模拟OSNet）"""
    
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.logger = get_logger("feature_extractor")
        
        # 简化的CNN特征提取器
        self.model = self._build_model()
        self.model.to(device)
        self.model.eval()
        
        # 预处理参数
        self.input_size = (128, 256)  # 标准ReID输入尺寸
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])
    
    def _build_model(self) -> nn.Module:
        """构建简化的特征提取模型"""
        class SimpleReIDNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Sequential(
                    # Conv Block 1
                    nn.Conv2d(3, 32, 3, stride=2, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    
                    # Conv Block 2
                    nn.Conv2d(32, 64, 3, stride=2, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    
                    # Conv Block 3
                    nn.Conv2d(64, 128, 3, stride=2, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.AdaptiveAvgPool2d((1, 1))
                )
                
                self.classifier = nn.Sequential(
                    nn.Dropout(0.5),
                    nn.Linear(128, 512),
                    nn.ReLU(inplace=True),
                    nn.Linear(512, 512)  # 512-d特征向量
                )
            
            def forward(self, x):
                x = self.backbone(x)
                x = x.view(x.size(0), -1)
                x = self.classifier(x)
                return nn.functional.normalize(x, p=2, dim=1)
        
        return SimpleReIDNet()
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """预处理图像"""
        # 调整大小
        image = cv2.resize(image, self.input_size)
        
        # 归一化
        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        
        # 转换为tensor
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        return image_tensor.to(self.device)
    
    def extract_from_bbox(
        self, 
        image: np.ndarray, 
        bbox: Tuple[float, float, float, float]
    ) -> np.ndarray:
        """从边界框提取特征"""
        try:
            x1, y1, x2, y2 = map(int, bbox)
            
            # 裁剪人体区域
            h, w = image.shape[:2]
            x1 = max(0, min(w-1, x1))
            y1 = max(0, min(h-1, y1))
            x2 = max(x1+1, min(w, x2))
            y2 = max(y1+1, min(h, y2))
            
            person_crop = image[y1:y2, x1:x2]
            
            if person_crop.size == 0:
                return np.zeros(512, dtype=np.float32)
            
            # 预处理
            input_tensor = self.preprocess(person_crop)
            
            # 提取特征
            with torch.no_grad():
                features = self.model(input_tensor)
                features = features.cpu().numpy().flatten()
            
            return features.astype(np.float32)
            
        except Exception as e:
            self.logger.error(f"特征提取失败: {e}")
            return np.zeros(512, dtype=np.float32)
    
    def extract_from_jpeg(
        self, 
        jpeg_data: bytes, 
        bbox: Tuple[float, float, float, float]
    ) -> np.ndarray:
        """从JPEG数据和边界框提取特征"""
        try:
            # 解码JPEG
            nparr = np.frombuffer(jpeg_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return np.zeros(512, dtype=np.float32)
            
            # RGB转换
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            return self.extract_from_bbox(image, bbox)
            
        except Exception as e:
            self.logger.error(f"JPEG特征提取失败: {e}")
            return np.zeros(512, dtype=np.float32)


class FaissIndex:
    """Faiss索引管理器"""
    
    def __init__(self, feature_dim: int = 512, index_type: str = "HNSW"):
        self.feature_dim = feature_dim
        self.index_type = index_type
        self.logger = get_logger("faiss_index")
        
        # 创建索引
        if index_type == "HNSW":
            # Faiss HNSW索引，M是连接数参数
            M = 16  # HNSW连接数
            self.index = faiss.IndexHNSWFlat(feature_dim, M)
            self.index.hnsw.efConstruction = 64
            self.index.hnsw.efSearch = 32
        else:
            self.index = faiss.IndexFlatIP(feature_dim)  # 内积索引
        
        # 特征和ID映射
        self.features: List[np.ndarray] = []
        self.global_ids: List[int] = []
        self.id_to_idx: Dict[int, int] = {}
    
    def add_feature(self, global_id: int, feature: np.ndarray) -> None:
        """添加特征"""
        if global_id in self.id_to_idx:
            # 更新现有特征
            idx = self.id_to_idx[global_id]
            self.features[idx] = feature
            # HNSW不支持更新，需要重建索引
            if self.index_type == "HNSW":
                self._rebuild_index()
        else:
            # 添加新特征
            self.features.append(feature)
            self.global_ids.append(global_id)
            self.id_to_idx[global_id] = len(self.features) - 1
            
            # 添加到索引
            feature_2d = feature.reshape(1, -1).astype(np.float32)
            self.index.add(feature_2d)  # type: ignore
    
    def search(
        self, 
        query_feature: np.ndarray, 
        k: int = 5,
        threshold: float = 0.5
    ) -> List[Tuple[int, float]]:
        """搜索最相似的特征"""
        if len(self.features) == 0:
            return []
        
        try:
            query_2d = query_feature.reshape(1, -1).astype(np.float32)
            k_actual = min(k, len(self.features))
            if k_actual == 0:
                return []
            distances, indices = self.index.search(query_2d, k_actual)  # type: ignore
            
            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx >= 0 and idx < len(self.global_ids):
                    similarity = float(dist)  # 对于内积，距离就是相似度
                    if similarity >= threshold:
                        global_id = self.global_ids[idx]
                        results.append((global_id, similarity))
            
            return sorted(results, key=lambda x: x[1], reverse=True)
            
        except Exception as e:
            self.logger.error(f"特征搜索失败: {e}")
            return []
    
    def remove_feature(self, global_id: int) -> None:
        """移除特征（标记为删除，实际需要重建索引）"""
        if global_id in self.id_to_idx:
            idx = self.id_to_idx[global_id]
            # 标记为无效
            self.global_ids[idx] = -1
            del self.id_to_idx[global_id]
    
    def _rebuild_index(self) -> None:
        """重建索引"""
        # 过滤有效特征
        valid_features = []
        valid_ids = []
        new_id_to_idx = {}
        
        for i, (feature, global_id) in enumerate(zip(self.features, self.global_ids)):
            if global_id >= 0:
                valid_features.append(feature)
                valid_ids.append(global_id)
                new_id_to_idx[global_id] = len(valid_features) - 1
        
        # 更新数据
        self.features = valid_features
        self.global_ids = valid_ids
        self.id_to_idx = new_id_to_idx
        
        # 重建索引
        if self.index_type == "HNSW":
            M = 16  # HNSW连接数
            self.index = faiss.IndexHNSWFlat(self.feature_dim, M)
            self.index.hnsw.efConstruction = 64
            self.index.hnsw.efSearch = 32
        else:
            self.index = faiss.IndexFlatIP(self.feature_dim)
        
        # 添加特征
        if len(self.features) > 0:
            features_array = np.vstack(self.features).astype(np.float32)
            self.index.add(features_array)  # type: ignore
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "total_features": len(self.features),
            "valid_features": len([id for id in self.global_ids if id >= 0]),
            "index_type": self.index_type
        }


class GlobalTracker:
    """全局轨迹管理器"""
    
    def __init__(
        self,
        similarity_threshold: float = 0.55,
        max_distance: float = 5.0,
        time_window: float = 1.0
    ):
        self.similarity_threshold = similarity_threshold
        self.max_distance = max_distance
        self.time_window = time_window
        
        self.logger = get_logger("global_tracker")
        
        # 全局轨迹管理
        self.global_tracks: Dict[int, GlobalTrack] = {}
        self.global_id_counter = 1
        
        # 摄像头位置（从配置读取）
        self.camera_positions = self._load_camera_positions()
    
    def _load_camera_positions(self) -> Dict[str, Tuple[float, float]]:
        """加载摄像头位置"""
        positions = {}
        try:
            camera_config = config_manager.camera_config
            cameras = camera_config.get("cameras", {})
            
            for camera_id, config in cameras.items():
                if "position" in config:
                    positions[camera_id] = tuple(config["position"])
                else:
                    positions[camera_id] = (0.0, 0.0)
        except:
            pass
        
        return positions
    
    def calculate_distance(
        self, 
        camera1: str, 
        pos1: Tuple[float, float],
        camera2: str, 
        pos2: Tuple[float, float]
    ) -> float:
        """计算两个位置之间的距离"""
        if camera1 == camera2:
            # 同一摄像头内的距离
            x1, y1 = pos1
            x2, y2 = pos2
            return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        else:
            # 跨摄像头距离（使用摄像头位置）
            if camera1 in self.camera_positions and camera2 in self.camera_positions:
                cam_pos1 = self.camera_positions[camera1]
                cam_pos2 = self.camera_positions[camera2]
                # 简化：使用摄像头间距离
                return np.sqrt((cam_pos2[0] - cam_pos1[0]) ** 2 + 
                             (cam_pos2[1] - cam_pos1[1]) ** 2)
            else:
                return float('inf')
    
    def associate_track(
        self,
        camera_id: str,
        local_track_id: int,
        feature: np.ndarray,
        position: Tuple[float, float],
        timestamp: float,
        faiss_index: FaissIndex
    ) -> int:
        """关联轨迹到全局ID"""
        
        # 搜索相似特征
        candidates = faiss_index.search(
            feature, 
            k=10, 
            threshold=self.similarity_threshold
        )
        
        best_global_id = None
        best_score = 0.0
        
        # 评估候选者
        for global_id, similarity in candidates:
            if global_id not in self.global_tracks:
                continue
            
            global_track = self.global_tracks[global_id]
            
            # 时间约束
            time_diff = timestamp - global_track.last_seen
            if time_diff > self.time_window:
                continue
            
            # 空间约束
            valid_distance = False
            for cam_id, pos in global_track.positions.items():
                distance = self.calculate_distance(camera_id, position, cam_id, pos)
                if distance <= self.max_distance:
                    valid_distance = True
                    break
            
            if not valid_distance:
                continue
            
            # 计算综合得分
            score = similarity
            if score > best_score:
                best_score = score
                best_global_id = global_id
        
        # 创建新的全局轨迹或更新现有轨迹
        if best_global_id is None:
            # 创建新的全局轨迹
            global_id = self.global_id_counter
            self.global_id_counter += 1
            
            global_track = GlobalTrack(
                global_id=global_id,
                local_tracks={camera_id: local_track_id},
                feature=feature.copy(),
                last_seen=timestamp,
                first_seen=timestamp,
                cameras=[camera_id],
                positions={camera_id: position},
                confidence=1.0
            )
            
            self.global_tracks[global_id] = global_track
            faiss_index.add_feature(global_id, feature)
            
            return global_id
        else:
            # 更新现有轨迹
            global_track = self.global_tracks[best_global_id]
            global_track.local_tracks[camera_id] = local_track_id
            global_track.last_seen = timestamp
            global_track.positions[camera_id] = position
            
            if camera_id not in global_track.cameras:
                global_track.cameras.append(camera_id)
            
            # 更新特征（加权平均）
            alpha = 0.7  # 新特征权重
            global_track.feature = (alpha * feature + 
                                   (1 - alpha) * global_track.feature)
            # 归一化
            norm = np.linalg.norm(global_track.feature)
            if norm > 0:
                global_track.feature = global_track.feature / norm
            
            # 更新索引
            faiss_index.add_feature(best_global_id, global_track.feature)
            
            return best_global_id
    
    def update_track(
        self,
        global_id: int,
        camera_id: str,
        local_track_id: int,
        position: Tuple[float, float],
        timestamp: float
    ) -> None:
        """更新现有全局轨迹"""
        if global_id in self.global_tracks:
            global_track = self.global_tracks[global_id]
            global_track.local_tracks[camera_id] = local_track_id
            global_track.last_seen = timestamp
            global_track.positions[camera_id] = position
    
    def cleanup_old_tracks(self, max_age: float = 60.0) -> None:
        """清理过期轨迹"""
        current_time = time.time()
        expired_ids = []
        
        for global_id, track in self.global_tracks.items():
            if current_time - track.last_seen > max_age:
                expired_ids.append(global_id)
        
        for global_id in expired_ids:
            del self.global_tracks[global_id]
            self.logger.info(f"清理过期全局轨迹: {global_id}")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        active_tracks = len([t for t in self.global_tracks.values() 
                           if time.time() - t.last_seen < 10.0])
        
        cross_camera_tracks = len([t for t in self.global_tracks.values() 
                                 if len(t.cameras) > 1])
        
        return {
            "total_global_tracks": len(self.global_tracks),
            "active_global_tracks": active_tracks,
            "cross_camera_tracks": cross_camera_tracks
        }


class ReIDService:
    """ReID重识别服务"""
    
    def __init__(self, zmq_uri: str = "ipc:///tmp/mall.zmq"):
        self.zmq_uri = zmq_uri
        self.logger = get_logger("reid_service")
        self.metrics_logger = MetricsLogger("reid_service")
        
        # 核心组件
        env_config = config_manager.env_config
        self.feature_extractor = FeatureExtractor(env_config["torch_device"])
        self.faiss_index = FaissIndex()
        self.global_tracker = GlobalTracker(
            similarity_threshold=env_config["reid_threshold"],
            max_distance=env_config["reid_max_distance"],
            time_window=env_config["reid_time_window"]
        )
        
        # ZMQ
        self.zmq_context = zmq.Context()
        self.zmq_subscriber = self.zmq_context.socket(zmq.SUB)
        self.zmq_publisher = self.zmq_context.socket(zmq.PUB)
        
        # 运行控制
        self.running = False
        self.processing_thread: Optional[threading.Thread] = None
        self.cleanup_thread: Optional[threading.Thread] = None
        
        # 缓存管理
        self.frame_cache: Dict[str, bytes] = {}  # camera_id -> latest_jpeg
        self.cache_timestamps: Dict[str, float] = {}
    
    def start(self) -> None:
        """启动ReID服务"""
        self.logger.info("启动ReID服务")
        
        # 连接ZMQ - 直接连接到主ZMQ端口接收tracks数据
        self.zmq_subscriber.connect(self.zmq_uri)
        self.zmq_subscriber.setsockopt(zmq.SUBSCRIBE, b"tracks.")
        
        # 同时订阅帧数据用于特征提取
        frame_uri = self.zmq_uri
        frame_sub = self.zmq_context.socket(zmq.SUB)
        frame_sub.connect(frame_uri)
        frame_sub.setsockopt(zmq.SUBSCRIBE, b"frame.")
        self.frame_subscriber = frame_sub
        
        # 绑定发布器
        reid_uri = self.zmq_uri.replace("mall.zmq", "reid.zmq")
        self.zmq_publisher.bind(reid_uri)
        
        # 启动处理线程
        self.running = True
        
        # 帧缓存线程
        cache_thread = threading.Thread(
            target=self._frame_cache_loop,
            daemon=True
        )
        cache_thread.start()
        
        # 轨迹处理线程
        self.processing_thread = threading.Thread(
            target=self._processing_loop,
            daemon=True
        )
        self.processing_thread.start()
        
        # 清理线程
        self.cleanup_thread = threading.Thread(
            target=self._cleanup_loop,
            daemon=True
        )
        self.cleanup_thread.start()
        
        self.logger.info("ReID服务已启动")
    
    def stop(self) -> None:
        """停止ReID服务"""
        self.logger.info("停止ReID服务")
        
        self.running = False
        
        # 等待线程结束
        if self.processing_thread:
            self.processing_thread.join(timeout=5.0)
        if self.cleanup_thread:
            self.cleanup_thread.join(timeout=5.0)
        
        # 关闭ZMQ
        self.zmq_subscriber.close()
        self.zmq_publisher.close()
        if hasattr(self, 'frame_subscriber'):
            self.frame_subscriber.close()
        self.zmq_context.term()
        
        self.logger.info("ReID服务已停止")
    
    def _frame_cache_loop(self) -> None:
        """帧缓存循环"""
        while self.running:
            try:
                if self.frame_subscriber.poll(timeout=1000):
                    parts = self.frame_subscriber.recv_multipart(zmq.NOBLOCK)
                    
                    if len(parts) >= 2:
                        topic = parts[0]
                        data = parts[1]
                        
                        frame_data = msgpack.unpackb(data)
                        topic_str = topic.decode()
                        if not topic_str.startswith("frame."):
                            continue
                        camera_id = topic_str.split(".", 1)[1]
                        
                        # 缓存最新帧
                        self.frame_cache[camera_id] = frame_data["jpeg_data"]
                        self.cache_timestamps[camera_id] = frame_data["timestamp"]
                    else:
                        self.logger.warning(f"收到格式错误的帧消息，部分数: {len(parts)}")
                    
            except zmq.Again:
                continue
            except Exception as e:
                self.logger.error(f"帧缓存异常: {e}")
                time.sleep(0.1)
    
    def _processing_loop(self) -> None:
        """处理循环"""
        while self.running:
            try:
                # 接收轨迹数据
                if self.zmq_subscriber.poll(timeout=1000):
                    parts = self.zmq_subscriber.recv_multipart(zmq.NOBLOCK)
                    if len(parts) < 2:
                        continue
                    topic, data = parts[0], parts[1]
                    
                    track_data = msgpack.unpackb(data)
                    topic_str = topic.decode()
                    if not topic_str.startswith("tracks."):
                        continue
                    camera_id = topic_str.split(".", 1)[1]
                    
                    # 处理每个轨迹
                    global_tracks = []
                    for track_dict in track_data["tracks"]:
                        global_id = self._process_track(camera_id, track_dict)
                        if global_id is not None:
                            global_tracks.append({
                                "local_track_id": track_dict["track_id"],
                                "global_id": global_id,
                                "bbox": track_dict["bbox"],
                                "confidence": track_dict["confidence"],
                                "timestamp": track_dict["timestamp"]
                            })
                    
                    # 发布全局轨迹
                    self._publish_global_tracks(camera_id, global_tracks)
                    
            except zmq.Again:
                continue
            except Exception as e:
                self.logger.error(f"ReID处理异常: {e}")
                time.sleep(0.1)
    
    def _process_track(self, camera_id: str, track_dict: Dict[str, Any]) -> Optional[int]:
        """处理单个轨迹"""
        try:
            local_track_id = track_dict["track_id"]
            bbox = tuple(track_dict["bbox"])
            timestamp = track_dict["timestamp"]
            
            # 获取轨迹中心位置
            x1, y1, x2, y2 = bbox
            position = ((x1 + x2) / 2, (y1 + y2) / 2)
            
            # 提取特征
            if camera_id in self.frame_cache:
                jpeg_data = self.frame_cache[camera_id]
                feature = self.feature_extractor.extract_from_jpeg(jpeg_data, bbox)
                
                # 关联全局ID
                global_id = self.global_tracker.associate_track(
                    camera_id=camera_id,
                    local_track_id=local_track_id,
                    feature=feature,
                    position=position,
                    timestamp=timestamp,
                    faiss_index=self.faiss_index
                )
                
                return global_id
            
            return None
            
        except Exception as e:
            self.logger.error(f"轨迹处理失败: {e}")
            return None
    
    def _publish_global_tracks(self, camera_id: str, global_tracks: List[Dict[str, Any]]) -> None:
        """发布全局轨迹"""
        try:
            data = {
                "camera_id": camera_id,
                "timestamp": time.time(),
                "global_tracks": global_tracks
            }
            
            packed_data = msgpack.packb(data)
            
            topic = f"reid.{camera_id}".encode()
            self.zmq_publisher.send_multipart([topic, packed_data], zmq.NOBLOCK)
            
        except zmq.Again:
            self.logger.warning("ReID结果发送队列满")
        except Exception as e:
            self.logger.error(f"发送ReID结果失败: {e}")
    
    def _cleanup_loop(self) -> None:
        """清理循环"""
        while self.running:
            time.sleep(30.0)  # 每30秒清理一次
            
            try:
                # 清理过期轨迹
                self.global_tracker.cleanup_old_tracks()
                
                # 清理过期帧缓存
                current_time = time.time()
                expired_cameras = []
                for camera_id, timestamp in self.cache_timestamps.items():
                    if current_time - timestamp > 30.0:  # 30秒过期
                        expired_cameras.append(camera_id)
                
                for camera_id in expired_cameras:
                    if camera_id in self.frame_cache:
                        del self.frame_cache[camera_id]
                    if camera_id in self.cache_timestamps:
                        del self.cache_timestamps[camera_id]
                
            except Exception as e:
                self.logger.error(f"清理异常: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self.global_tracker.get_stats(),
            **self.faiss_index.get_stats(),
            "cached_frames": len(self.frame_cache)
        }


async def main() -> None:
    """主函数"""
    from ..utils import setup_logging
    
    # 设置日志
    env_config = config_manager.env_config
    setup_logging(env_config["log_level"])
    
    # 创建ReID服务
    service = ReIDService(env_config["zmq_uri"])
    
    try:
        service.start()
        
        # 保持运行
        while True:
            await asyncio.sleep(30.0)
            
            # 定期打印统计
            stats = service.get_stats()
            service.logger.info(f"ReID服务统计: {stats}")
            
    except KeyboardInterrupt:
        print("\n收到停止信号")
    finally:
        service.stop()


if __name__ == "__main__":
    asyncio.run(main())
