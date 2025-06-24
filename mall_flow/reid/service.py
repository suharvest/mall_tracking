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
from collections import defaultdict, deque
import grpc
from concurrent import futures

from ..utils import get_logger, config_manager, Timer, MetricsLogger
from ..utils.zmq_utils import create_pub_socket, create_sub_socket
from .osnet_extractor import OSNetFeatureExtractor


# 移除对 bytetrack 的依赖，定义一个简单的本地 Track 类
@dataclass
class Track:
    """一个简单的轨迹对象，用于在ReID模块内部传递数据"""
    track_id: int
    bbox: Tuple[float, float, float, float]
    score: float
    timestamp: float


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
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    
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
                    # 修复：HNSW返回距离，需要转换为相似度
                    if self.index_type == "HNSW":
                        # HNSW返回L2距离，转换为相似度（更保守的转换）
                        dist_val = float(dist)
                        if dist_val < 0.001:  # 几乎相同
                            similarity = 1.0
                        elif dist_val < 1.0:  # 相似
                            similarity = max(0.0, 1.0 - dist_val)
                        else:  # 差异很大
                            similarity = 0.0
                    else:
                        # 内积索引直接返回相似度
                        similarity = float(dist)
                        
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
        
        self.logger.debug(f"ReID关联: camera={camera_id}, candidates={len(candidates)}, threshold={self.similarity_threshold}")
        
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
            
            # 空间约束 - 修复：同摄像头内直接通过，跨摄像头才检查距离
            valid_distance = False
            if camera_id in global_track.positions:
                # 同摄像头内的轨迹，直接允许关联
                valid_distance = True
            else:
                # 跨摄像头，检查距离约束
                for cam_id, pos in global_track.positions.items():
                    distance = self.calculate_distance(camera_id, position, cam_id, pos)
                    if distance <= self.max_distance:
                        valid_distance = True
                        break
            
            self.logger.debug(f"  候选ID {global_id}: similarity={similarity:.3f}, time_diff={time_diff:.1f}s, valid_distance={valid_distance}")
            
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
            self.logger.debug(f"  创建新全局ID: {global_id} (no matches found)")
            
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
            self.logger.debug(f"  匹配到现有ID: {best_global_id}, score={best_score:.3f}")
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
    
    def cleanup_old_tracks(self, max_age: float = 10.0) -> None:
        """清理过期轨迹 - 缩短清理时间以减少"ghost"检测"""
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
    
    def __init__(self):
        self.logger = get_logger("reid_service")
        self.metrics_logger = MetricsLogger("reid_service")
        
        # 核心组件
        env_config = config_manager.env_config
        # 使用OSNet特征提取器以获得更好的重识别性能
        self.feature_extractor = OSNetFeatureExtractor(env_config.get("torch_device", "cpu"))
        self.faiss_index = FaissIndex()
        self.global_tracker = GlobalTracker(
            similarity_threshold=env_config.get("reid_threshold", 0.55),
            max_distance=env_config.get("reid_max_distance", 5.0),
            time_window=env_config.get("reid_time_window", 1.0)
        )
        
        # ZMQ
        self.zmq_context = zmq.Context()
        # 订阅 tracks 和 frames 主题
        self.zmq_subscriber = create_sub_socket(self.zmq_context, ["tracks.", "frames."], conflate=True)
        # 发布 reid 结果
        self.zmq_publisher = create_pub_socket(self.zmq_context)
        
        # 运行控制
        self.running = False
        self.processing_thread: Optional[threading.Thread] = None
        self.cleanup_thread: Optional[threading.Thread] = None
        
        # 帧缓存 - 增加容量以应对延迟
        self.frame_cache: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100))
        self.cache_timestamps: Dict[str, float] = {}
        
        self.stats_thread: Optional[threading.Thread] = None
        self.stats = {}
    
    def start(self) -> None:
        """启动ReID服务"""
        self.logger.info("启动ReID服务")
        
        # ZMQ连接已在初始化时通过辅助函数完成
        self.logger.info(f"ReID服务已连接到ZMQ代理")
        time.sleep(1) # 等待连接建立

        # 启动处理线程
        self.running = True
        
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
        
        self.stats['valid_features'] = 0
        self.stats['index_size'] = 0
    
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
        self.zmq_context.term()
        
        self.logger.info("ReID服务已停止")
    
    def _find_matching_frame_jpeg(self, camera_id: str, track_timestamp: float) -> Optional[bytes]:
        """在缓存中查找与轨迹时间戳最匹配的帧的JPEG数据"""
        best_match = None
        # 减小时间差窗口，提高匹配精度
        max_time_diff = 0.1  # 100ms
        min_diff = max_time_diff

        # 从最近的帧开始向前搜索
        cache = self.frame_cache[camera_id]
        for frame_data in reversed(cache):
            diff = abs(frame_data['timestamp'] - track_timestamp)
            if diff < min_diff:
                min_diff = diff
                best_match = frame_data
            # 假设时间戳是大致单调的，当差异开始变大时可以提前停止
            elif diff > min_diff and min_diff < max_time_diff:
                break
        
        return best_match.get("frame") if best_match else None

    def _processing_loop(self) -> None:
        """主处理循环"""
        self.logger.info("启动ReID处理循环...")
        
        # 设置接收超时，避免永久阻塞
        self.zmq_subscriber.setsockopt(zmq.RCVTIMEO, 1000)  # 1秒超时
        
        while self.running:
            try:
                message_parts = self.zmq_subscriber.recv_multipart()
                self.logger.debug(f"Reid收到消息: {len(message_parts)} 部分")
                if len(message_parts) < 2:
                    continue
                
                topic, msg = message_parts[-2:]
                topic_str = topic.decode('utf-8')
                camera_id = topic_str.split('.')[-1]
                data = msgpack.loads(msg, raw=False)

                # --- 关键修复：区分帧消息和轨迹消息 ---
                if topic_str.startswith("frames."):
                    # 这是一个帧消息，将其缓存
                    self.frame_cache[camera_id].append(data)
                    self.cache_timestamps[camera_id] = time.time()
                    self.logger.debug(f"缓存帧: cam={camera_id}, 缓存大小={len(self.frame_cache[camera_id])}, 时间戳={data.get('timestamp')}")

                elif topic_str.startswith("tracks."):
                    # 这是一个轨迹消息，进行处理
                    timestamp = data.get("timestamp", time.time())
                    tracks = data.get("tracks", [])
                    
                    # 优先使用消息中的JPEG数据（如果有）
                    jpeg_data = data.get("jpeg_bytes")
                    
                    if not jpeg_data:
                        # 如果消息中没有JPEG数据，尝试从缓存匹配
                        jpeg_data = self._find_matching_frame_jpeg(camera_id, timestamp)
                        
                        if not jpeg_data:
                            # 临时修复：如果没有精确匹配，使用最新的帧
                            cache = self.frame_cache[camera_id]
                            if cache:
                                jpeg_data = cache[-1].get("frame")
                                if jpeg_data:
                                    self.logger.debug(f"使用最新帧替代匹配帧: cam={camera_id}")
                            
                            if not jpeg_data:
                                self.logger.warning(f"缓存中无可用帧: cam={camera_id}, 缓存大小={len(cache)}")
                                continue

                    processed_tracks = []
                    for track_dict in tracks:
                        # 将帧数据临时添加到dict中，供下游函数使用
                        track_dict['jpeg_data'] = jpeg_data
                        self.logger.debug(f"处理轨迹: cam={camera_id}, id={track_dict.get('local_track_id')}")
                        global_id = self._process_track(camera_id, track_dict, timestamp)
                        
                        # 清理临时数据
                        del track_dict['jpeg_data']

                        if global_id is not None:
                            track_dict["global_id"] = global_id
                            processed_tracks.append(track_dict)
                            self.logger.debug(f"轨迹处理成功: 本地ID={track_dict.get('local_track_id')} -> 全局ID={global_id}")
                        else:
                            self.logger.warning(f"轨迹处理失败: cam={camera_id}, local_id={track_dict.get('local_track_id')}")
                    
                    if processed_tracks:
                        # 按global_id去重，保留最高置信度的轨迹
                        deduplicated_tracks = {}
                        for track in processed_tracks:
                            global_id = track["global_id"]
                            if global_id not in deduplicated_tracks:
                                deduplicated_tracks[global_id] = track
                            else:
                                # 保留置信度更高的轨迹
                                existing_confidence = deduplicated_tracks[global_id].get("confidence", 0)
                                new_confidence = track.get("confidence", 0)
                                if new_confidence > existing_confidence:
                                    self.logger.debug(f"替换重复global_id {global_id}: 本地ID {deduplicated_tracks[global_id].get('local_track_id')} -> {track.get('local_track_id')} (置信度: {existing_confidence:.3f} -> {new_confidence:.3f})")
                                    deduplicated_tracks[global_id] = track
                                else:
                                    self.logger.debug(f"保留重复global_id {global_id}: 本地ID {track.get('local_track_id')} 被丢弃，置信度较低 ({new_confidence:.3f} < {existing_confidence:.3f})")
                        
                        final_tracks = list(deduplicated_tracks.values())
                        self.logger.debug(f"去重前: {len(processed_tracks)} 轨迹，去重后: {len(final_tracks)} 轨迹")
                        
                        # 传递帧尺寸信息
                        frame_width = data.get("frame_width", 1920)
                        frame_height = data.get("frame_height", 1080)
                        self._publish_global_tracks(camera_id, final_tracks, timestamp, frame_width, frame_height)

            except zmq.Again:
                # 接收超时，继续下一次循环
                self.logger.debug("Reid接收超时，继续等待...")
                continue
            except Exception as e:
                self.logger.error(f"ReID处理异常: {e}", exc_info=True)
                time.sleep(0.1)  # 发生错误时短暂暂停
    
    def _process_track(self, camera_id: str, track_dict: Dict[str, Any], timestamp: float) -> Optional[int]:
        """处理单个轨迹，提取特征并进行关联"""
        # 1. 数据验证
        local_track_id = track_dict.get("local_track_id")
        bbox = track_dict.get("bbox")
        jpeg_data = track_dict.get("jpeg_data")

        self.logger.debug(f"处理轨迹开始: cam={camera_id}, local_id={local_track_id}, bbox={bbox is not None}, jpeg={jpeg_data is not None}")

        if local_track_id is None or bbox is None or jpeg_data is None:
            self.logger.warning(f"轨迹数据不完整，跳过: local_id={local_track_id}, bbox={bbox is not None}, jpeg={jpeg_data is not None}")
            return None

        # 2. 提取特征
        self.logger.debug(f"开始特征提取: cam={camera_id}, local_id={local_track_id}")
        feature = self.feature_extractor.extract_from_jpeg(jpeg_data, bbox)
        if np.all(feature == 0):
            if 'invalid_features' not in self.stats:
                self.stats['invalid_features'] = 0
            self.stats['invalid_features'] += 1
            self.logger.warning(f"特征提取失败: cam={camera_id}, local_id={local_track_id}")
            return None  # 特征提取失败
        
        if 'valid_features' not in self.stats:
            self.stats['valid_features'] = 0
        self.stats['valid_features'] += 1
        self.logger.debug(f"特征提取成功: cam={camera_id}, local_id={local_track_id}, 特征维度={feature.shape}")
        
        # 3. 关联或创建全局轨迹
        self.logger.debug(f"开始轨迹关联: cam={camera_id}, local_id={local_track_id}")
        global_id = self.global_tracker.associate_track(
            camera_id=camera_id,
            local_track_id=local_track_id,
            feature=feature,
            position=track_dict.get("world_position"), # 投影模块尚未运行，此项可能为空
            timestamp=timestamp,
            faiss_index=self.faiss_index
        )
        
        self.logger.debug(f"轨迹关联完成: cam={camera_id}, local_id={local_track_id} -> global_id={global_id}")
        return global_id
    
    def _publish_global_tracks(self, camera_id: str, global_tracks: List[Dict[str, Any]], timestamp: float, frame_width: int = 1920, frame_height: int = 1080) -> None:
        """发布带有全局ID的轨迹"""
        try:
            data = {
                "camera_id": camera_id,
                "timestamp": timestamp,
                "global_tracks": global_tracks,
                "frame_width": frame_width,
                "frame_height": frame_height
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
            time.sleep(5.0)  # 每5秒清理一次，减少"ghost"检测
            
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
            "cached_frames": len(self.frame_cache),
            **self.stats
        }


async def main() -> None:
    """主函数"""
    from ..utils import setup_logging
    
    # 设置日志
    env_config = config_manager.env_config
    setup_logging(env_config.get("log_level", "INFO"))
    
    # 创建ReID服务
    service = ReIDService()
    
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
