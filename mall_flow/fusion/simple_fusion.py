"""简化的融合器 - 用于异步流水线原型"""

import time
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict, deque

from ..utils import get_logger


class SimpleFusion:
    """简化的多摄像头融合器"""
    
    def __init__(self, similarity_threshold: float = 0.7):
        self.logger = get_logger("simple_fusion")
        self.similarity_threshold = similarity_threshold
        
        # 全局轨迹管理
        self.global_tracks: Dict[int, Dict[str, Any]] = {}
        self.global_id_counter = 1
        
        # 观测缓冲 - 按时间戳组织
        self.observation_buffer = deque(maxlen=100)
        self.track_timeout = 10.0  # 轨迹超时时间
        
        self.logger.info("简化融合器已初始化")
    
    def process_observations(self, observations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """处理观测数据并返回全局轨迹"""
        if not observations:
            return []
        
        # 添加观测到缓冲区
        current_time = time.time()
        for obs in observations:
            obs["fusion_timestamp"] = current_time
            self.observation_buffer.append(obs)
        
        # 处理每个观测
        for obs in observations:
            self._process_single_observation(obs)
        
        # 清理过期轨迹
        self._cleanup_expired_tracks()
        
        # 返回活跃的全局轨迹
        return self._get_active_tracks()
    
    def _process_single_observation(self, obs: Dict[str, Any]):
        """处理单个观测"""
        camera_id = obs["camera_id"]
        local_track_id = obs["local_track_id"]
        feature = obs.get("feature")
        world_pos = obs.get("world_position")
        timestamp = obs["timestamp"]
        confidence = obs.get("confidence", 0.5)
        
        # 寻找匹配的全局轨迹
        matched_global_id = self._find_matching_track(obs)
        
        if matched_global_id is not None:
            # 更新现有轨迹
            self._update_global_track(matched_global_id, obs)
        else:
            # 创建新轨迹
            self._create_new_track(obs)
    
    def _find_matching_track(self, obs: Dict[str, Any]) -> Optional[int]:
        """寻找匹配的全局轨迹"""
        camera_id = obs["camera_id"]
        local_track_id = obs["local_track_id"]
        feature = obs.get("feature")
        world_pos = obs.get("world_position")
        timestamp = obs["timestamp"]
        
        best_match = None
        best_score = 0.0
        
        for global_id, track in self.global_tracks.items():
            # 时间约束
            time_diff = timestamp - track["last_seen"]
            if time_diff > 2.0:  # 2秒时间窗口
                continue
            
            # 计算匹配分数
            score = 0.0
            
            # 1. 直接ID匹配（同摄像头）
            if camera_id in track["camera_tracks"]:
                prev_local_id = track["camera_tracks"][camera_id]
                if prev_local_id == local_track_id:
                    score += 0.8  # 直接ID匹配得分最高
            
            # 2. 特征相似度
            if feature is not None and track.get("feature") is not None:
                try:
                    similarity = np.dot(feature, track["feature"])
                    if similarity > self.similarity_threshold:
                        score += similarity * 0.6
                except:
                    pass
            
            # 3. 空间约束（如果有世界坐标）
            if world_pos and track.get("world_position"):
                try:
                    prev_pos = track["world_position"]
                    distance = np.sqrt((world_pos[0] - prev_pos[0])**2 + 
                                     (world_pos[1] - prev_pos[1])**2)
                    # 合理的移动距离（假设最大速度2m/s）
                    max_distance = time_diff * 2.0 + 1.0  # 加1米容差
                    if distance <= max_distance:
                        score += max(0, 0.4 * (1 - distance / max_distance))
                except:
                    pass
            
            if score > best_score and score > 0.3:  # 最低匹配阈值
                best_score = score
                best_match = global_id
        
        self.logger.debug(f"观测匹配: cam={camera_id}, local_id={local_track_id}, "
                         f"best_match={best_match}, score={best_score:.3f}")
        
        return best_match
    
    def _update_global_track(self, global_id: int, obs: Dict[str, Any]):
        """更新现有全局轨迹"""
        track = self.global_tracks[global_id]
        camera_id = obs["camera_id"]
        
        # 更新基本信息
        track["last_seen"] = obs["timestamp"]
        track["camera_tracks"][camera_id] = obs["local_track_id"]
        
        if camera_id not in track["cameras"]:
            track["cameras"].append(camera_id)
        
        # 更新特征（加权平均）
        if obs.get("feature") is not None:
            if track.get("feature") is not None:
                alpha = 0.7  # 新特征权重
                track["feature"] = (alpha * obs["feature"] + 
                                  (1 - alpha) * track["feature"])
                # 归一化
                norm = np.linalg.norm(track["feature"])
                if norm > 0:
                    track["feature"] = track["feature"] / norm
            else:
                track["feature"] = obs["feature"].copy()
        
        # 更新世界坐标
        if obs.get("world_position"):
            track["world_position"] = obs["world_position"]
        
        # 更新置信度
        track["confidence"] = max(track["confidence"], obs.get("confidence", 0.5))
        
        self.logger.debug(f"更新轨迹: global_id={global_id}, cam={camera_id}")
    
    def _create_new_track(self, obs: Dict[str, Any]):
        """创建新的全局轨迹"""
        global_id = self.global_id_counter
        self.global_id_counter += 1
        
        camera_id = obs["camera_id"]
        
        new_track = {
            "global_id": global_id,
            "first_seen": obs["timestamp"],
            "last_seen": obs["timestamp"],
            "cameras": [camera_id],
            "camera_tracks": {camera_id: obs["local_track_id"]},
            "feature": obs.get("feature").copy() if obs.get("feature") is not None else None,
            "world_position": obs.get("world_position"),
            "confidence": obs.get("confidence", 0.5),
            "bbox": obs.get("bbox")  # 保存最新的bbox
        }
        
        self.global_tracks[global_id] = new_track
        
        self.logger.debug(f"创建新轨迹: global_id={global_id}, cam={camera_id}")
    
    def _cleanup_expired_tracks(self):
        """清理过期轨迹"""
        current_time = time.time()
        expired_ids = []
        
        for global_id, track in self.global_tracks.items():
            if current_time - track["last_seen"] > self.track_timeout:
                expired_ids.append(global_id)
        
        for global_id in expired_ids:
            del self.global_tracks[global_id]
            self.logger.debug(f"清理过期轨迹: {global_id}")
    
    def _get_active_tracks(self) -> List[Dict[str, Any]]:
        """获取活跃轨迹列表"""
        current_time = time.time()
        active_tracks = []
        
        for global_id, track in self.global_tracks.items():
            # 只返回最近活跃的轨迹
            if current_time - track["last_seen"] <= 5.0:
                track_info = {
                    "global_id": global_id,
                    "world_position": track.get("world_position", {"x": 0, "y": 0}),
                    "cameras": track["cameras"],
                    "confidence": track["confidence"],
                    "last_seen": track["last_seen"],
                    "bbox": track.get("bbox")
                }
                
                # 添加速度信息（简化估算）
                track_info["velocity"] = {"vx": 0.0, "vy": 0.0}  # TODO: 实现速度计算
                
                active_tracks.append(track_info)
        
        return active_tracks
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        current_time = time.time()
        active_count = len([t for t in self.global_tracks.values() 
                           if current_time - t["last_seen"] <= 5.0])
        
        cross_camera_count = len([t for t in self.global_tracks.values() 
                                 if len(t["cameras"]) > 1])
        
        return {
            "total_global_tracks": len(self.global_tracks),
            "active_global_tracks": active_count,
            "cross_camera_tracks": cross_camera_count,
            "next_global_id": self.global_id_counter
        }