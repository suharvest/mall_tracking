"""全局轨迹管理模块"""

import time
import threading
from typing import Dict, List, Optional, Tuple
import numpy as np

from .types import GlobalTrack, FusedPosition
from ..utils import get_logger


class GlobalIDGenerator:
    """全局ID生成器"""
    
    def __init__(self, start_id: int = 1):
        self._current_id = start_id
        self._lock = threading.Lock()
        
    def generate(self) -> int:
        """生成新的全局ID"""
        with self._lock:
            new_id = self._current_id
            self._current_id += 1
            return new_id
    
    def reset(self, start_id: int = 1):
        """重置ID生成器"""
        with self._lock:
            self._current_id = start_id


class TrackLifecycle:
    """轨迹生命周期管理"""
    
    def __init__(self):
        self.logger = get_logger("track_lifecycle")
        self.max_age = 10.0  # 最大生存时间（秒）
        self.max_missed_updates = 30  # 最大连续丢失更新次数
        self.min_length = 3  # 最小轨迹长度
        
    def update(self, track: GlobalTrack):
        """更新轨迹生命周期状态"""
        current_time = time.time()
        
        # 检查是否过期
        if self._is_expired(track, current_time):
            track.status = 'expired'
            self.logger.debug(f"轨迹 {track.global_id} 已过期")
            
        # 检查是否丢失过多更新
        elif self._is_lost(track):
            track.status = 'lost'
            self.logger.debug(f"轨迹 {track.global_id} 丢失过多更新")
            
        # 检查是否为有效轨迹
        elif self._is_valid(track):
            track.status = 'active'
            
        else:
            track.status = 'tentative'
    
    def _is_expired(self, track: GlobalTrack, current_time: float) -> bool:
        """检查轨迹是否过期"""
        age = current_time - track.creation_time
        time_since_update = current_time - track.last_update_time
        
        return age > self.max_age or time_since_update > 5.0
    
    def _is_lost(self, track: GlobalTrack) -> bool:
        """检查轨迹是否丢失"""
        return track.missed_updates > self.max_missed_updates
    
    def _is_valid(self, track: GlobalTrack) -> bool:
        """检查轨迹是否有效"""
        return len(track.history) >= self.min_length
    
    def should_delete(self, track: GlobalTrack) -> bool:
        """检查是否应该删除轨迹"""
        return hasattr(track, 'status') and track.status in ['expired', 'lost']


class GlobalTrackManager:
    """全局轨迹管理器"""
    
    def __init__(self):
        self.logger = get_logger("global_track_manager")
        self.active_tracks: Dict[int, GlobalTrack] = {}
        self.id_generator = GlobalIDGenerator()
        self.lifecycle_manager = TrackLifecycle()
        
        # 轨迹合并和分裂参数
        self.merge_distance_threshold = 0.5  # 轨迹合并距离阈值（米）
        self.split_confidence_threshold = 0.3  # 轨迹分裂置信度阈值
        
        # 统计信息
        self.stats = {
            'created_tracks': 0,
            'deleted_tracks': 0,
            'merged_tracks': 0,
            'split_tracks': 0
        }
        
    def create_new_track(self, global_id: Optional[int] = None) -> GlobalTrack:
        """创建新的全局轨迹.
        如果提供了 global_id (来自ReID), 则使用它。否则，生成一个新ID。
        """
        if global_id is None:
            new_id = self.id_generator.generate()
        else:
            new_id = global_id
            # 确保ID生成器不会在未来与这个ID冲突
            if new_id >= self.id_generator._current_id:
                self.id_generator._current_id = new_id + 1

        track = GlobalTrack(global_id=new_id)
        track.status = 'tentative'
        
        self.active_tracks[new_id] = track
        self.stats['created_tracks'] += 1
        
        self.logger.debug(f"创建新轨迹: {new_id}")
        return track
    
    def update_tracks(self, track_updates: List[Tuple[int, FusedPosition]]):
        """批量更新轨迹"""
        for global_id, fused_position in track_updates:
            if global_id in self.active_tracks:
                track = self.active_tracks[global_id]
                track.update(fused_position)
                self.lifecycle_manager.update(track)
            else:
                self.logger.warning(f"尝试更新不存在的轨迹: {global_id}")
    
    def cleanup_expired_tracks(self):
        """清理过期轨迹"""
        expired_ids = []
        
        for global_id, track in self.active_tracks.items():
            self.lifecycle_manager.update(track)
            
            if self.lifecycle_manager.should_delete(track):
                expired_ids.append(global_id)
        
        # 删除过期轨迹
        for global_id in expired_ids:
            if global_id in self.active_tracks:
                del self.active_tracks[global_id]
                self.stats['deleted_tracks'] += 1
                self.logger.debug(f"删除过期轨迹: {global_id}")
    
    def merge_tracks(self, track_id1: int, track_id2: int) -> Optional[int]:
        """合并两条轨迹"""
        if track_id1 not in self.active_tracks or track_id2 not in self.active_tracks:
            self.logger.warning(f"尝试合并不存在的轨迹: {track_id1}, {track_id2}")
            return None
            
        track1 = self.active_tracks[track_id1]
        track2 = self.active_tracks[track_id2]
        
        # 检查是否满足合并条件
        if not self._can_merge_tracks(track1, track2):
            return None
        
        # 选择更长的轨迹作为主轨迹
        if len(track1.history) >= len(track2.history):
            main_track, merge_track = track1, track2
            main_id, merge_id = track_id1, track_id2
        else:
            main_track, merge_track = track2, track1
            main_id, merge_id = track_id2, track_id1
        
        # 合并历史
        main_track.merge_history(merge_track.history)
        
        # 合并外观历史
        if hasattr(merge_track, 'appearance_history'):
            if not hasattr(main_track, 'appearance_history'):
                main_track.appearance_history = []
            main_track.appearance_history.extend(merge_track.appearance_history)
        
        # 删除被合并的轨迹
        del self.active_tracks[merge_id]
        self.stats['merged_tracks'] += 1
        
        self.logger.info(f"合并轨迹: {merge_id} -> {main_id}")
        return main_id
    
    def _can_merge_tracks(self, track1: GlobalTrack, track2: GlobalTrack) -> bool:
        """检查是否可以合并两条轨迹"""
        # 1. 检查距离
        if track1.current_position is None or track2.current_position is None:
            return False
            
        distance = np.linalg.norm(track1.current_position - track2.current_position)
        if distance > self.merge_distance_threshold:
            return False
        
        # 2. 检查时间间隔
        time_diff = abs(track1.last_timestamp - track2.last_timestamp)
        if time_diff > 1.0:  # 1秒内
            return False
        
        # 3. 检查轨迹质量
        if len(track1.history) < 2 or len(track2.history) < 2:
            return False
        
        # 4. 检查速度一致性
        if track1.current_velocity is not None and track2.current_velocity is not None:
            velocity_diff = np.linalg.norm(track1.current_velocity - track2.current_velocity)
            if velocity_diff > 1.0:  # 速度差异过大
                return False
        
        return True
    
    def find_closest_track(self, position: np.ndarray) -> Tuple[Optional[GlobalTrack], float]:
        """为给定位置找到空间上最近的活跃轨迹"""
        best_match = None
        min_dist = float('inf')

        for track in self.active_tracks.values():
            if track.current_position is None:
                continue
            
            dist = np.linalg.norm(track.current_position - position)
            if dist < min_dist:
                min_dist = dist
                best_match = track
        
        return best_match, min_dist

    def split_track(self, track_id: int, split_time: float) -> Optional[int]:
        """分割轨迹"""
        if track_id not in self.active_tracks:
            self.logger.warning(f"尝试分割不存在的轨迹: {track_id}")
            return None
            
        original_track = self.active_tracks[track_id]
        
        # 检查是否有足够的历史进行分割
        if len(original_track.history) < 6:  # 至少6个点
            return None
        
        # 创建新轨迹
        new_track = self.create_new_track()
        
        # 分割历史
        split_index = self._find_split_index(original_track.history, split_time)
        
        if split_index <= 1 or split_index >= len(original_track.history) - 1:
            # 分割点不合适，删除新创建的轨迹
            del self.active_tracks[new_track.global_id]
            return None
        
        # 移动后半部分历史到新轨迹
        new_track.history = original_track.history[split_index:]
        original_track.history = original_track.history[:split_index]
        
        # 更新新轨迹的状态
        if new_track.history:
            last_position = new_track.history[-1]
            new_track.current_position = last_position.position
            new_track.current_velocity = last_position.velocity
            new_track.last_timestamp = max(
                obs.timestamp for obs in last_position.raw_observations
            )
        
        self.stats['split_tracks'] += 1
        self.logger.info(f"分割轨迹: {track_id} -> {new_track.global_id}")
        
        return new_track.global_id
    
    def _find_split_index(self, history: List[FusedPosition], split_time: float) -> int:
        """找到分割索引"""
        for i, pos in enumerate(history):
            if pos.raw_observations:
                timestamp = min(obs.timestamp for obs in pos.raw_observations)
                if timestamp >= split_time:
                    return i
        return len(history) // 2  # 默认中间分割
    
    def find_nearby_tracks(self, position: np.ndarray, 
                          max_distance: float = 2.0) -> List[Tuple[int, float]]:
        """查找附近的轨迹"""
        nearby = []
        
        for global_id, track in self.active_tracks.items():
            if track.current_position is None:
                continue
                
            distance = np.linalg.norm(track.current_position - position)
            if distance <= max_distance:
                nearby.append((global_id, distance))
        
        # 按距离排序
        nearby.sort(key=lambda x: x[1])
        return nearby
    
    def get_track_by_id(self, global_id: int) -> Optional[GlobalTrack]:
        """根据ID获取轨迹"""
        return self.active_tracks.get(global_id)
    
    def get_active_track_ids(self) -> List[int]:
        """获取所有活跃轨迹ID"""
        return list(self.active_tracks.keys())
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            **self.stats,
            'active_tracks': len(self.active_tracks),
            'total_tracks': self.stats['created_tracks']
        }
    
    def reset_stats(self):
        """重置统计信息"""
        self.stats = {
            'created_tracks': 0,
            'deleted_tracks': 0,
            'merged_tracks': 0,
            'split_tracks': 0
        }


class TrajectoryAnalyzer:
    """轨迹分析器"""
    
    def __init__(self):
        self.logger = get_logger("trajectory_analyzer")
        
    def analyze_track_quality(self, track: GlobalTrack) -> Dict:
        """分析轨迹质量"""
        if not track.history:
            return {"quality": 0.0, "reason": "无历史数据"}
        
        # 1. 长度质量
        length_score = min(len(track.history) / 30.0, 1.0)  # 30个点为满分
        
        # 2. 平滑度
        smoothness_score = self._calculate_smoothness(track)
        
        # 3. 置信度
        confidence_scores = [pos.fusion_confidence for pos in track.history]
        avg_confidence = np.mean(confidence_scores) if confidence_scores else 0.0
        
        # 4. 观测一致性
        consistency_score = self._calculate_consistency(track)
        
        # 综合质量分数
        overall_quality = (
            length_score * 0.3 +
            smoothness_score * 0.3 +
            avg_confidence * 0.2 +
            consistency_score * 0.2
        )
        
        return {
            "quality": overall_quality,
            "length_score": length_score,
            "smoothness_score": smoothness_score,
            "confidence_score": avg_confidence,
            "consistency_score": consistency_score,
            "total_points": len(track.history)
        }
    
    def _calculate_smoothness(self, track: GlobalTrack) -> float:
        """计算轨迹平滑度"""
        if len(track.history) < 3:
            return 0.5
            
        positions = [pos.position for pos in track.history]
        
        # 计算方向变化
        direction_changes = []
        for i in range(2, len(positions)):
            v1 = positions[i-1] - positions[i-2]
            v2 = positions[i] - positions[i-1]
            
            if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
                cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                cos_angle = np.clip(cos_angle, -1, 1)
                angle_change = np.arccos(cos_angle)
                direction_changes.append(angle_change)
        
        if not direction_changes:
            return 1.0
            
        # 平滑度与方向变化成反比
        avg_change = np.mean(direction_changes)
        smoothness = np.exp(-avg_change / (np.pi / 4))  # 45度标准化
        
        return min(smoothness, 1.0)
    
    def _calculate_consistency(self, track: GlobalTrack) -> float:
        """计算观测一致性"""
        if not track.history:
            return 0.0
            
        # 计算多摄像头观测的一致性
        multi_camera_observations = 0
        total_observations = 0
        
        for pos in track.history:
            camera_count = len(set(obs.camera_id for obs in pos.raw_observations))
            if camera_count > 1:
                multi_camera_observations += 1
            total_observations += 1
        
        if total_observations == 0:
            return 0.0
            
        # 多摄像头观测比例越高，一致性越好
        consistency = multi_camera_observations / total_observations
        
        return consistency