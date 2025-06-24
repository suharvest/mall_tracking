"""时空一致性约束验证模块"""

import numpy as np
import time
from typing import Dict, List, Optional

from .types import GlobalTrack, CameraObservation, ValidationResult
from ..utils import get_logger


class SpatioTemporalConstraints:
    """时空一致性约束验证"""
    
    def __init__(self):
        self.logger = get_logger("spatiotemporal_constraints")
        self.max_speed = 2.5  # 最大步行速度 m/s
        self.max_acceleration = 3.0  # 最大加速度 m/s²
        self.max_teleport_distance = 5.0  # 最大瞬移距离 m
        
        # 区域连接图（简化版本）
        self.zone_connections = self._build_zone_connections()
        
    def _build_zone_connections(self) -> Dict[str, List[str]]:
        """构建区域连接图"""
        # 基于CITIC楼层布局的区域连接
        connections = {
            'PF_corridor': ['PC_corridor', 'showroom'],
            'PC_corridor': ['PF_corridor', 'showroom', 'hall_connector', 'hall_segment'],
            'showroom': ['PF_corridor', 'PC_corridor'],
            'hall_main': ['hall_connector', 'escalator_area', 'outside'],
            'hall_segment': ['PC_corridor', 'hall_extension', 'hall_connector'],
            'hall_extension': ['hall_segment'],
            'hall_connector': ['PC_corridor', 'hall_segment', 'hall_main', 'escalator_area'],
            'escalator_area': ['hall_connector', 'hall_main', 'outside'],
            'outside': ['hall_main', 'escalator_area']
        }
        return connections
        
    def validate_association(self, track: GlobalTrack, 
                           new_observation: CameraObservation) -> ValidationResult:
        """验证关联的时空一致性"""
        
        # 如果是新轨迹，直接通过
        if track.last_position is None or track.last_timestamp == 0:
            return ValidationResult(
                valid=True,
                reason="新轨迹",
                confidence=1.0
            )
        
        dt = new_observation.timestamp - track.last_timestamp
        
        # 时间间隔检查
        if dt < 0:
            return ValidationResult(
                valid=False,
                reason="时间倒流",
                confidence=0.0
            )
        elif dt == 0:
            # 允许同时刻观测（如测试场景），但给予警告
            return ValidationResult(
                valid=True,
                reason="同时刻观测",
                confidence=0.5
            )
        
        if dt > 10.0:  # 超过10秒没有更新
            return ValidationResult(
                valid=False,
                reason="时间间隔过长",
                confidence=0.0
            )
        
        # 1. 距离约束
        distance = np.linalg.norm(new_observation.world_position - track.last_position)
        
        if distance > self.max_teleport_distance:
            self.logger.warning(
                f"轨迹 {track.global_id} (cam: {new_observation.camera_id}) 违反时空约束: "
                f"距离过大: {distance:.2f}m > {self.max_teleport_distance}m. "
                f"详情: TrackPos={np.array2string(track.last_position, precision=2)}, "
                f"ObsPos={np.array2string(new_observation.world_position, precision=2)}, "
                f"dt={dt:.2f}s"
            )
            return ValidationResult(
                valid=False,
                reason=f"距离过大: {distance:.2f}m",
                confidence=0.0
            )
        
        # 2. 速度约束
        required_speed = distance / dt
        if required_speed > self.max_speed:
            # 软约束，给一个低置信度
            confidence = np.exp(-(required_speed - self.max_speed) / self.max_speed)
            return ValidationResult(
                valid=True,
                reason=f"速度偏高: {required_speed:.2f}m/s",
                confidence=confidence
            )
        
        # 3. 加速度约束
        if track.velocity is not None:
            new_velocity = (new_observation.world_position - track.last_position) / dt
            acceleration = np.linalg.norm(new_velocity - track.velocity) / dt
            
            if acceleration > self.max_acceleration:
                confidence = np.exp(-(acceleration - self.max_acceleration) / self.max_acceleration)
                return ValidationResult(
                    valid=True,
                    reason=f"加速度偏大: {acceleration:.2f}m/s²",
                    confidence=confidence
                )
        
        # 4. 区域转换约束
        zone_validation = self._validate_zone_transition(track, new_observation, dt)
        if not zone_validation.valid:
            return zone_validation
        
        # 5. 摄像头可见性约束
        visibility_validation = self._validate_camera_visibility(new_observation)
        if not visibility_validation.valid:
            return visibility_validation
        
        return ValidationResult(
            valid=True,
            reason="通过所有约束",
            confidence=1.0
        )
    
    def _validate_zone_transition(self, track: GlobalTrack, 
                                 observation: CameraObservation, 
                                 dt: float) -> ValidationResult:
        """验证区域转换的可行性"""
        if track.last_zone is None or observation.zone is None:
            return ValidationResult(valid=True, reason="无区域信息", confidence=1.0)
        
        if track.last_zone == observation.zone:
            return ValidationResult(valid=True, reason="同区域", confidence=1.0)
        
        # 检查区域是否连通
        if not self._zones_connected(track.last_zone, observation.zone):
            return ValidationResult(
                valid=False,
                reason=f"区域不连通: {track.last_zone} -> {observation.zone}",
                confidence=0.0
            )
        
        # 检查转换时间是否合理
        min_travel_time = self._estimate_min_travel_time(track.last_zone, observation.zone)
        if dt < min_travel_time * 0.5:  # 留50%余量
            return ValidationResult(
                valid=False,
                reason=f"区域转换时间不足: {dt:.1f}s < {min_travel_time:.1f}s",
                confidence=0.0
            )
        
        return ValidationResult(valid=True, reason="区域转换合理", confidence=1.0)
    
    def _zones_connected(self, zone1: str, zone2: str) -> bool:
        """检查两个区域是否连通"""
        if zone1 == zone2:
            return True
            
        # 直接连接
        if zone2 in self.zone_connections.get(zone1, []):
            return True
            
        # 简单的二跳连接检查
        for intermediate in self.zone_connections.get(zone1, []):
            if zone2 in self.zone_connections.get(intermediate, []):
                return True
                
        return False
    
    def _estimate_min_travel_time(self, zone1: str, zone2: str) -> float:
        """估计区域间最小移动时间"""
        # 简化估计：假设相邻区域需要2秒，非相邻需要5秒
        if zone2 in self.zone_connections.get(zone1, []):
            return 2.0  # 相邻区域
        else:
            return 5.0  # 非相邻区域
    
    def _validate_camera_visibility(self, observation: CameraObservation) -> ValidationResult:
        """验证摄像头可见性约束"""
        # 检查位置是否在摄像头可见区域内
        # 这个功能需要摄像头配置中的visibility_polygon
        
        # 暂时简化：只检查置信度
        if observation.confidence < 0.1:
            return ValidationResult(
                valid=False,
                reason=f"检测置信度过低: {observation.confidence}",
                confidence=0.0
            )
        
        return ValidationResult(valid=True, reason="可见性检查通过", confidence=1.0)


class MotionModel:
    """运动模型"""
    
    def __init__(self):
        self.logger = get_logger("motion_model")
        
    def predict_next_position(self, track: GlobalTrack, dt: float) -> np.ndarray:
        """预测下一个位置"""
        if track.current_position is None:
            return np.zeros(2)
            
        if track.current_velocity is None:
            return track.current_position
            
        # 简单的匀速直线运动模型
        predicted_position = track.current_position + track.current_velocity * dt
        
        return predicted_position
    
    def estimate_velocity(self, prev_pos: np.ndarray, curr_pos: np.ndarray, dt: float) -> np.ndarray:
        """估计速度"""
        if dt <= 0:
            return np.zeros(2)
            
        velocity = (curr_pos - prev_pos) / dt
        
        # 限制最大速度
        speed = np.linalg.norm(velocity)
        if speed > 3.0:  # 最大3m/s
            velocity = velocity / speed * 3.0
            
        return velocity
    
    def smooth_velocity(self, prev_velocity: Optional[np.ndarray], 
                       new_velocity: np.ndarray, alpha: float = 0.7) -> np.ndarray:
        """平滑速度"""
        if prev_velocity is None:
            return new_velocity
            
        # 指数平滑
        smoothed = alpha * new_velocity + (1 - alpha) * prev_velocity
        
        return smoothed


class CollisionDetector:
    """碰撞检测器"""
    
    def __init__(self):
        self.logger = get_logger("collision_detector")
        self.min_distance = 0.3  # 最小距离 30cm
        
    def detect_collisions(self, tracks: List[GlobalTrack]) -> List[Dict]:
        """检测轨迹间的碰撞"""
        collisions = []
        
        for i, track1 in enumerate(tracks):
            for j, track2 in enumerate(tracks[i+1:], i+1):
                if self._are_colliding(track1, track2):
                    collision = {
                        'track1_id': track1.global_id,
                        'track2_id': track2.global_id,
                        'distance': np.linalg.norm(track1.current_position - track2.current_position),
                        'timestamp': time.time()
                    }
                    collisions.append(collision)
                    
        return collisions
    
    def _are_colliding(self, track1: GlobalTrack, track2: GlobalTrack) -> bool:
        """检查两个轨迹是否碰撞"""
        if track1.current_position is None or track2.current_position is None:
            return False
            
        distance = np.linalg.norm(track1.current_position - track2.current_position)
        return distance < self.min_distance