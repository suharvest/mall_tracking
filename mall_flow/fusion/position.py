"""位置融合算法模块"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from filterpy.kalman import KalmanFilter
import time

from .types import CameraObservation, FusedPosition
from ..utils import get_logger


class PositionFuser:
    """多视角位置融合"""
    
    def __init__(self, camera_configs: Dict[str, Dict]):
        self.logger = get_logger("position_fuser")
        self.camera_configs = camera_configs
        self.kalman_filters: Dict[int, KalmanFilter] = {}
        
    def fuse_positions(self, observations: List[CameraObservation], 
                      global_id: int) -> FusedPosition:
        """融合多个摄像头的位置观测"""
        
        # 1. 获取或创建卡尔曼滤波器
        if global_id not in self.kalman_filters:
            self.kalman_filters[global_id] = self._create_kalman_filter()
        kf = self.kalman_filters[global_id]
        
        # 2. 加权最小二乘融合
        positions = []
        weights = []
        
        for obs in observations:
            pos = obs.world_position
            
            # 计算位置权重（基于多个因素）
            weight = self._compute_position_weight(obs)
            
            positions.append(pos)
            weights.append(weight)
            
        self.logger.debug(f"融合 {len(positions)} 个位置观测，权重: {weights}")
        
        # 3. 计算加权平均位置
        weights = np.array(weights)
        if weights.sum() > 0:
            weights = weights / weights.sum()
        else:
            weights = np.ones(len(weights)) / len(weights)
        
        weighted_position = np.zeros(2)
        for i, (pos, w) in enumerate(zip(positions, weights)):
            weighted_position += w * pos
            
        # 4. 计算位置协方差
        position_covariance = self._compute_position_covariance(
            positions, weights, weighted_position
        )
        
        # 5. 卡尔曼滤波更新
        try:
            kf.predict()
            kf.update(weighted_position, position_covariance)
            
            # 6. 获取滤波后的状态
            filtered_state = kf.x.flatten()
            filtered_position = filtered_state[:2]
            filtered_velocity = filtered_state[2:4] if len(filtered_state) >= 4 else np.zeros(2)
            filtered_covariance = kf.P[:2, :2]
            
        except Exception as e:
            self.logger.warning(f"卡尔曼滤波更新失败: {e}，使用原始融合结果")
            filtered_position = weighted_position
            filtered_velocity = np.zeros(2)
            filtered_covariance = position_covariance
        
        return FusedPosition(
            position=filtered_position,
            velocity=filtered_velocity,
            covariance=filtered_covariance,
            raw_observations=observations,
            fusion_confidence=self._compute_fusion_confidence(positions, weights)
        )
    
    def _compute_position_weight(self, observation: CameraObservation) -> float:
        """计算位置观测的权重"""
        weight = 1.0
        
        # 1. 检测置信度
        weight *= observation.confidence
        
        # 2. 投影精度（基于摄像头标定质量）
        calibration_quality = self._get_calibration_quality(observation.camera_id)
        weight *= calibration_quality
        
        # 3. 观测距离（越近越准确）
        camera_config = self.camera_configs.get(observation.camera_id, {})
        camera_position = np.array(camera_config.get('position', [0, 0, 0])[:2])
        distance = np.linalg.norm(camera_position - observation.world_position)
        distance_weight = np.exp(-distance / 10.0)  # 10米衰减
        weight *= distance_weight
        
        # 4. 视角因素（垂直俯视更准确）
        view_angle = self._compute_view_angle(observation)
        angle_weight = np.cos(view_angle) ** 2
        weight *= angle_weight
        
        # 5. 遮挡因素
        occlusion_weight = 1.0 - observation.occlusion_ratio
        weight *= occlusion_weight
        
        return max(weight, 0.01)  # 最小权重
    
    def _get_calibration_quality(self, camera_id: str) -> float:
        """获取摄像头标定质量"""
        camera_config = self.camera_configs.get(camera_id, {})
        return camera_config.get('calibration_quality', 0.9)
    
    def _compute_view_angle(self, observation: CameraObservation) -> float:
        """计算视角角度"""
        camera_config = self.camera_configs.get(observation.camera_id, {})
        camera_position = np.array(camera_config.get('position', [0, 0, 3])[:3])
        target_position = np.array([*observation.world_position, 0])
        
        # 计算视线向量
        view_vector = target_position - camera_position
        view_vector = view_vector / np.linalg.norm(view_vector)
        
        # 垂直向下的向量
        down_vector = np.array([0, 0, -1])
        
        # 计算夹角
        cos_angle = np.dot(view_vector, down_vector)
        angle = np.arccos(np.clip(cos_angle, -1, 1))
        
        return angle
    
    def _compute_position_covariance(self, positions: List[np.ndarray], 
                                   weights: np.ndarray, 
                                   weighted_position: np.ndarray) -> np.ndarray:
        """计算位置协方差矩阵"""
        if len(positions) < 2:
            # 单个观测，使用默认协方差
            return np.eye(2) * 0.25  # 0.5m标准差
            
        # 计算加权协方差
        n = len(positions)
        cov = np.zeros((2, 2))
        
        for i, (pos, w) in enumerate(zip(positions, weights)):
            diff = pos - weighted_position
            cov += w * np.outer(diff, diff)
            
        # 添加最小协方差避免奇异
        cov += np.eye(2) * 0.01  # 10cm最小不确定性
        
        return cov
    
    def _compute_fusion_confidence(self, positions: List[np.ndarray], 
                                 weights: np.ndarray) -> float:
        """计算融合置信度"""
        if len(positions) < 2:
            return weights[0] if len(weights) > 0 else 0.5
            
        # 基于位置一致性计算置信度
        center = np.mean(positions, axis=0)
        distances = [np.linalg.norm(pos - center) for pos in positions]
        avg_distance = np.mean(distances)
        
        # 距离越小，一致性越高
        consistency = np.exp(-avg_distance / 0.5)  # 0.5米衰减
        
        # 结合权重
        weighted_confidence = np.sum(weights)
        
        return min(consistency * weighted_confidence, 1.0)
    
    def _create_kalman_filter(self) -> KalmanFilter:
        """创建2D位置+速度的卡尔曼滤波器"""
        kf = KalmanFilter(dim_x=4, dim_z=2)
        
        # 状态转移矩阵 [x, y, vx, vy]
        dt = 0.1  # 100ms
        kf.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        # 观测矩阵（只观测位置）
        kf.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        
        # 过程噪声
        q = 0.1  # 位置噪声
        qv = 0.5  # 速度噪声
        kf.Q = np.diag([q, q, qv, qv])
        
        # 观测噪声（动态更新）
        kf.R = np.eye(2) * 0.5
        
        # 初始协方差
        kf.P = np.eye(4) * 10
        
        # 初始状态
        kf.x = np.zeros(4)
        
        return kf
    
    def cleanup_old_filters(self, active_global_ids: List[int]):
        """清理不活跃的卡尔曼滤波器"""
        current_ids = set(self.kalman_filters.keys())
        active_ids = set(active_global_ids)
        
        # 删除不活跃的滤波器
        for global_id in current_ids - active_ids:
            del self.kalman_filters[global_id]
            self.logger.debug(f"清理全局ID {global_id} 的卡尔曼滤波器")


class TrajectoryPredictor:
    """轨迹预测器"""
    
    def __init__(self):
        self.logger = get_logger("trajectory_predictor")
        
    def predict_position(self, fused_position: FusedPosition, 
                        predict_time: float = 1.0) -> Tuple[np.ndarray, float]:
        """预测未来位置"""
        current_pos = fused_position.position
        current_vel = fused_position.velocity
        
        # 简单的线性预测
        predicted_pos = current_pos + current_vel * predict_time
        
        # 预测置信度（基于速度一致性和协方差）
        vel_magnitude = np.linalg.norm(current_vel)
        if vel_magnitude < 0.1:  # 静止
            confidence = 0.3
        else:
            # 基于协方差计算不确定性
            position_uncertainty = np.trace(fused_position.covariance)
            confidence = np.exp(-position_uncertainty / 1.0)  # 1.0m²衰减
            
        return predicted_pos, min(confidence, 1.0)
    
    def smooth_trajectory(self, trajectory: List[FusedPosition], 
                         window_size: int = 5) -> List[FusedPosition]:
        """轨迹平滑"""
        if len(trajectory) < window_size:
            return trajectory
            
        smoothed = []
        half_window = window_size // 2
        
        for i in range(len(trajectory)):
            start_idx = max(0, i - half_window)
            end_idx = min(len(trajectory), i + half_window + 1)
            
            # 加权平均位置
            positions = []
            weights = []
            
            for j in range(start_idx, end_idx):
                # 时间权重（越近的权重越大）
                time_weight = np.exp(-abs(i - j) * 0.5)
                confidence_weight = trajectory[j].fusion_confidence
                
                positions.append(trajectory[j].position)
                weights.append(time_weight * confidence_weight)
                
            weights = np.array(weights)
            if weights.sum() > 0:
                weights = weights / weights.sum()
                smoothed_pos = np.sum([w * pos for w, pos in zip(weights, positions)], axis=0)
            else:
                smoothed_pos = trajectory[i].position
                
            # 创建平滑后的位置
            smoothed_fused = FusedPosition(
                position=smoothed_pos,
                velocity=trajectory[i].velocity,
                covariance=trajectory[i].covariance,
                raw_observations=trajectory[i].raw_observations,
                fusion_confidence=trajectory[i].fusion_confidence
            )
            smoothed.append(smoothed_fused)
            
        return smoothed