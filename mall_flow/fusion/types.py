"""融合模块的数据类型定义"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import time


@dataclass
class CameraObservation:
    """单摄像头观测数据"""
    camera_id: str
    local_track_id: int
    global_id: int # From ReID Service
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    image_point: Tuple[float, float]  # 接地点像素坐标
    world_position: np.ndarray  # 世界坐标 [x, y]
    confidence: float
    timestamp: float
    reid_feature: Optional[np.ndarray] = None  # Re-ID特征向量
    crop: Optional[np.ndarray] = None  # 人员裁剪图像
    velocity: Optional[np.ndarray] = None  # 速度估计
    occlusion_ratio: float = 0.0  # 遮挡比例
    zone: Optional[str] = None  # 所在区域


@dataclass 
class FusedPosition:
    """融合后的位置数据"""
    position: np.ndarray  # 融合位置 [x, y]
    velocity: np.ndarray  # 速度估计 [vx, vy]
    covariance: np.ndarray  # 位置协方差矩阵 2x2
    raw_observations: List[CameraObservation]
    fusion_confidence: float


@dataclass
class FusedAppearance:
    """融合后的外观数据"""
    feature: np.ndarray  # 融合特征向量
    best_crop: np.ndarray  # 最佳裁剪图像
    consistency: float  # 外观一致性得分 0-1
    source_cameras: List[str]  # 来源摄像头


@dataclass
class Association:
    """观测关联结果"""
    observations: List[CameraObservation]
    global_id: Optional[int]  # 全局ID，None表示新轨迹
    spatial_score: float  # 空间关联得分
    appearance_score: float  # 外观关联得分
    combined_score: float  # 综合得分
    confidence: float


@dataclass
class SpatialAssociation:
    """空间关联结果"""
    observations: List[CameraObservation]
    confidence: float
    region: str  # 重叠区域名称
    distance_matrix: np.ndarray


@dataclass
class ValidationResult:
    """时空约束验证结果"""
    valid: bool
    reason: str
    confidence: float


@dataclass
class GlobalTrack:
    """全局轨迹"""
    global_id: int
    current_position: Optional[np.ndarray] = None
    current_velocity: Optional[np.ndarray] = None
    last_timestamp: float = 0.0
    last_zone: Optional[str] = None
    confidence: float = 0.0
    
    # 历史记录
    history: List[FusedPosition] = None
    appearance_history: List[FusedAppearance] = None
    
    # 多摄像头观测
    active_cameras: Dict[str, CameraObservation] = None
    
    # 状态管理
    creation_time: float = 0.0
    last_update_time: float = 0.0
    missed_updates: int = 0
    
    def __post_init__(self):
        if self.history is None:
            self.history = []
        if self.appearance_history is None:
            self.appearance_history = []
        if self.active_cameras is None:
            self.active_cameras = {}
        if self.creation_time == 0.0:
            self.creation_time = time.time()
    
    @property
    def last_position(self) -> Optional[np.ndarray]:
        """获取最后位置"""
        return self.current_position
    
    @property
    def velocity(self) -> Optional[np.ndarray]:
        """获取当前速度"""
        return self.current_velocity
    
    def update(self, fused_position: FusedPosition):
        """更新轨迹状态"""
        self.current_position = fused_position.position
        self.current_velocity = fused_position.velocity
        self.last_timestamp = max(obs.timestamp for obs in fused_position.raw_observations)
        self.last_update_time = time.time()
        self.confidence = fused_position.fusion_confidence
        
        # 更新历史
        self.history.append(fused_position)
        
        # 限制历史长度
        max_history = 300  # 10秒@30fps
        if len(self.history) > max_history:
            self.history = self.history[-max_history:]
            
        # 更新活跃摄像头
        self.active_cameras.clear()
        for obs in fused_position.raw_observations:
            self.active_cameras[obs.camera_id] = obs
            
        # 重置丢失计数
        self.missed_updates = 0
    
    def merge_history(self, other_history: List[FusedPosition]):
        """合并其他轨迹的历史"""
        # 按时间戳排序合并
        all_history = self.history + other_history
        all_history.sort(key=lambda x: min(obs.timestamp for obs in x.raw_observations))
        
        # 去重（时间戳相近的只保留一个）
        merged = []
        for h in all_history:
            if not merged or abs(min(obs.timestamp for obs in h.raw_observations) - 
                                min(obs.timestamp for obs in merged[-1].raw_observations)) > 0.1:
                merged.append(h)
                
        self.history = merged[-300:]  # 保留最近300个


@dataclass
class FusedTrack:
    """最终融合的轨迹输出"""
    global_id: int
    state: Dict[str, Any]  # 位置、速度、加速度、朝向等
    observations: Dict[str, CameraObservation]  # 各摄像头观测
    fusion_info: Dict[str, Any]  # 融合信息
    trajectory: Dict[str, Any]  # 轨迹历史和预测
    attributes: Dict[str, Any]  # 区域、活动状态等
    timestamp: float


@dataclass
class OverlapRegion:
    """重叠区域定义"""
    name: str
    cameras: List[str]
    area: List[List[float]]  # 矩形区域 [[x1, y1], [x2, y2]]
    
    def contains_point(self, point: np.ndarray) -> bool:
        """检查点是否在区域内"""
        x, y = point
        x1, y1 = self.area[0]
        x2, y2 = self.area[1]
        return x1 <= x <= x2 and y1 <= y <= y2


class ObservationBuffer:
    """观测数据缓冲区，用于时间对齐"""
    
    def __init__(self, window_size: float = 2.0):
        self.window_size = window_size
        self.observations: List[CameraObservation] = []
        
    def add_observations(self, observations: List[CameraObservation]):
        """添加观测数据"""
        self.observations.extend(observations)
        
        # 清理过期数据
        current_time = time.time()
        self.observations = [
            obs for obs in self.observations
            if current_time - obs.timestamp <= self.window_size
        ]
        
    def get_aligned_observations(self, tolerance: float = 0.1) -> List[List[CameraObservation]]:
        """获取时间对齐的观测组"""
        if not self.observations:
            return []
            
        # 按时间戳排序
        sorted_obs = sorted(self.observations, key=lambda x: x.timestamp)
        
        # 分组对齐
        groups = []
        current_group = [sorted_obs[0]]
        
        for obs in sorted_obs[1:]:
            if obs.timestamp - current_group[0].timestamp <= tolerance:
                current_group.append(obs)
            else:
                groups.append(current_group)
                current_group = [obs]
                
        if current_group:
            groups.append(current_group)
            
        return groups