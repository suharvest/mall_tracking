"""外观融合算法模块（简化版本）"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

from .types import CameraObservation, FusedAppearance
from ..utils import get_logger


class AppearanceFuser:
    """基于外观特征的多视角融合"""
    
    def __init__(self, reid_threshold: float = 0.7):
        self.logger = get_logger("appearance_fuser")
        self.reid_threshold = reid_threshold
        self.feature_aggregator = FeatureAggregator()
        
    def fuse_appearances(self, observations: List[CameraObservation]) -> FusedAppearance:
        """融合多个视角的外观特征"""
        
        # 过滤有效的特征
        valid_observations = [obs for obs in observations if obs.reid_feature is not None]
        
        if not valid_observations:
            # 没有Re-ID特征，返回默认融合结果
            return self._create_default_appearance(observations)
        
        # 1. 提取每个观测的Re-ID特征
        features = []
        weights = []
        
        for obs in valid_observations:
            feature = obs.reid_feature
            
            # 计算特征权重（基于多个因素）
            weight = self._compute_feature_weight(obs)
            
            features.append(feature)
            weights.append(weight)
            
        # 2. 加权聚合特征
        fused_feature = self.feature_aggregator.aggregate(features, weights)
        
        # 3. 选择最佳外观图像（用于显示）
        best_crop = self._select_best_crop(valid_observations)
        
        # 4. 计算外观一致性得分
        consistency_score = self._compute_consistency_score(features)
        
        return FusedAppearance(
            feature=fused_feature,
            best_crop=best_crop,
            consistency=consistency_score,
            source_cameras=[obs.camera_id for obs in valid_observations]
        )
    
    def _create_default_appearance(self, observations: List[CameraObservation]) -> FusedAppearance:
        """创建默认外观融合结果（无Re-ID特征时）"""
        # 选择置信度最高的观测作为最佳
        best_obs = max(observations, key=lambda x: x.confidence)
        
        return FusedAppearance(
            feature=np.zeros(512),  # 默认特征向量
            best_crop=best_obs.crop if best_obs.crop is not None else np.zeros((64, 32, 3)),
            consistency=0.5,  # 默认一致性
            source_cameras=[obs.camera_id for obs in observations]
        )
    
    def _compute_feature_weight(self, observation: CameraObservation) -> float:
        """计算特征权重"""
        weight = 1.0
        
        # 1. 检测置信度
        weight *= observation.confidence
        
        # 2. 图像质量（分辨率、模糊度等）
        if observation.crop is not None:
            quality_score = self._assess_image_quality(observation.crop)
            weight *= quality_score
        
        # 3. 遮挡程度
        occlusion_score = 1.0 - observation.occlusion_ratio
        weight *= occlusion_score
        
        # 4. 视角质量（正面 > 侧面 > 背面）
        view_score = self._assess_view_angle(observation)
        weight *= view_score
        
        return max(weight, 0.01)  # 最小权重
    
    def _assess_image_quality(self, crop: np.ndarray) -> float:
        """评估图像质量"""
        if crop is None or crop.size == 0:
            return 0.1
            
        # 简化的图像质量评估
        try:
            # 1. 分辨率得分
            height, width = crop.shape[:2]
            resolution_score = min((height * width) / (128 * 64), 1.0)  # 128x64为标准
            
            # 2. 对比度得分（简化）
            if len(crop.shape) == 3:
                gray = np.mean(crop, axis=2)
            else:
                gray = crop
                
            contrast_score = np.std(gray) / 128.0  # 归一化到0-1
            contrast_score = min(contrast_score, 1.0)
            
            # 3. 亮度得分
            brightness = np.mean(gray)
            brightness_score = 1.0 - abs(brightness - 128) / 128.0  # 128为理想亮度
            
            # 综合得分
            quality = (resolution_score * 0.4 + contrast_score * 0.3 + brightness_score * 0.3)
            return max(quality, 0.1)
            
        except Exception as e:
            self.logger.warning(f"图像质量评估失败: {e}")
            return 0.5
    
    def _assess_view_angle(self, observation: CameraObservation) -> float:
        """评估视角质量"""
        # 简化的视角评估
        # 基于检测框的宽高比和位置
        
        bbox = observation.bbox
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        
        if height <= 0:
            return 0.5
            
        aspect_ratio = width / height
        
        # 理想的人体宽高比约为0.4
        ideal_ratio = 0.4
        ratio_score = 1.0 - abs(aspect_ratio - ideal_ratio) / ideal_ratio
        ratio_score = max(ratio_score, 0.1)
        
        # 简化：假设检测框越高，视角越好（更完整的人体）
        height_score = min(height / 200.0, 1.0)  # 200像素为理想高度
        
        return (ratio_score * 0.6 + height_score * 0.4)
    
    def _select_best_crop(self, observations: List[CameraObservation]) -> np.ndarray:
        """选择最佳裁剪图像"""
        if not observations:
            return np.zeros((64, 32, 3))
            
        # 基于多个因素选择最佳图像
        best_obs = None
        best_score = -1
        
        for obs in observations:
            if obs.crop is None:
                continue
                
            # 综合评分
            score = (
                obs.confidence * 0.4 +
                self._assess_image_quality(obs.crop) * 0.3 +
                self._assess_view_angle(obs) * 0.3
            )
            
            if score > best_score:
                best_score = score
                best_obs = obs
        
        if best_obs is not None and best_obs.crop is not None:
            return best_obs.crop
        else:
            return np.zeros((64, 32, 3))
    
    def _compute_consistency_score(self, features: List[np.ndarray]) -> float:
        """计算外观一致性得分"""
        if len(features) < 2:
            return 1.0
            
        # 计算特征间的相似度
        similarities = []
        
        for i in range(len(features)):
            for j in range(i + 1, len(features)):
                # 余弦相似度
                feat1 = features[i]
                feat2 = features[j]
                
                norm1 = np.linalg.norm(feat1)
                norm2 = np.linalg.norm(feat2)
                
                if norm1 > 0 and norm2 > 0:
                    similarity = np.dot(feat1, feat2) / (norm1 * norm2)
                    similarities.append(similarity)
        
        if not similarities:
            return 0.5
            
        # 平均相似度作为一致性得分
        consistency = np.mean(similarities)
        
        # 转换到0-1范围
        consistency = (consistency + 1) / 2  # 从[-1,1]转换到[0,1]
        
        return max(consistency, 0.0)
    
    def associate_by_appearance(self, observations_dict: Dict[str, List[CameraObservation]], 
                               reid_threshold: float = None) -> List[List[CameraObservation]]:
        """基于外观特征进行关联"""
        if reid_threshold is None:
            reid_threshold = self.reid_threshold
            
        # 收集所有有效观测
        all_observations = []
        for obs_list in observations_dict.values():
            for obs in obs_list:
                if obs.reid_feature is not None:
                    all_observations.append(obs)
        
        if len(all_observations) < 2:
            return [[obs] for obs in all_observations]
        
        # 计算相似度矩阵
        similarity_matrix = self._compute_similarity_matrix(all_observations)
        
        # 基于相似度进行聚类
        associations = self._cluster_by_similarity(all_observations, similarity_matrix, reid_threshold)
        
        return associations
    
    def _compute_similarity_matrix(self, observations: List[CameraObservation]) -> np.ndarray:
        """计算观测间的相似度矩阵"""
        n = len(observations)
        similarity_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i, n):
                if i == j:
                    similarity_matrix[i, j] = 1.0
                else:
                    sim = self._compute_feature_similarity(
                        observations[i].reid_feature,
                        observations[j].reid_feature
                    )
                    similarity_matrix[i, j] = sim
                    similarity_matrix[j, i] = sim
        
        return similarity_matrix
    
    def _compute_feature_similarity(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        """计算两个特征向量的相似度"""
        if feat1 is None or feat2 is None:
            return 0.0
            
        # 余弦相似度
        norm1 = np.linalg.norm(feat1)
        norm2 = np.linalg.norm(feat2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
            
        similarity = np.dot(feat1, feat2) / (norm1 * norm2)
        
        # 转换到0-1范围
        return (similarity + 1) / 2
    
    def _cluster_by_similarity(self, observations: List[CameraObservation], 
                              similarity_matrix: np.ndarray, 
                              threshold: float) -> List[List[CameraObservation]]:
        """基于相似度进行聚类"""
        n = len(observations)
        visited = [False] * n
        clusters = []
        
        for i in range(n):
            if visited[i]:
                continue
                
            # 开始新聚类
            cluster = [observations[i]]
            visited[i] = True
            queue = [i]
            
            while queue:
                current = queue.pop(0)
                
                # 查找相似的观测
                for j in range(n):
                    if not visited[j] and similarity_matrix[current, j] >= threshold:
                        cluster.append(observations[j])
                        visited[j] = True
                        queue.append(j)
            
            clusters.append(cluster)
        
        return clusters


class FeatureAggregator:
    """特征聚合器"""
    
    def __init__(self):
        self.logger = get_logger("feature_aggregator")
        
    def aggregate(self, features: List[np.ndarray], weights: List[float]) -> np.ndarray:
        """加权聚合特征"""
        if not features:
            return np.zeros(512)  # 默认特征维度
            
        features = np.array(features)
        weights = np.array(weights)
        
        # 归一化权重
        if weights.sum() > 0:
            weights = weights / weights.sum()
        else:
            weights = np.ones(len(weights)) / len(weights)
        
        # 加权平均
        aggregated = np.average(features, axis=0, weights=weights)
        
        # L2归一化
        norm = np.linalg.norm(aggregated)
        if norm > 0:
            aggregated = aggregated / norm
            
        return aggregated
    
    def temporal_aggregate(self, feature_history: List[Tuple[np.ndarray, float]], 
                          decay_factor: float = 0.95) -> np.ndarray:
        """时间加权聚合（越新的特征权重越大）"""
        if not feature_history:
            return np.zeros(512)
            
        # 按时间戳排序（最新的在最后）
        sorted_history = sorted(feature_history, key=lambda x: x[1])
        
        features = []
        weights = []
        
        for i, (feature, timestamp) in enumerate(sorted_history):
            # 时间权重（越新权重越大）
            time_weight = decay_factor ** (len(sorted_history) - 1 - i)
            features.append(feature)
            weights.append(time_weight)
        
        return self.aggregate(features, weights)