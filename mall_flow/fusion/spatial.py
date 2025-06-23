"""空间关联算法模块"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point, Polygon

from .types import CameraObservation, SpatialAssociation, OverlapRegion
from ..utils import get_logger


class SpatialAssociator:
    """基于空间位置的多摄像头关联"""
    
    def __init__(self, overlap_regions: Dict[str, Dict], camera_configs: Dict[str, Dict]):
        self.logger = get_logger("spatial_associator")
        self.overlap_regions = self._parse_overlap_regions(overlap_regions)
        self.camera_configs = camera_configs
        self.max_position_error = 1.0  # 最大位置误差（米）
        
    def _parse_overlap_regions(self, regions_config: Dict) -> List[OverlapRegion]:
        """解析重叠区域配置"""
        regions = []
        for name, config in regions_config.items():
            region = OverlapRegion(
                name=name,
                cameras=config['cameras'],
                area=config['area']
            )
            regions.append(region)
        return regions
        
    def associate(self, observations: Dict[str, List[CameraObservation]]) -> List[SpatialAssociation]:
        """空间关联算法"""
        associations = []
        
        # 1. 检查重叠区域中的观测
        for region in self.overlap_regions:
            # 获取在该重叠区域的所有观测
            observations_in_region = self._get_observations_in_region(
                observations, region
            )
            
            if len(observations_in_region) < 2:
                continue
                
            self.logger.debug(f"重叠区域 {region.name} 中发现 {len(observations_in_region)} 个观测")
            
            # 2. 计算观测之间的空间距离
            distance_matrix = self._compute_distance_matrix(observations_in_region)
            
            # 3. 使用匈牙利算法进行最优匹配
            matches = self._hungarian_matching(distance_matrix, self.max_position_error)
            
            # 4. 创建关联
            for match in matches:
                if len(match) >= 2:  # 至少两个观测才能关联
                    matched_obs = [observations_in_region[i] for i in match]
                    associations.append(SpatialAssociation(
                        observations=matched_obs,
                        confidence=self._compute_spatial_confidence(match, distance_matrix),
                        region=region.name,
                        distance_matrix=distance_matrix
                    ))
                    
        # 5. 处理非重叠区域的单独观测
        associations.extend(self._handle_non_overlap_observations(observations))
        
        return associations
    
    def _get_observations_in_region(self, observations: Dict[str, List[CameraObservation]], 
                                   region: OverlapRegion) -> List[CameraObservation]:
        """获取在指定重叠区域内的观测"""
        observations_in_region = []
        
        for camera_id in region.cameras:
            if camera_id not in observations:
                continue
                
            for obs in observations[camera_id]:
                if region.contains_point(obs.world_position):
                    observations_in_region.append(obs)
                    
        return observations_in_region
    
    def _compute_distance_matrix(self, observations: List[CameraObservation]) -> np.ndarray:
        """计算观测之间的欧氏距离矩阵"""
        n = len(observations)
        distances = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i+1, n):
                # 考虑观测的不确定性
                pos_i = observations[i].world_position
                pos_j = observations[j].world_position
                
                # 基础欧氏距离
                dist = np.linalg.norm(pos_i - pos_j)
                
                # 考虑投影误差（距离摄像头越远，误差越大）
                error_i = self._estimate_position_error(observations[i])
                error_j = self._estimate_position_error(observations[j])
                
                # 马氏距离（考虑误差协方差）
                combined_error = np.sqrt(error_i**2 + error_j**2)
                if combined_error > 0:
                    distances[i, j] = dist / combined_error
                else:
                    distances[i, j] = dist
                    
                distances[j, i] = distances[i, j]
                
        return distances
    
    def _estimate_position_error(self, observation: CameraObservation) -> float:
        """估计位置误差（基于距离和角度）"""
        camera_config = self.camera_configs.get(observation.camera_id, {})
        camera_pos = np.array(camera_config.get('position', [0, 0, 0])[:2])
        target_pos = observation.world_position
        
        # 距离因素
        distance = np.linalg.norm(camera_pos - target_pos)
        distance_error = 0.01 * distance  # 每米1cm误差
        
        # 角度因素（偏离中心越远误差越大）
        angle_error = self._compute_angle_error(observation)
        
        # 检测置信度因素
        confidence_factor = 2.0 - observation.confidence
        
        # 标定质量因素
        calibration_quality = camera_config.get('calibration_quality', 0.9)
        quality_factor = 2.0 - calibration_quality
        
        return (distance_error + angle_error) * confidence_factor * quality_factor
    
    def _compute_angle_error(self, observation: CameraObservation) -> float:
        """计算角度误差"""
        # 简化计算：基于像素位置偏离中心的程度
        camera_config = self.camera_configs.get(observation.camera_id, {})
        image_width = camera_config.get('image', {}).get('width', 1920)
        image_height = camera_config.get('image', {}).get('height', 1080)
        
        # 图像中心
        center_x = image_width / 2
        center_y = image_height / 2
        
        # 检测框中心
        bbox = observation.bbox
        det_center_x = (bbox[0] + bbox[2]) / 2
        det_center_y = (bbox[1] + bbox[3]) / 2
        
        # 偏离度（归一化）
        offset_x = abs(det_center_x - center_x) / center_x
        offset_y = abs(det_center_y - center_y) / center_y
        
        # 角度误差与偏离度成正比
        return 0.1 * (offset_x + offset_y)  # 最大10cm误差
    
    def _hungarian_matching(self, distance_matrix: np.ndarray, 
                           max_distance: float) -> List[List[int]]:
        """使用匈牙利算法进行最优匹配"""
        if distance_matrix.shape[0] < 2:
            return []
            
        # 将距离过大的设为无穷大，并禁止自匹配
        cost_matrix = distance_matrix.copy()
        cost_matrix[cost_matrix > max_distance] = 1e6
        
        # 禁止自匹配
        np.fill_diagonal(cost_matrix, 1e6)
        
        # 匈牙利算法
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # 过滤掉距离过大的匹配和自匹配
        valid_matches = []
        for i, j in zip(row_ind, col_ind):
            if i != j and distance_matrix[i, j] <= max_distance:
                valid_matches.append([i, j])
                
        # 处理多对多匹配（简化版本，只处理两两匹配）
        matches = []
        used_indices = set()
        
        for match in valid_matches:
            if not any(idx in used_indices for idx in match):
                matches.append(match)
                used_indices.update(match)
                
        return matches
    
    def _compute_spatial_confidence(self, match: List[int], 
                                   distance_matrix: np.ndarray) -> float:
        """计算空间关联的置信度"""
        if len(match) < 2:
            return 0.0
            
        # 基于距离计算置信度
        distances = []
        for i in range(len(match)):
            for j in range(i+1, len(match)):
                distances.append(distance_matrix[match[i], match[j]])
                
        avg_distance = np.mean(distances)
        
        # 距离越小，置信度越高
        confidence = np.exp(-avg_distance / 0.5)  # 0.5米的衰减常数
        
        return min(confidence, 1.0)
    
    def _handle_non_overlap_observations(self, observations: Dict[str, List[CameraObservation]]) -> List[SpatialAssociation]:
        """处理非重叠区域的单独观测"""
        single_associations = []
        
        for camera_id, obs_list in observations.items():
            for obs in obs_list:
                # 检查是否在任何重叠区域内
                in_overlap = False
                for region in self.overlap_regions:
                    if camera_id in region.cameras and region.contains_point(obs.world_position):
                        in_overlap = True
                        break
                        
                if not in_overlap:
                    # 创建单独的关联
                    single_associations.append(SpatialAssociation(
                        observations=[obs],
                        confidence=obs.confidence,
                        region="none",
                        distance_matrix=np.array([[0.0]])
                    ))
                    
        return single_associations