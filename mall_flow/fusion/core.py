"""多摄像头数据融合核心模块"""

import asyncio
import time
import threading
from typing import List, Dict, Optional, Any, Tuple
import numpy as np
import yaml

from .types import (
    CameraObservation, FusedPosition, FusedTrack, Association,
    GlobalTrack, ObservationBuffer, OverlapRegion
)
from .spatial import SpatialAssociator
from .position import PositionFuser, TrajectoryPredictor
from .constraints import SpatioTemporalConstraints
from .tracks import GlobalTrackManager
from ..utils import get_logger, config_manager


class MultiCameraFusion:
    """多摄像头数据融合核心"""
    
    def __init__(self, config_path: str = None):
        self.logger = get_logger("fusion_core")
        
        # 加载配置
        self._load_configs(config_path)
        
        # 融合组件
        self.spatial_associator = SpatialAssociator(
            self.floor_config.get('overlap_regions', {}),
            self.camera_configs
        )
        self.position_fuser = PositionFuser(self.camera_configs)
        self.trajectory_predictor = TrajectoryPredictor()
        self.constraints_validator = SpatioTemporalConstraints()
        self.track_manager = GlobalTrackManager()
        
        # 观测缓冲
        observation_buffer_size = self.fusion_config.get('observation_buffer_size', 2.0)
        self.observation_buffer = ObservationBuffer(window_size=observation_buffer_size)
        
        # 融合参数
        self.time_alignment_tolerance = self.fusion_config.get('time_alignment_tolerance', 0.1)
        self.spatial_weight = self.fusion_config.get('spatial_weight', 0.6)
        self.appearance_weight = self.fusion_config.get('appearance_weight', 0.4)
        
        # 统计信息
        self.fusion_stats = {
            'total_observations': 0,
            'fused_tracks': 0,
            'merge_events': 0,
            'split_events': 0,
            'conflicts': []
        }
        
        self.logger.info("多摄像头融合系统已初始化")
        
    def _load_configs(self, config_path: str = None):
        """加载配置文件"""
        try:
            # 加载楼层布局配置
            with open('configs/floor_layout.yaml', 'r', encoding='utf-8') as f:
                self.floor_config = yaml.safe_load(f).get('floor', {})
                
            # 加载摄像头配置
            with open('configs/cameras_enhanced.yaml', 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f)
                self.camera_configs = config_data.get('cameras', {})
                self.fusion_config = config_data.get('fusion', {})
                
            self.logger.info(f"加载了 {len(self.camera_configs)} 个摄像头配置")
            self.logger.info(f"加载了 {len(self.floor_config.get('overlap_regions', {}))} 个重叠区域")
            
        except Exception as e:
            self.logger.error(f"配置加载失败: {e}")
            # 使用默认配置
            self.floor_config = {}
            self.camera_configs = {}
            self.fusion_config = {}
    
    async def process_observations(self, observations: List[CameraObservation]) -> List[FusedTrack]:
        """处理多摄像头观测并融合"""
        self.logger.info(f"FusionCore received {len(observations)} observations.")
        
        start_time = time.time()
        
        # 更新统计
        self.fusion_stats['total_observations'] += len(observations)
        
        # 1. 缓冲观测数据（处理时间不同步）
        self.observation_buffer.add_observations(observations)
        
        # 2. 时间对齐
        aligned_observation_groups = self.observation_buffer.get_aligned_observations(
            tolerance=self.time_alignment_tolerance
        )
        
        if not aligned_observation_groups:
            return []
            
        # 3. 处理每个时间对齐的观测组
        all_fused_tracks = []
        
        for obs_group in aligned_observation_groups:
            # 按摄像头分组
            obs_by_camera = self._group_observations_by_camera(obs_group)
            
            # 空间关联
            spatial_associations = self.spatial_associator.associate(obs_by_camera)
            
            # 如果有Re-ID模块，这里会添加外观关联
            # appearance_associations = self.appearance_fuser.associate(obs_by_camera)
            # 目前先使用空间关联
            
            # 联合关联（融合空间和外观信息）
            final_associations = self._joint_association(spatial_associations)
            
            # 更新全局轨迹
            fused_tracks = await self._update_global_tracks(final_associations)
            
            all_fused_tracks.extend(fused_tracks)
        
        # 4. 轨迹后处理
        processed_tracks = self._post_process_tracks(all_fused_tracks)
        
        # 5. 清理过期滤波器
        active_ids = [track.global_id for track in processed_tracks]
        self.position_fuser.cleanup_old_filters(active_ids)
        
        processing_time = time.time() - start_time
        self.logger.debug(f"融合处理耗时: {processing_time*1000:.1f}ms，输出轨迹: {len(processed_tracks)}")
        
        return processed_tracks
    
    def _group_observations_by_camera(self, observations: List[CameraObservation]) -> Dict[str, List[CameraObservation]]:
        """按摄像头分组观测"""
        grouped = {}
        for obs in observations:
            if obs.camera_id not in grouped:
                grouped[obs.camera_id] = []
            grouped[obs.camera_id].append(obs)
        return grouped
    
    def _joint_association(self, spatial_associations: List) -> List[Association]:
        """联合关联（当前只使用空间关联）"""
        associations = []
        
        for spatial_assoc in spatial_associations:
            # 创建关联结果
            association = Association(
                observations=spatial_assoc.observations,
                global_id=None,  # 稍后分配
                spatial_score=spatial_assoc.confidence,
                appearance_score=0.0,  # 暂无外观关联
                combined_score=spatial_assoc.confidence,
                confidence=spatial_assoc.confidence
            )
            associations.append(association)
            
        return associations
    
    async def _update_global_tracks(self, associations: List[Association]) -> List[FusedTrack]:
        """更新全局轨迹"""
        fused_tracks = []
        
        for assoc in associations:
            try:
                # 1. 位置融合
                fused_position = self.position_fuser.fuse_positions(
                    assoc.observations, 
                    assoc.global_id or 0  # 临时ID
                )
                
                # 2. 寻找匹配的全局轨迹或创建新轨迹
                global_track = await self._find_or_create_track(assoc.observations[0])
                
                # 3. 时空约束验证
                validation_result = self.constraints_validator.validate_association(
                    global_track, assoc.observations[0]  # 使用第一个观测作为代表
                )
                
                if not validation_result.valid:
                    self.logger.warning(f"轨迹 {global_track.global_id} 违反时空约束: {validation_result.reason}")
                    continue
                
                # 4. 更新轨迹
                global_track.update(fused_position)
                
                # 5. 创建融合轨迹输出
                fused_track = self._create_fused_track(global_track, assoc, fused_position)
                fused_tracks.append(fused_track)
                
            except Exception as e:
                self.logger.error(f"更新全局轨迹失败: {e}", exc_info=True)
                continue
        
        self.fusion_stats['fused_tracks'] = len(fused_tracks)
        return fused_tracks
    
    async def _find_or_create_track(self, observation: CameraObservation) -> GlobalTrack:
        """为新的观测数据寻找最佳匹配的现有轨迹，或者创建一个新轨迹"""
        
        # 步骤1: 检查是否为同一来源的直接更新
        for track in self.track_manager.active_tracks.values():
            if observation.camera_id in track.active_cameras and \
               track.active_cameras[observation.camera_id].local_track_id == observation.local_track_id:
                self.logger.info(f"DIRECT_MATCH: Obs(cam={observation.camera_id}, id={observation.local_track_id}) -> Global(id={track.global_id})")
                track.add_observation(observation) # 假设 add_observation 会更新轨迹状态
                return track

        # 步骤2: 如果不是直接更新，则寻找空间上最近的最佳匹配
        best_match = None
        min_dist = float('inf')

        for track in self.track_manager.active_tracks.values():
            if track.current_position is None:
                continue
                
            dist = np.linalg.norm(track.current_position - observation.world_position)
            if dist < min_dist:
                min_dist = dist
                best_match = track
        
        if best_match:
            self.logger.info(f"SPATIAL_MATCH: Obs(cam={observation.camera_id}, id={observation.track_id}) -> Global(id={best_match.global_id}) with dist={min_dist:.2f}")
            best_match.add_observation(observation)
            return best_match
        else:
            new_track = self.track_manager.create_new_track()
            new_track.add_observation(observation)
            self.logger.info(f"NEW_TRACK: Created Global(id={new_track.global_id}) from Obs(cam={observation.camera_id}, id={observation.local_track_id})")
            return new_track
    
    def _create_fused_track(self, global_track: GlobalTrack, 
                           association: Association, 
                           fused_position: FusedPosition) -> FusedTrack:
        """创建融合轨迹输出"""
        
        # 状态信息
        state = {
            "position": fused_position.position.tolist(),
            "velocity": fused_position.velocity.tolist(),
            "acceleration": [0.0, 0.0],  # 暂未计算
            "heading": 0.0,  # 暂未计算
            "confidence": fused_position.fusion_confidence
        }
        
        # 各摄像头观测
        observations_dict = {}
        for obs in association.observations:
            observations_dict[obs.camera_id] = {
                "local_track_id": obs.local_track_id,
                "bbox": list(obs.bbox),
                "world_position": obs.world_position.tolist(),
                "confidence": obs.confidence,
                "timestamp": obs.timestamp
            }
        
        # 融合信息
        fusion_info = {
            "method": "kalman_weighted",
            "position_variance": np.diag(fused_position.covariance).tolist(),
            "observation_count": len(association.observations),
            "spatial_consistency": association.spatial_score,
            "appearance_consistency": association.appearance_score
        }
        
        # 轨迹历史（最近10个点）
        trajectory_points = []
        for hist in global_track.history[-10:]:
            # 获取时间戳
            if hist.raw_observations:
                timestamp = min(obs.timestamp for obs in hist.raw_observations)
            else:
                timestamp = time.time()
                
            trajectory_points.append({
                "t": timestamp,
                "pos": hist.position.tolist(),
                "v": hist.velocity.tolist()
            })
        
        # 轨迹预测
        prediction_pos, prediction_conf = self.trajectory_predictor.predict_position(
            fused_position, predict_time=1.0
        )
        
        trajectory = {
            "points": trajectory_points,
            "smoothed": True,
            "prediction": {
                "next_position": prediction_pos.tolist(),
                "confidence": prediction_conf
            }
        }
        
        # 属性信息
        attributes = {
            "zone": self._determine_zone(fused_position.position),
            "activity": "walking",  # 暂时固定
            "group_id": None,
            "dwell_time": 0.0
        }
        
        return FusedTrack(
            global_id=global_track.global_id,
            state=state,
            observations=observations_dict,
            fusion_info=fusion_info,
            trajectory=trajectory,
            attributes=attributes,
            timestamp=time.time()
        )
    
    def _determine_zone(self, position: np.ndarray) -> Optional[str]:
        """确定位置所在的区域"""
        zones = self.floor_config.get('zones', {})
        
        for zone_name, zone_info in zones.items():
            rect = zone_info.get('rect', [])
            if len(rect) >= 2:
                x1, y1 = rect[0]
                x2, y2 = rect[1]
                
                if x1 <= position[0] <= x2 and y1 <= position[1] <= y2:
                    return zone_name
                    
        return None
    
    def _post_process_tracks(self, tracks: List[FusedTrack]) -> List[FusedTrack]:
        """轨迹后处理"""
        # 暂时直接返回，后续可以添加轨迹平滑、异常检测等
        return tracks
    
    def get_fusion_stats(self) -> Dict[str, Any]:
        """获取融合统计信息"""
        active_tracks = len(self.track_manager.active_tracks)
        
        stats = {
            **self.fusion_stats,
            "active_tracks": active_tracks,
            "avg_cameras_per_track": 0.0
        }
        
        # 计算平均每轨迹的摄像头数
        if active_tracks > 0:
            total_cameras = sum(
                len(track.active_cameras) 
                for track in self.track_manager.active_tracks.values()
            )
            stats["avg_cameras_per_track"] = total_cameras / active_tracks
            
        return stats
    
    def reset_stats(self):
        """重置统计信息"""
        self.fusion_stats = {
            'total_observations': 0,
            'fused_tracks': 0,
            'merge_events': 0,
            'split_events': 0,
            'conflicts': []
        }