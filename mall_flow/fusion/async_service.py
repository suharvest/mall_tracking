"""异步多摄像头融合服务"""

import asyncio
import time
from typing import List, Dict, Optional, Any, AsyncGenerator, Tuple
import numpy as np
from dataclasses import dataclass

from .simple_fusion import SimpleFusion
from ..utils import get_logger, config_manager
from .kalman_filter import KalmanFilter


@dataclass
class AsyncCameraObservation:
    """异步摄像头观测数据"""
    camera_id: str
    local_track_id: int
    timestamp: float
    bbox: List[float]  # [x1, y1, x2, y2]
    world_position: List[float]  # [x, y] 世界坐标
    feature: Optional[np.ndarray]  # Re-ID特征向量
    confidence: float
    class_name: str = "person"


@dataclass
class AsyncFusedTrack:
    """异步融合轨迹"""
    global_id: int
    kf: KalmanFilter  # 使用卡尔曼滤波器进行状态估计
    world_position: List[float]  # [x, y]
    velocity: List[float]  # [vx, vy]
    cameras: List[str]  # 观测到的摄像头列表
    confidence: float
    last_seen: float
    age: int  # 轨迹存在的帧数
    hit_streak: int  # 连续观测次数


@dataclass
class AsyncFusionResult:
    """异步融合结果"""
    timestamp: float
    global_tracks: List[AsyncFusedTrack]
    removed_tracks: List[int]
    fusion_info: Dict[str, Any]
    id_mapping: Dict[Tuple[str, int], int]  # 新增: (camera_id, local_track_id) -> global_id


class AsyncFusionCore:
    """异步多摄像头融合核心"""
    
    def __init__(self, max_distance: float = 2.0, feature_threshold: float = 0.70):  # 平衡的阈值
        self.logger = get_logger("async_fusion_core")
        self.max_distance = max_distance
        self.feature_threshold = feature_threshold
        
        # 全局轨迹状态
        self.global_tracks: Dict[int, AsyncFusedTrack] = {}
        self.next_global_id = 1000
        
        # 观测历史（用于特征匹配）
        self.observation_history: Dict[int, List[AsyncCameraObservation]] = {}
        self.max_history_length = 10
        
        # 融合参数
        self.max_age = 80  # 最大失踪帧数（10秒@8fps）
        self.min_hits = 1   # 最小观测次数，降低以便更快看到轨迹
        
        # 最近删除的轨迹（用于避免ID切换）
        self._recently_removed_tracks = []
        
        self.logger.info("异步融合核心初始化完成")
    
    async def process_observations(
        self, 
        observations: List[AsyncCameraObservation]
    ) -> AsyncFusionResult:
        """处理观测数据并进行融合"""
        start_time = time.time()
        
        if not observations:
            return AsyncFusionResult(
                timestamp=start_time,
                global_tracks=list(self.global_tracks.values()),
                removed_tracks=[],
                fusion_info={"processing_time_ms": 0},
                id_mapping={},
            )
        
        # 1. 数据关联 - 将观测分配给现有轨迹或创建新轨迹
        id_mapping: Dict[Tuple[str, int], int] = {}
        matched_pairs, unmatched_observations = await self._associate_observations(observations)
        
        # 2. 更新匹配的轨迹
        for obs, global_id in matched_pairs:
            await self._update_track(global_id, obs)
            id_mapping[(obs.camera_id, obs.local_track_id)] = global_id
        
        # 3. 创建新轨迹
        for obs in unmatched_observations:
            new_global_id = await self._create_new_track(obs)
            if new_global_id:
                id_mapping[(obs.camera_id, obs.local_track_id)] = new_global_id
        
        # 4. 预测和清理过期轨迹
        removed_tracks = await self._predict_and_cleanup()
        
        # 5. 返回融合结果
        processing_time = (time.time() - start_time) * 1000
        
        return AsyncFusionResult(
            timestamp=start_time,
            global_tracks=[track for track in self.global_tracks.values() 
                          if track.hit_streak >= self.min_hits],
            removed_tracks=removed_tracks,
            fusion_info={
                "processing_time_ms": processing_time,
                "total_observations": len(observations),
                "active_tracks": len(self.global_tracks),
                "matched_pairs": len(matched_pairs),
                "new_tracks": len(unmatched_observations)
            },
            id_mapping=id_mapping,
        )
    
    async def _associate_observations(
        self, 
        observations: List[AsyncCameraObservation]
    ) -> Tuple[List[Tuple[AsyncCameraObservation, int]], List[AsyncCameraObservation]]:
        """数据关联算法 - 使用匈牙利算法避免冲突"""
        if not observations or not self.global_tracks:
            return [], observations
        
        # 构建代价矩阵
        cost_matrix = []
        track_ids = list(self.global_tracks.keys())
        
        for obs in observations:
            row = []
            for track_id in track_ids:
                track = self.global_tracks[track_id]
                score = await self._calculate_association_score(obs, track)
                # 转换为代价（越低越好）
                cost = 1.0 - score
                row.append(cost)
            cost_matrix.append(row)
        
        # 使用匈牙利算法进行最优分配
        from scipy.optimize import linear_sum_assignment
        import numpy as np
        
        if len(cost_matrix) > 0 and len(cost_matrix[0]) > 0:
            cost_matrix = np.array(cost_matrix)
            obs_indices, track_indices = linear_sum_assignment(cost_matrix)
            
            matched_pairs = []
            unmatched_observations = []
            
            matched_obs_set = set()
            
            for obs_idx, track_idx in zip(obs_indices, track_indices):
                cost = cost_matrix[obs_idx, track_idx]
                score = 1.0 - cost
                
                # 调整关联阈值，降低ID切换概率
                if score > 0.3:  # 降低阈值，减少ID切换
                    obs = observations[obs_idx]
                    track_id = track_ids[track_idx]
                    matched_pairs.append((obs, track_id))
                    matched_obs_set.add(obs_idx)
            
            # 收集未匹配的观测
            for i, obs in enumerate(observations):
                if i not in matched_obs_set:
                    unmatched_observations.append(obs)
        else:
            matched_pairs = []
            unmatched_observations = observations
        
        return matched_pairs, unmatched_observations
    
    async def _calculate_association_score(
        self, 
        obs: AsyncCameraObservation, 
        track: AsyncFusedTrack
    ) -> float:
        """计算观测与轨迹的关联分数（V3，增强单摄稳定性）"""
        
        # 1. 空间距离分数
        obs_pos = np.array(obs.world_position)
        track_pos = np.array(track.world_position)
        distance = np.linalg.norm(obs_pos - track_pos)
        
        if distance > self.max_distance:
            return 0.0
        
        spatial_score = 1.0 - (distance / self.max_distance)
        
        # 2. 特征相似度分数 - 更稳定的方法
        feature_score = 0.0
        if obs.feature is not None and track.global_id in self.observation_history:
            # 获取最近的历史特征（不用平均，减少噪声）
            history_features = [h.feature for h in self.observation_history[track.global_id][-3:] if h.feature is not None]
            if history_features:
                # 与最近几个特征比较，取最大相似度（更稳定）
                max_similarity = 0.0
                for hist_feat in history_features:
                    if hist_feat is not None:
                        # 确保特征已归一化
                        norm_obs = obs.feature / (np.linalg.norm(obs.feature) + 1e-8)
                        norm_hist = hist_feat / (np.linalg.norm(hist_feat) + 1e-8)
                        similarity = np.dot(norm_obs, norm_hist)
                        max_similarity = max(max_similarity, similarity)
                
                # 降低特征阈值，给单摄稳定性更多权重
                if max_similarity > 0.65:  # 降低阈值
                    feature_score = (max_similarity - 0.65) / (1.0 - 0.65)

        # 3. 检查local_track_id是否一致
        is_local_id_consistent = False
        if obs.camera_id in track.cameras:
            # 查找此摄像头在轨迹历史中的最新观测
            latest_obs_in_cam = next((h for h in reversed(self.observation_history.get(track.global_id, [])) if h.camera_id == obs.camera_id), None)
            if latest_obs_in_cam and latest_obs_in_cam.local_track_id == obs.local_track_id:
                is_local_id_consistent = True

        # 4. 根据场景计算最终分数 - 优先保证单摄稳定性
        if is_local_id_consistent:
            # 场景A: 单摄稳定跟踪。local_id没变，基本就是同一个人。
            # 极大权重给空间距离，几乎忽略特征变化
            base_score = 0.98 * spatial_score + 0.02
            # 如果特征也匹配，给小幅加分
            if feature_score > 0.1:
                base_score = min(1.0, base_score + 0.01)
            return base_score
        else:
            # 场景B: 跨摄像头关联 或 单摄ID切换（重捕获）。
            # 需要特征匹配，但不要过于严格
            if feature_score > 0.1:  # 降低特征要求
                # 权重：空间50%，特征50%
                return feature_score * 0.5 + spatial_score * 0.5
            else:
                # 如果特征完全不匹配，给很低分但不是0
                return spatial_score * 0.05
    
    async def _update_track(self, global_id: int, obs: AsyncCameraObservation):
        """更新现有轨迹 - 使用卡尔曼滤波器"""
        track = self.global_tracks[global_id]
        
        # 计算时间差
        dt = obs.timestamp - track.last_seen
        if dt <= 0:
            dt = 0.1  # 避免dt为0或负数
        
        # 1. 预测
        track.kf.predict(dt)
        
        # 2. 更新
        measurement = np.array([obs.world_position]).T
        track.kf.update(measurement)
        
        # 3. 从滤波器状态更新轨迹信息
        updated_state = track.kf.x
        track.world_position = updated_state[0:2].flatten().tolist()
        track.velocity = updated_state[2:4].flatten().tolist()
        
        # 更新其他属性
        track.confidence = max(track.confidence, obs.confidence)
        track.last_seen = obs.timestamp
        track.hit_streak += 1
        track.age += 1
        
        # 更新摄像头列表
        if obs.camera_id not in track.cameras:
            track.cameras.append(obs.camera_id)
        
        # 保存观测历史
        if global_id not in self.observation_history:
            self.observation_history[global_id] = []
        
        self.observation_history[global_id].append(obs)
        
        # 限制历史长度
        if len(self.observation_history[global_id]) > self.max_history_length:
            self.observation_history[global_id].pop(0)
    
    async def _create_new_track(self, obs: AsyncCameraObservation) -> Optional[int]:
        """创建新轨迹, 返回新的global_id"""
        # 增强的轨迹重用逻辑：优先基于位置重用最近删除的轨迹
        reuse_id = None
        current_time = obs.timestamp
        obs_pos = np.array(obs.world_position)

        if hasattr(self, '_recently_removed_tracks'):
            for track_info in self._recently_removed_tracks[:]:
                # 检查时间（3秒内）和空间（1.5米内）- 放宽条件
                if (current_time - track_info['remove_time'] < 3.0):
                    last_pos = np.array(track_info['last_position'])
                    distance = np.linalg.norm(obs_pos - last_pos)
                    
                    if distance < 1.5: # 1.5米内
                        reuse_id = track_info['global_id']
                        self._recently_removed_tracks.remove(track_info)
                        self.logger.info(
                            f"位置重用轨迹ID {reuse_id} for {obs.camera_id} "
                            f"(local_id {obs.local_track_id}), 距离: {distance:.2f}m"
                        )
                        break
        
        if reuse_id:
            global_id = reuse_id
        else:
            global_id = self.next_global_id
            self.next_global_id += 1
        
        # 确保初始位置在合理范围内
        init_pos = [
            np.clip(obs.world_position[0], 0, 30.6),
            np.clip(obs.world_position[1], 0, 16.2)
        ]
        
        # 创建并初始化卡尔曼滤波器
        kf = KalmanFilter(dt=0.1, std_acc=0.5, std_meas=0.5)
        kf.x[0:2] = np.array([init_pos]).T
        
        new_track = AsyncFusedTrack(
            global_id=global_id,
            kf=kf,
            world_position=init_pos,
            velocity=[0.0, 0.0],
            cameras=[obs.camera_id],
            confidence=obs.confidence,
            last_seen=obs.timestamp,
            age=1,
            hit_streak=1
        )
        
        self.global_tracks[global_id] = new_track
        
        # 初始化观测历史
        self.observation_history[global_id] = [obs]
        
        self.logger.info(f"创建新轨迹 {global_id} 于位置 {obs.world_position} (摄像头: {obs.camera_id}, local_id: {obs.local_track_id})")
        return global_id
    
    async def _predict_and_cleanup(self) -> List[int]:
        """预测轨迹并清理过期轨迹"""
        current_time = time.time()
        removed_tracks = []
        
        tracks_to_remove = []
        for global_id, track in self.global_tracks.items():
            # 使用卡尔曼滤波器进行预测
            dt = current_time - track.last_seen
            if dt > 0:
                track.kf.predict(dt)
                updated_state = track.kf.x
                track.world_position = updated_state[0:2].flatten().tolist()
                track.velocity = updated_state[2:4].flatten().tolist()

            # 检查是否需要删除（基于时间而不是帧数）
            max_age_seconds = self.max_age / 8.0  # 假设8fps
            if (current_time - track.last_seen > max_age_seconds):
                tracks_to_remove.append(global_id)
                removed_tracks.append(global_id)
                self.logger.info(f"删除过期轨迹 {global_id}, 最后观测时间差: {current_time - track.last_seen:.1f}s")
        
        # 删除过期轨迹
        for global_id in tracks_to_remove:
            track = self.global_tracks[global_id]
            # 记录删除的轨迹信息
            if self.observation_history.get(global_id):
                last_obs = self.observation_history[global_id][-1]
                self._recently_removed_tracks.append({
                    'global_id': global_id,
                    'camera_id': last_obs.camera_id,
                    'local_track_id': last_obs.local_track_id,
                    'remove_time': current_time,
                    'last_position': track.world_position
                })
            
            del self.global_tracks[global_id]
            if global_id in self.observation_history:
                del self.observation_history[global_id]
        
        # 清理太旧的记录（超过5秒）
        self._recently_removed_tracks = [
            info for info in self._recently_removed_tracks
            if current_time - info['remove_time'] < 5.0
        ]
        
        return removed_tracks


class AsyncFusionService:
    """异步多摄像头融合服务"""
    
    def __init__(self, fusion_interval: float = 0.1):
        self.logger = get_logger("async_fusion_service")
        self.fusion_core = AsyncFusionCore()
        self.fusion_interval = fusion_interval  # 100ms融合间隔
        
        # 观测数据缓冲
        self.observation_buffer: List[AsyncCameraObservation] = []
        self.buffer_lock = asyncio.Lock()
        
        # 运行状态
        self.running = False
        self.fusion_task: Optional[asyncio.Task] = None
        
        # 性能统计
        self.stats = {
            'total_observations': 0,
            'total_fusions': 0,
            'avg_fusion_time_ms': 0.0,
            'active_tracks': 0,
            'fusion_fps': 0.0
        }
        
        self.fusion_times = []
        self.last_stats_time = time.time()
    
    async def add_observation(self, observation: AsyncCameraObservation):
        """添加观测数据"""
        async with self.buffer_lock:
            self.observation_buffer.append(observation)
            self.stats['total_observations'] += 1
    
    async def start(self):
        """启动融合服务"""
        if self.running:
            return
        
        self.running = True
        
        # 启动融合任务
        self.fusion_task = asyncio.create_task(
            self._fusion_loop(),
            name="fusion_loop"
        )
        
        self.logger.info(f"异步融合服务已启动，融合间隔: {self.fusion_interval}s")
    
    async def stop(self):
        """停止融合服务"""
        self.running = False
        
        if self.fusion_task:
            self.fusion_task.cancel()
            try:
                await self.fusion_task
            except asyncio.CancelledError:
                pass
        
        self.logger.info("异步融合服务已停止")
    
    async def _fusion_loop(self):
        """主融合循环"""
        try:
            while self.running:
                start_time = time.time()
                
                # 获取并清空观测缓冲
                async with self.buffer_lock:
                    observations = self.observation_buffer.copy()
                    self.observation_buffer.clear()
                
                # 执行融合
                if observations:
                    fusion_result = await self.fusion_core.process_observations(observations)
                    
                    # 更新统计
                    fusion_time = (time.time() - start_time) * 1000
                    self.fusion_times.append(fusion_time)
                    self.stats['total_fusions'] += 1
                    self.stats['active_tracks'] = len(fusion_result.global_tracks)
                    
                    # 计算平均融合时间
                    if len(self.fusion_times) > 100:
                        self.fusion_times.pop(0)
                    self.stats['avg_fusion_time_ms'] = sum(self.fusion_times) / len(self.fusion_times)
                    
                    # 计算融合FPS
                    current_time = time.time()
                    if current_time - self.last_stats_time >= 1.0:
                        self.stats['fusion_fps'] = self.stats['total_fusions'] / (current_time - self.last_stats_time)
                        self.last_stats_time = current_time
                    
                    # 处理融合结果（在完整系统中会发送到下游组件）
                    await self._handle_fusion_result(fusion_result)
                
                # 等待下一个融合周期
                await asyncio.sleep(self.fusion_interval)
                
        except Exception as e:
            self.logger.error(f"融合循环异常: {e}", exc_info=True)
    
    async def _handle_fusion_result(self, result: AsyncFusionResult):
        """处理融合结果"""
        # 在完整系统中，这里会将结果发送到API服务或其他下游组件
        self.logger.debug(
            f"融合完成: {len(result.global_tracks)} 个活跃轨迹, "
            f"处理时间: {result.fusion_info['processing_time_ms']:.2f}ms"
        )
    
    async def get_current_tracks(self) -> List[AsyncFusedTrack]:
        """获取当前活跃轨迹"""
        return [track for track in self.fusion_core.global_tracks.values()
                if track.hit_streak >= self.fusion_core.min_hits]
    
    async def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return self.stats.copy()
    
    async def __aenter__(self):
        """异步上下文管理器入口"""
        await self.start()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口"""
        await self.stop()


# 便利函数
async def create_async_fusion_service(fusion_interval: float = 0.1) -> AsyncFusionService:
    """创建异步融合服务"""
    service = AsyncFusionService(fusion_interval)
    await service.start()
    return service


# 单独运行测试
async def main():
    """测试主函数"""
    import sys
    from pathlib import Path
    
    # 添加项目路径
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    
    from mall_flow.utils import setup_logging
    
    setup_logging("INFO")
    logger = get_logger("test_async_fusion")
    
    logger.info("🔗 测试异步融合服务")
    
    try:
        async with AsyncFusionService(fusion_interval=0.5) as fusion_service:
            logger.info("异步融合服务已启动")
            
            # 创建测试观测
            for i in range(10):
                obs = AsyncCameraObservation(
                    camera_id=f"cam_{i % 3}",
                    local_track_id=i,
                    timestamp=time.time(),
                    bbox=[100 + i*10, 100 + i*10, 200 + i*10, 200 + i*10],
                    world_position=[10.0 + i, 20.0 + i],
                    feature=np.random.random(256).astype(np.float32),
                    confidence=0.8
                )
                
                await fusion_service.add_observation(obs)
                await asyncio.sleep(0.1)
            
            # 等待处理
            await asyncio.sleep(2)
            
            # 获取结果
            tracks = await fusion_service.get_current_tracks()
            stats = await fusion_service.get_stats()
            
            logger.info(f"当前轨迹数: {len(tracks)}")
            logger.info(f"性能统计: {stats}")
            
    except KeyboardInterrupt:
        logger.info("收到中断信号")
    except Exception as e:
        logger.error(f"测试异常: {e}", exc_info=True)
    
    logger.info("测试完成")


if __name__ == "__main__":
    asyncio.run(main())