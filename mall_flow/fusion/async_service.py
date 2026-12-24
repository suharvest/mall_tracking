"""通用异步多摄像头轨迹融合服务"""

import asyncio
from collections import deque
import math
import time
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..utils import get_logger
from .kalman_filter import KalmanFilter


@dataclass
class AsyncCameraObservation:
    """异步摄像头观测数据"""

    camera_id: str
    local_track_id: int
    timestamp: float
    bbox: List[float]  # [x1, y1, x2, y2]
    world_position: Optional[List[float]]  # [x, y] 世界坐标（无标定时可为None）
    feature: Optional[np.ndarray]  # Re-ID特征向量
    confidence: float
    class_name: str = "person"
    quality: float = 1.0  # 观测质量 (0, 1]，由边缘截断/标定质量/置信度决定
    world_covariance: Optional[np.ndarray] = None  # 2x2 地面投影协方差矩阵 (m^2)


@dataclass
class AsyncFusedTrack:
    """异步融合轨迹"""

    global_id: int
    kf: KalmanFilter
    world_position: Optional[List[float]]  # [x, y]
    velocity: List[float]  # [vx, vy]
    cameras: List[str]  # 历史观测到该目标的摄像头列表
    confidence: float
    last_seen: float
    age: int
    hit_streak: int
    ema_feature: Optional[np.ndarray] = None
    feature_gallery: List[np.ndarray] = field(default_factory=list)
    last_camera_id: str = ""
    has_world_position: bool = False
    last_predicted: float = 0.0
    trajectory: Deque[List[float]] = field(default_factory=lambda: deque(maxlen=60))


def _append_trajectory_point(
    trajectory: Deque[List[float]],
    pos: Optional[List[float]],
    min_step_m: float = 0.05,
) -> None:
    """Append a finite [x, y] world point to a bounded trajectory ring buffer with jitter suppression."""
    if pos is None or len(pos) < 2:
        return
    x, y = float(pos[0]), float(pos[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return
    pt = [round(x, 3), round(y, 3)]
    if trajectory:
        lx, ly = trajectory[-1]
        if math.hypot(pt[0] - lx, pt[1] - ly) < min_step_m:
            return
    trajectory.append(pt)


@dataclass
class AsyncFusionResult:
    """异步融合结果"""

    timestamp: float
    global_tracks: List[AsyncFusedTrack]
    removed_tracks: List[int]
    fusion_info: Dict[str, Any]
    id_mapping: Dict[Tuple[str, int], int]  # (camera_id, local_track_id) -> global_id


from ..backends.base import sanitize_embedding


def _normalize_feature(feat: Optional[np.ndarray]) -> Optional[np.ndarray]:
    return sanitize_embedding(feat)


def _cosine_similarity(f1: Optional[np.ndarray], f2: Optional[np.ndarray]) -> Optional[float]:
    n1 = _normalize_feature(f1)
    n2 = _normalize_feature(f2)
    if n1 is None or n2 is None or n1.shape != n2.shape:
        return None
    return float(np.clip(np.dot(n1, n2), -1.0, 1.0))


class AsyncFusionCore:
    """通用异步多摄像头融合核心（支持重叠视野世界坐标融合与无重叠Re-ID接力）"""

    def __init__(
        self,
        max_distance: float = 1.5,
        feature_threshold: float = 0.65,
        spatial_weight: float = 0.65,
        appearance_weight: float = 0.35,
        min_hits: int = 3,
        max_age_seconds: float = 4.0,
        lost_ttl_seconds: float = 12.0,
        max_speed: float = 3.0,
        base_std_meas: float = 0.4,
        chi2_gate: float = 9.21,  # 2自由度卡方99%门控阈值
        merge_interval_ticks: int = 10,
        world_bounds: Optional[Tuple[float, float, float, float]] = None,
        adjacent_cameras: Optional[Dict[str, List[str]]] = None,
    ):
        self.logger = get_logger("async_fusion_core")
        self.max_distance = float(max_distance)
        self.feature_threshold = float(feature_threshold)
        self.spatial_weight = float(spatial_weight)
        self.appearance_weight = float(appearance_weight)
        self.min_hits = max(1, int(min_hits))
        self.max_age_seconds = float(max_age_seconds)
        self.lost_ttl_seconds = float(lost_ttl_seconds)
        self.max_speed = float(max_speed)
        self.base_std_meas = float(base_std_meas)
        self.chi2_gate = float(chi2_gate)
        self.merge_interval_ticks = max(1, int(merge_interval_ticks))
        self._tick_count = 0
        self.world_bounds = world_bounds
        self.adjacent_cameras = adjacent_cameras or {}

        self.global_tracks: Dict[int, AsyncFusedTrack] = {}
        self.lost_tracks: Dict[int, AsyncFusedTrack] = {}
        self.local_to_global: Dict[Tuple[str, int], int] = {}
        self.next_global_id = 1000
        self.max_gallery_size = 5
        self.ema_alpha = 0.3

        self._last_process_time: Optional[float] = None
        self.stats_counters = {
            "cross_camera_merges": 0,
            "lost_reacquisitions": 0,
            "tentative_filtered": 0,
            "cluster_merges": 0,
        }

        self.logger.info(
            f"通用融合核心初始化完成 (max_dist={self.max_distance}m, "
            f"reid_th={self.feature_threshold}, min_hits={self.min_hits})"
        )

    async def process_observations(
        self,
        observations: List[AsyncCameraObservation],
        frame_time: Optional[float] = None,
    ) -> AsyncFusionResult:
        """处理同一时间窗口内的多路观测并更新全局轨迹"""
        t_start = time.time()

        # 确定本次融合的逻辑时钟（优先使用显式 frame_time，否则取批次最新观测时间戳；未传 frame_time 的空批次保持当前时钟并返回已有确认轨迹快照）
        if frame_time is not None:
            candidate_ts = float(frame_time)
        elif observations:
            candidate_ts = max(float(obs.timestamp) for obs in observations)
        else:
            confirmed_tracks = [
                t for t in self.global_tracks.values() if t.hit_streak >= self.min_hits
            ]
            processing_ms = (time.time() - t_start) * 1000.0
            return AsyncFusionResult(
                timestamp=self._last_process_time if self._last_process_time is not None else 0.0,
                global_tracks=confirmed_tracks,
                removed_tracks=[],
                fusion_info={
                    "processing_time_ms": processing_ms,
                    "total_observations": 0,
                    "deduped_observations": 0,
                    "active_tracks": len(self.global_tracks),
                    "confirmed_tracks": len(confirmed_tracks),
                    "lost_tracks": len(self.lost_tracks),
                    "matched_pairs": 0,
                    **self.stats_counters,
                },
                id_mapping=dict(self.local_to_global),
            )
        if self._last_process_time is not None and candidate_ts < self._last_process_time:
            now_ts = self._last_process_time
        else:
            now_ts = candidate_ts
        self._last_process_time = now_ts

        # 1. 先清理已超时轨迹（Active -> Lost -> Removed），防止长间隔后旧Active ID被直接复活
        removed_tracks = self._cleanup_expired_tracks(now_ts)

        # 2. 同一窗口内对同一 (camera_id, local_track_id) 只保留最新观测，并过滤已过期的积压观测
        deduped = [
            obs for obs in self._deduplicate_observations(observations)
            if (now_ts - obs.timestamp) <= self.max_age_seconds
        ]

        # 3. 将所有活跃轨迹预测到当前时刻 now_ts
        self._predict_tracks_to(now_ts)

        matched_pairs: List[Tuple[AsyncCameraObservation, int]] = []
        used_track_cameras: Dict[int, Set[str]] = {}

        if deduped:
            # 阶段1：局部轨迹连续性关联（同摄像头同 local_track_id）
            stage1_matched, remaining_obs = self._match_local_continuity(
                deduped, now_ts, used_track_cameras
            )
            matched_pairs.extend(stage1_matched)

            # 阶段2：跨摄像头 / 新局部ID 与活跃全局轨迹做匈牙利最优匹配
            stage2_matched, unmatched_obs = self._match_with_active_tracks(
                remaining_obs, now_ts, used_track_cameras
            )
            matched_pairs.extend(stage2_matched)

            # 更新已匹配轨迹（同一 tick 内同 gid 禁止混入不同维度的有效 Re-ID 特征）
            pending_dims: Dict[int, int] = {}
            recheck_unmatched: List[AsyncCameraObservation] = []
            committed_matches = 0
            for obs, gid in matched_pairs:
                track = self.global_tracks[gid]
                norm_obs = _normalize_feature(obs.feature)
                expected_dim = (
                    track.ema_feature.shape[0]
                    if track.ema_feature is not None
                    else pending_dims.get(gid)
                )
                if norm_obs is not None and expected_dim is not None and norm_obs.shape[0] != expected_dim:
                    recheck_unmatched.append(obs)
                    continue
                if norm_obs is not None:
                    pending_dims[gid] = norm_obs.shape[0]
                committed_matches += 1
                if obs.camera_id not in track.cameras:
                    self.stats_counters["cross_camera_merges"] += 1
                self._update_track(gid, obs)
                key = (obs.camera_id, obs.local_track_id)
                self.local_to_global[key] = gid
            if recheck_unmatched:
                unmatched_obs = unmatched_obs + recheck_unmatched

            # 阶段3：对未匹配观测，先尝试在 Lost 池重识别，否则创建新轨迹
            reacquired, still_unmatched = self._match_with_lost_tracks(
                unmatched_obs, now_ts, used_track_cameras
            )
            for obs, gid in reacquired:
                track = self.lost_tracks.pop(gid)
                self.global_tracks[gid] = track
                if obs.camera_id not in track.cameras:
                    self.stats_counters["cross_camera_merges"] += 1
                self._update_track(gid, obs)
                used_track_cameras.setdefault(gid, set()).add(obs.camera_id)
                key = (obs.camera_id, obs.local_track_id)
                self.local_to_global[key] = gid
                self.stats_counters["lost_reacquisitions"] += 1

            for obs in still_unmatched:
                # 若同批次前面刚创建了其他摄像头的新轨迹且与当前观测高度一致，直接合并而非分裂
                merged_gid = self._find_same_batch_match(obs, now_ts, used_track_cameras)
                if merged_gid is not None:
                    is_new_cam = obs.camera_id not in self.global_tracks[merged_gid].cameras
                    self._update_track(merged_gid, obs)
                    if is_new_cam:
                        self.stats_counters["cross_camera_merges"] += 1
                    gid = merged_gid
                else:
                    gid = self._create_new_track(obs)
                used_track_cameras.setdefault(gid, set()).add(obs.camera_id)
                key = (obs.camera_id, obs.local_track_id)
                self.local_to_global[key] = gid

        # 4. 周期性全局轨迹聚类合并（消除阶段1锁定导致的长期重复双影）
        self._tick_count += 1
        if self._tick_count % self.merge_interval_ticks == 0 and len(self.global_tracks) > 1:
            self._merge_duplicate_tracks(now_ts)

        confirmed_tracks = [
            t for t in self.global_tracks.values() if t.hit_streak >= self.min_hits
        ]
        processing_ms = (time.time() - t_start) * 1000.0

        return AsyncFusionResult(
            timestamp=now_ts,
            global_tracks=confirmed_tracks,
            removed_tracks=removed_tracks,
            fusion_info={
                "processing_time_ms": processing_ms,
                "total_observations": len(observations),
                "deduped_observations": len(deduped),
                "active_tracks": len(self.global_tracks),
                "confirmed_tracks": len(confirmed_tracks),
                "lost_tracks": len(self.lost_tracks),
                "matched_pairs": committed_matches if deduped else 0,
                **self.stats_counters,
            },
            id_mapping=dict(self.local_to_global),
        )

    def _deduplicate_observations(
        self, observations: List[AsyncCameraObservation]
    ) -> List[AsyncCameraObservation]:
        latest_by_local: Dict[Tuple[str, int], AsyncCameraObservation] = {}
        for obs in observations:
            key = (obs.camera_id, obs.local_track_id)
            prev = latest_by_local.get(key)
            if prev is None or obs.timestamp >= prev.timestamp:
                latest_by_local[key] = obs
        return list(latest_by_local.values())

    def _predict_tracks_to(self, now_ts: float) -> None:
        for track in self.global_tracks.values():
            dt = now_ts - track.last_predicted
            if dt > 0.0:
                track.last_predicted = now_ts
                if track.has_world_position:
                    track.kf.predict(min(dt, 1.0))
                    state = track.kf.x
                    vx, vy = float(state[2, 0]), float(state[3, 0])
                    speed = float(np.hypot(vx, vy))
                    if speed > self.max_speed:
                        scale = self.max_speed / speed
                        vx *= scale
                        vy *= scale
                        track.kf.x[2, 0] = vx
                        track.kf.x[3, 0] = vy
                    track.world_position = [float(state[0, 0]), float(state[1, 0])]
                    track.velocity = [vx, vy]

    def _match_local_continuity(
        self,
        observations: List[AsyncCameraObservation],
        now_ts: float,
        used_track_cameras: Dict[int, Set[str]],
    ) -> Tuple[List[Tuple[AsyncCameraObservation, int]], List[AsyncCameraObservation]]:
        matched: List[Tuple[AsyncCameraObservation, int]] = []
        remaining: List[AsyncCameraObservation] = []

        for obs in observations:
            key = (obs.camera_id, obs.local_track_id)
            gid = self.local_to_global.get(key)
            if gid is None or gid not in self.global_tracks:
                remaining.append(obs)
                continue

            track = self.global_tracks[gid]
            if obs.camera_id in used_track_cameras.get(gid, set()):
                remaining.append(obs)
                continue
            if self._has_feature_dim_mismatch(obs.feature, track):
                remaining.append(obs)
                continue

            # 空间合理性校验，防止 ByteTrack ID 突变
            if obs.world_position is not None and track.has_world_position and track.world_position is not None:
                dt = max(0.0, now_ts - track.last_seen)
                dist = float(np.linalg.norm(np.array(obs.world_position) - np.array(track.world_position)))
                sanity_gate = max(2.5, self.max_distance * 1.8) + dt * self.max_speed * 0.5
                if dist > sanity_gate:
                    remaining.append(obs)
                    continue

            matched.append((obs, gid))
            used_track_cameras.setdefault(gid, set()).add(obs.camera_id)

        return matched, remaining

    def _match_with_active_tracks(
        self,
        observations: List[AsyncCameraObservation],
        now_ts: float,
        used_track_cameras: Dict[int, Set[str]],
    ) -> Tuple[List[Tuple[AsyncCameraObservation, int]], List[AsyncCameraObservation]]:
        if not observations or not self.global_tracks:
            return [], observations

        track_ids = list(self.global_tracks.keys())
        n_obs = len(observations)
        n_trk = len(track_ids)
        cost_matrix = np.full((n_obs, n_trk), 1.0, dtype=np.float64)

        for i, obs in enumerate(observations):
            for j, gid in enumerate(track_ids):
                if obs.camera_id in used_track_cameras.get(gid, set()):
                    continue
                track = self.global_tracks[gid]
                score = self._association_score(obs, track, now_ts)
                if score > 0.0:
                    cost_matrix[i, j] = 1.0 - score

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matched: List[Tuple[AsyncCameraObservation, int]] = []
        matched_obs_idx: Set[int] = set()
        min_score = 0.30

        for r, c in zip(row_ind, col_ind):
            score = 1.0 - cost_matrix[r, c]
            if score >= min_score:
                obs = observations[r]
                gid = track_ids[c]
                if obs.camera_id not in used_track_cameras.get(gid, set()):
                    matched.append((obs, gid))
                    matched_obs_idx.add(r)
                    used_track_cameras.setdefault(gid, set()).add(obs.camera_id)

        unmatched = [obs for idx, obs in enumerate(observations) if idx not in matched_obs_idx]
        return matched, unmatched

    def _match_with_lost_tracks(
        self,
        observations: List[AsyncCameraObservation],
        now_ts: float,
        used_track_cameras: Optional[Dict[int, Set[str]]] = None,
    ) -> Tuple[List[Tuple[AsyncCameraObservation, int]], List[AsyncCameraObservation]]:
        if not observations or not self.lost_tracks:
            return [], observations

        lost_ids = list(self.lost_tracks.keys())
        cost_matrix = np.full((len(observations), len(lost_ids)), 1.0, dtype=np.float64)
        used_map = used_track_cameras if used_track_cameras is not None else {}

        for i, obs in enumerate(observations):
            for j, gid in enumerate(lost_ids):
                if obs.camera_id in used_map.get(gid, set()):
                    continue
                track = self.lost_tracks[gid]
                dt = max(0.0, now_ts - track.last_seen)
                if dt > self.lost_ttl_seconds:
                    continue

                if self._has_feature_dim_mismatch(obs.feature, track):
                    continue
                feat_sim = self._track_feature_similarity(obs.feature, track)

                if obs.world_position is not None and track.has_world_position and track.world_position is not None:
                    dist = float(np.linalg.norm(np.array(obs.world_position) - np.array(track.world_position)))
                    reachable = self.max_distance + self.max_speed * dt
                    if dist > reachable:
                        continue
                    spatial_score = 1.0 - (dist / max(reachable, 1e-6))

                    if feat_sim is not None:
                        # 有 Re-ID 特征时必须外观基本一致，禁止盲目位置复用（随 feature_threshold 缩放）
                        if feat_sim < max(0.10, self.feature_threshold - 0.10):
                            continue
                        score = 0.45 * spatial_score + 0.55 * max(0.0, feat_sim)
                    else:
                        score = 0.8 * spatial_score if dt <= 3.0 else 0.0
                else:
                    # 无世界坐标时仅依赖 Re-ID + 拓扑可达性
                    if not self._is_camera_transition_allowed(track.last_camera_id, obs.camera_id):
                        continue
                    if feat_sim is None or feat_sim < self.feature_threshold:
                        continue
                    score = feat_sim

                if score > 0.0:
                    cost_matrix[i, j] = 1.0 - score

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matched: List[Tuple[AsyncCameraObservation, int]] = []
        matched_obs_idx: Set[int] = set()

        for r, c in zip(row_ind, col_ind):
            score = 1.0 - cost_matrix[r, c]
            if score >= 0.45:
                obs = observations[r]
                gid = lost_ids[c]
                if obs.camera_id in used_map.get(gid, set()):
                    continue
                used_map.setdefault(gid, set()).add(obs.camera_id)
                matched.append((obs, gid))
                matched_obs_idx.add(r)

        unmatched = [obs for idx, obs in enumerate(observations) if idx not in matched_obs_idx]
        return matched, unmatched

    def _obs_covariance(self, obs: AsyncCameraObservation) -> np.ndarray:
        if obs.world_covariance is not None:
            return np.asarray(obs.world_covariance, dtype=np.float64)
        std_meas = self.base_std_meas / max(float(obs.quality), 0.15)
        return np.eye(2, dtype=np.float64) * (std_meas ** 2)

    def _association_score(
        self, obs: AsyncCameraObservation, track: AsyncFusedTrack, now_ts: float
    ) -> float:
        """计算跨路/新局部ID观测与活跃轨迹的关联分数（马氏距离门控 + Re-ID）"""
        dt = max(0.0, now_ts - track.last_seen)
        if self._has_feature_dim_mismatch(obs.feature, track):
            return 0.0
        feat_sim = self._track_feature_similarity(obs.feature, track)

        # 模式A：存在世界坐标（重叠视野 / 标定地面投影）
        if obs.world_position is not None and track.has_world_position and track.world_position is not None:
            pos = np.array(obs.world_position, dtype=np.float64)
            dist = float(np.linalg.norm(pos - np.array(track.world_position)))
            effective_gate = max(self.max_distance * 1.5, self.max_distance + min(1.5, dt * self.max_speed * 0.5))

            if obs.world_covariance is not None:
                # 各向异性马氏距离门控（沿射线方向天然允许更大透视不确定性）
                R_cov = self._obs_covariance(obs)
                d2 = track.kf.mahalanobis_sq(pos.reshape(2, 1), R_cov)
                if d2 > self.chi2_gate or dist > max(effective_gate * 1.5, 3.0):
                    return 0.0
                spatial_score = float(np.exp(-0.5 * d2 / max(self.chi2_gate * 0.35, 1.0)))
            else:
                if dist > effective_gate:
                    return 0.0
                spatial_score = 1.0 - (dist / max(effective_gate, 1e-6))

            if feat_sim is not None:
                score = self.spatial_weight * spatial_score + self.appearance_weight * max(0.0, feat_sim)
                if feat_sim < max(0.08, self.feature_threshold - 0.15):
                    score *= 0.45
                return float(np.clip(score, 0.0, 1.0))

            return float(np.clip(spatial_score * 0.85, 0.0, 1.0))

        # 模式B：无世界坐标（跨区域非重叠视角，纯拓扑 + Re-ID 关联）
        if not self._is_camera_transition_allowed(track.last_camera_id, obs.camera_id):
            return 0.0
        if feat_sim is None or feat_sim < self.feature_threshold:
            return 0.0
        return float(feat_sim)

    def _is_camera_transition_allowed(self, src_cam: str, dst_cam: str) -> bool:
        if not src_cam or src_cam == dst_cam or not self.adjacent_cameras:
            return True
        neighbors = self.adjacent_cameras.get(src_cam)
        if neighbors is None:
            return True
        return dst_cam in neighbors

    @staticmethod
    def _has_feature_dim_mismatch(
        obs_feat: Optional[np.ndarray], track: AsyncFusedTrack
    ) -> bool:
        norm_obs = _normalize_feature(obs_feat)
        if norm_obs is None:
            return False
        if track.ema_feature is not None and track.ema_feature.shape != norm_obs.shape:
            return True
        return any(hist_feat.shape != norm_obs.shape for hist_feat in track.feature_gallery)

    def _track_feature_similarity(
        self, obs_feat: Optional[np.ndarray], track: AsyncFusedTrack
    ) -> Optional[float]:
        norm_obs = _normalize_feature(obs_feat)
        if norm_obs is None:
            return None

        sims: List[float] = []
        ema_norm = _normalize_feature(track.ema_feature)
        if ema_norm is not None and ema_norm.shape == norm_obs.shape:
            sims.append(float(np.dot(norm_obs, ema_norm)))
        for hist_feat in track.feature_gallery:
            hist_norm = _normalize_feature(hist_feat)
            if hist_norm is not None and hist_norm.shape == norm_obs.shape:
                sims.append(float(np.dot(norm_obs, hist_norm)))

        if not sims:
            return None
        return float(np.clip(max(sims), -1.0, 1.0))

    def _update_track(self, global_id: int, obs: AsyncCameraObservation) -> None:
        track = self.global_tracks[global_id]
        dt = max(0.0, obs.timestamp - track.last_predicted)

        if obs.world_position is not None:
            pos = self._clamp_world_position(obs.world_position)
            if track.has_world_position:
                if dt > 1e-4:
                    track.kf.predict(min(dt, 1.0))
                    track.last_predicted = obs.timestamp
                measurement = np.array([pos], dtype=np.float64).T
                if obs.world_covariance is not None:
                    track.kf.update(measurement, R_cov=obs.world_covariance)
                else:
                    std_meas = self.base_std_meas / max(float(obs.quality), 0.15)
                    track.kf.update(measurement, std_meas=std_meas)
            else:
                track.kf.x[0:2] = np.array([pos], dtype=np.float64).T
                track.has_world_position = True
                track.last_predicted = max(track.last_predicted, obs.timestamp)

            state = track.kf.x
            track.world_position = [float(state[0, 0]), float(state[1, 0])]
            track.velocity = [float(state[2, 0]), float(state[3, 0])]
            _append_trajectory_point(track.trajectory, track.world_position)

        track.confidence = max(track.confidence * 0.7 + obs.confidence * 0.3, obs.confidence)
        track.last_seen = max(track.last_seen, obs.timestamp)
        track.last_camera_id = obs.camera_id
        track.hit_streak += 1
        track.age += 1
        if obs.camera_id not in track.cameras:
            track.cameras.append(obs.camera_id)

        # 仅用高置信度（且有世界坐标时低截断）的有限特征更新外观特征库，并保持维度一致
        if obs.confidence >= 0.45 and (obs.world_position is None or obs.quality >= 0.4):
            norm_feat = _normalize_feature(obs.feature)
            if norm_feat is not None:
                if track.ema_feature is None:
                    track.ema_feature = norm_feat
                    track.feature_gallery.append(norm_feat)
                elif track.ema_feature.shape == norm_feat.shape:
                    blended = (1.0 - self.ema_alpha) * track.ema_feature + self.ema_alpha * norm_feat
                    sanitized = _normalize_feature(blended)
                    if sanitized is not None:
                        track.ema_feature = sanitized
                    track.feature_gallery.append(norm_feat)
                    if len(track.feature_gallery) > self.max_gallery_size:
                        track.feature_gallery.pop(0)

    def _merge_duplicate_tracks(self, now_ts: float) -> Dict[int, int]:
        """周期性合并相机集合不相交且时空+外观高度一致的重复轨迹"""
        merged: Dict[int, int] = {}
        gids = sorted(self.global_tracks.keys())
        removed_gids: Set[int] = set()

        for idx, gid_a in enumerate(gids):
            if gid_a in removed_gids:
                continue
            ta = self.global_tracks[gid_a]
            if not ta.has_world_position or ta.world_position is None:
                continue

            for gid_b in gids[idx + 1:]:
                if gid_b in removed_gids:
                    continue
                tb = self.global_tracks[gid_b]
                if not tb.has_world_position or tb.world_position is None:
                    continue
                # 仅合并近期均活跃且来自不同摄像头集合的轨迹，避免同画面两人误合并
                if (now_ts - ta.last_seen) > 1.0 or (now_ts - tb.last_seen) > 1.0:
                    continue
                if set(ta.cameras) & set(tb.cameras):
                    continue

                dist = float(np.linalg.norm(np.array(ta.world_position) - np.array(tb.world_position)))
                if dist > min(self.max_distance, 1.0):
                    continue

                # 速度方向一致性校验（两者均在运动时）
                va, vb = np.array(ta.velocity), np.array(tb.velocity)
                sa, sb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
                if sa > 0.4 and sb > 0.4:
                    cos_v = float(np.dot(va, vb) / (sa * sb))
                    if cos_v < 0.2:
                        continue

                if ta.ema_feature is not None and tb.ema_feature is not None:
                    if ta.ema_feature.shape != tb.ema_feature.shape:
                        continue
                    feat_sim = _cosine_similarity(ta.ema_feature, tb.ema_feature)
                    if feat_sim is None or feat_sim < max(0.15, self.feature_threshold - 0.10):
                        continue

                # 保留较老/观测更充分的轨迹 gid_a，合并 gid_b（保留有效外观特征）
                if ta.ema_feature is None and tb.ema_feature is not None:
                    ta.ema_feature = tb.ema_feature.copy()
                    ta.feature_gallery = list(tb.feature_gallery)
                for cam in tb.cameras:
                    if cam not in ta.cameras:
                        ta.cameras.append(cam)
                ta.hit_streak = max(ta.hit_streak, tb.hit_streak)
                for k, v in list(self.local_to_global.items()):
                    if v == gid_b:
                        self.local_to_global[k] = gid_a
                del self.global_tracks[gid_b]
                removed_gids.add(gid_b)
                merged[gid_b] = gid_a
                self.stats_counters["cluster_merges"] += 1
                self.stats_counters["cross_camera_merges"] += 1

        return merged

    def _find_same_batch_match(
        self,
        obs: AsyncCameraObservation,
        now_ts: float,
        used_track_cameras: Dict[int, Set[str]],
    ) -> Optional[int]:
        """冷启动/同批次多路同时出现新目标时，查找是否可与本批次刚创建的轨迹合并"""
        best_gid = None
        best_score = 0.45
        for gid, track in self.global_tracks.items():
            if obs.camera_id in used_track_cameras.get(gid, set()):
                continue
            score = self._association_score(obs, track, now_ts)
            if score > best_score:
                best_score = score
                best_gid = gid
        return best_gid

    def _create_new_track(self, obs: AsyncCameraObservation) -> int:
        global_id = self.next_global_id
        self.next_global_id += 1

        kf = KalmanFilter(dt=0.1, std_acc=0.5, std_meas=self.base_std_meas)
        has_world = obs.world_position is not None
        init_pos = None
        if has_world and obs.world_position is not None:
            init_pos = self._clamp_world_position(obs.world_position)
            kf.x[0:2] = np.array([init_pos], dtype=np.float64).T

        norm_feat = _normalize_feature(obs.feature) if obs.confidence >= 0.45 else None
        gallery = [norm_feat] if norm_feat is not None else []
        traj: Deque[List[float]] = deque(maxlen=60)
        _append_trajectory_point(traj, init_pos)

        self.global_tracks[global_id] = AsyncFusedTrack(
            global_id=global_id,
            kf=kf,
            world_position=init_pos,
            velocity=[0.0, 0.0],
            cameras=[obs.camera_id],
            confidence=obs.confidence,
            last_seen=obs.timestamp,
            age=1,
            hit_streak=1,
            ema_feature=norm_feat,
            feature_gallery=gallery,
            last_camera_id=obs.camera_id,
            has_world_position=has_world,
            last_predicted=obs.timestamp,
            trajectory=traj,
        )
        return global_id

    def _clamp_world_position(self, pos: List[float]) -> List[float]:
        if self.world_bounds is None:
            return [float(pos[0]), float(pos[1])]
        min_x, min_y, max_x, max_y = self.world_bounds
        return [
            float(np.clip(pos[0], min_x, max_x)),
            float(np.clip(pos[1], min_y, max_y)),
        ]

    def _cleanup_expired_tracks(self, now_ts: float) -> List[int]:
        removed: List[int] = []

        # Active -> Lost
        to_lost = [
            gid for gid, t in self.global_tracks.items()
            if (now_ts - t.last_seen) > self.max_age_seconds
        ]
        for gid in to_lost:
            track = self.global_tracks.pop(gid)
            # 清理 local_to_global 映射
            stale_keys = [k for k, v in self.local_to_global.items() if v == gid]
            for k in stale_keys:
                del self.local_to_global[k]

            if track.hit_streak >= self.min_hits:
                self.lost_tracks[gid] = track
            else:
                self.stats_counters["tentative_filtered"] += 1
                removed.append(gid)

        # Lost -> Removed
        to_remove = [
            gid for gid, t in self.lost_tracks.items()
            if (now_ts - t.last_seen) > self.lost_ttl_seconds
        ]
        for gid in to_remove:
            del self.lost_tracks[gid]
            removed.append(gid)

        return removed


class AsyncFusionService:
    """异步多摄像头融合服务（固定时间窗聚合 + 定时驱动）"""

    def __init__(
        self,
        fusion_interval: float = 0.1,
        fusion_core: Optional[AsyncFusionCore] = None,
        on_result=None,
        clock_domain: str = "unix",
    ):
        if clock_domain not in ("monotonic", "unix"):
            raise ValueError(f"不支持的 clock_domain: {clock_domain!r}")
        self.logger = get_logger("async_fusion_service")
        self.fusion_core = fusion_core or AsyncFusionCore()
        self.fusion_interval = float(fusion_interval)
        self.on_result = on_result
        self.clock_domain = clock_domain

        self.observation_buffer: List[AsyncCameraObservation] = []
        self.buffer_lock = asyncio.Lock()

        self.running = False
        self.fusion_task: Optional[asyncio.Task] = None

        self.stats = {
            "total_observations": 0,
            "total_fusions": 0,
            "avg_fusion_time_ms": 0.0,
            "active_tracks": 0,
            "fusion_fps": 0.0,
        }
        self.fusion_times: List[float] = []
        self.last_stats_time = time.time()

    async def add_observation(self, observation: AsyncCameraObservation) -> None:
        async with self.buffer_lock:
            self.observation_buffer.append(observation)
            self.stats["total_observations"] += 1

    async def add_observations(self, observations: List[AsyncCameraObservation]) -> None:
        if not observations:
            return
        async with self.buffer_lock:
            self.observation_buffer.extend(observations)
            self.stats["total_observations"] += len(observations)

    async def start(self) -> None:
        if self.running:
            return
        self.running = True
        self.fusion_task = asyncio.create_task(self._fusion_loop(), name="fusion_loop")
        self.logger.info(f"异步融合服务已启动，聚合间隔: {self.fusion_interval}s")

    async def stop(self) -> None:
        self.running = False
        if self.fusion_task:
            self.fusion_task.cancel()
            try:
                await self.fusion_task
            except asyncio.CancelledError:
                pass
        self.logger.info("异步融合服务已停止")

    async def _fusion_loop(self) -> None:
        try:
            while self.running:
                t0 = time.time()
                async with self.buffer_lock:
                    observations = self.observation_buffer.copy()
                    self.observation_buffer.clear()

                loop_ts = time.monotonic() if self.clock_domain == "monotonic" else time.time()
                fusion_result = await self.fusion_core.process_observations(
                    observations, frame_time=loop_ts
                )

                fusion_ms = (time.time() - t0) * 1000.0
                self.fusion_times.append(fusion_ms)
                if len(self.fusion_times) > 100:
                    self.fusion_times.pop(0)

                self.stats["total_fusions"] += 1
                self.stats["active_tracks"] = len(fusion_result.global_tracks)
                self.stats["avg_fusion_time_ms"] = sum(self.fusion_times) / len(self.fusion_times)

                now = time.time()
                if now - self.last_stats_time >= 1.0:
                    self.stats["fusion_fps"] = self.stats["total_fusions"] / (now - self.last_stats_time)
                    self.last_stats_time = now

                await self._handle_fusion_result(fusion_result)

                elapsed = time.time() - t0
                await asyncio.sleep(max(0.005, self.fusion_interval - elapsed))

        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.logger.error(f"融合循环异常: {e}", exc_info=True)

    async def _handle_fusion_result(self, result: AsyncFusionResult) -> None:
        if self.on_result is not None:
            res = self.on_result(result)
            if asyncio.iscoroutine(res):
                await res

    async def get_current_tracks(self) -> List[AsyncFusedTrack]:
        return [
            t for t in self.fusion_core.global_tracks.values()
            if t.hit_streak >= self.fusion_core.min_hits
        ]

    async def get_stats(self) -> Dict[str, Any]:
        return self.stats.copy()

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.stop()


async def create_async_fusion_service(
    fusion_interval: float = 0.1,
    clock_domain: str = "unix",
) -> AsyncFusionService:
    service = AsyncFusionService(fusion_interval=fusion_interval, clock_domain=clock_domain)
    await service.start()
    return service
