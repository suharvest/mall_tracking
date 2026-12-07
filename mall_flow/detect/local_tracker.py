"""硬件无关的轻量级 ByteTrack 风格局部跟踪器（零 torch / ultralytics 依赖）。

读取 configs/bytetrack_custom.yaml 参数，吃 List[DetectionBox]，
产出与 YOLODetector.extract_tracks() 单条结构一致的跟踪结果。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from ..backends.base import DetectionBox


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    return (inter / np.maximum(area_a + area_b - inter, 1e-9)).astype(np.float32)


@dataclass
class _STrack:
    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    velocity: np.ndarray  # [vx, vy]
    score: float
    last_frame: int
    activated: bool = True
    lost_frames: int = 0
    last_obs_center: Optional[np.ndarray] = None
    last_obs_frame: int = 0

    def __post_init__(self) -> None:
        if self.last_obs_frame <= 0:
            self.last_obs_frame = self.last_frame
        if self.last_obs_center is None:
            self.last_obs_center = np.array(
                [0.5 * (self.bbox[0] + self.bbox[2]), 0.5 * (self.bbox[1] + self.bbox[3])],
                dtype=np.float32,
            )

    def predict(self) -> np.ndarray:
        if self.lost_frames > 0:
            # 轻微衰减速度避免长时间遮挡飞出画面
            self.velocity *= 0.85
        pred = self.bbox.copy()
        pred[0] += self.velocity[0]
        pred[1] += self.velocity[1]
        pred[2] += self.velocity[0]
        pred[3] += self.velocity[1]
        self.bbox = pred
        return pred

    def update(self, new_bbox: np.ndarray, score: float, frame_id: int) -> None:
        prev_cx = float(self.last_obs_center[0])
        prev_cy = float(self.last_obs_center[1])
        new_cx = 0.5 * (new_bbox[0] + new_bbox[2])
        new_cy = 0.5 * (new_bbox[1] + new_bbox[3])
        dt_frames = max(1, frame_id - self.last_obs_frame)
        inst_v = np.array([(new_cx - prev_cx) / dt_frames, (new_cy - prev_cy) / dt_frames], dtype=np.float32)
        self.velocity = 0.6 * self.velocity + 0.4 * inst_v
        self.last_obs_center = np.array([new_cx, new_cy], dtype=np.float32)
        self.last_obs_frame = frame_id
        self.bbox = new_bbox.astype(np.float32)
        self.score = float(score)
        self.last_frame = frame_id
        self.lost_frames = 0
        self.activated = True


class LocalTracker:
    """每个摄像头独立的纯 NumPy/SciPy ByteTrack 两阶段局部跟踪器"""

    def __init__(self, config_path: Optional[str] = None):
        cfg = self._load_config(config_path)
        self.track_high_thresh = self._validate_prob(cfg.get("track_high_thresh", 0.25), "track_high_thresh")
        self.track_low_thresh = self._validate_prob(cfg.get("track_low_thresh", 0.05), "track_low_thresh")
        self.new_track_thresh = self._validate_prob(cfg.get("new_track_thresh", 0.25), "new_track_thresh")
        if self.track_low_thresh > self.track_high_thresh:
            raise ValueError(
                f"track_low_thresh ({self.track_low_thresh}) 不得大于 track_high_thresh ({self.track_high_thresh})"
            )
        raw_buf = cfg.get("track_buffer", 30)
        if isinstance(raw_buf, bool) or not isinstance(raw_buf, int) or raw_buf < 0:
            raise ValueError(f"track_buffer 必须为非负整数，实际: {raw_buf!r}")
        self.track_buffer = raw_buf
        self.match_thresh = self._validate_prob(cfg.get("match_thresh", 0.8), "match_thresh")
        raw_fuse = cfg.get("fuse_score", True)
        if not isinstance(raw_fuse, bool):
            raise ValueError(f"fuse_score 必须为布尔值，实际: {raw_fuse!r}")
        self.fuse_score = raw_fuse

        self._frame_id = 0
        self._next_id = 1
        self._tracks: List[_STrack] = []

    @staticmethod
    def _validate_prob(val: Any, name: str) -> float:
        if isinstance(val, bool):
            raise ValueError(f"{name} 必须为有限浮点数，实际: {val!r}")
        f = float(val)
        if not np.isfinite(f) or f < 0.0 or f > 1.0:
            raise ValueError(f"{name} 必须在 [0.0, 1.0] 有限范围内，实际: {val!r}")
        return f

    @staticmethod
    def _load_config(config_path: Optional[str]) -> Dict[str, Any]:
        if config_path is None:
            repo_root = Path(__file__).resolve().parents[2]
            default_cfg = repo_root / "configs" / "bytetrack_custom.yaml"
            if default_cfg.exists():
                config_path = str(default_cfg)
            else:
                return {}
        cfg_file = Path(config_path)
        if not cfg_file.is_file():
            raise FileNotFoundError(f"LocalTracker 配置文件不存在: {config_path}")
        with open(cfg_file, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def _associate(
        self,
        tracks: List[_STrack],
        dets_boxes: np.ndarray,
        dets_scores: np.ndarray,
        iou_gate: float,
        use_fuse_score: bool = False,
    ):
        if not tracks or len(dets_boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(dets_boxes)))

        trk_boxes = np.stack([t.bbox for t in tracks], axis=0)
        ious = _iou_matrix(trk_boxes, dets_boxes)
        if use_fuse_score:
            ious = ious * dets_scores[None, :]
        min_sim = max(0.05, 1.0 - iou_gate)
        # 在分配前截断低于阈值的边，避免低分边在 Hungarian 中挤掉有效匹配
        cost = np.where(ious >= min_sim, 1.0 - ious, 1e6)
        ri, ci = linear_sum_assignment(cost)

        matched, unmatched_trk, unmatched_det = [], set(range(len(tracks))), set(range(len(dets_boxes)))
        for r, c in zip(ri, ci):
            if ious[r, c] >= min_sim:
                matched.append((r, c))
                unmatched_trk.discard(r)
                unmatched_det.discard(c)
        return matched, sorted(unmatched_trk), sorted(unmatched_det)

    def update(self, detections: List[DetectionBox], timestamp: float) -> List[Dict[str, Any]]:
        """执行单帧预测 + 高分/低分两阶段关联，返回局部轨迹列表"""
        self._frame_id += 1
        for trk in self._tracks:
            trk.predict()

        high_boxes, high_scores = [], []
        low_boxes, low_scores = [], []
        for d in detections:
            if d.score >= self.track_high_thresh:
                high_boxes.append([d.x1, d.y1, d.x2, d.y2])
                high_scores.append(d.score)
            elif d.score >= self.track_low_thresh:
                low_boxes.append([d.x1, d.y1, d.x2, d.y2])
                low_scores.append(d.score)

        hb = np.array(high_boxes, dtype=np.float32).reshape(-1, 4)
        hs = np.array(high_scores, dtype=np.float32)
        lb = np.array(low_boxes, dtype=np.float32).reshape(-1, 4)
        ls = np.array(low_scores, dtype=np.float32)

        # 第一阶段：高分框匹配所有活跃/近期丢失轨迹（仅高分阶段应用 fuse_score）
        matched1, unm_trk_idx, unm_high_idx = self._associate(
            self._tracks, hb, hs, self.match_thresh, use_fuse_score=self.fuse_score
        )
        for r, c in matched1:
            self._tracks[r].update(hb[c], float(hs[c]), self._frame_id)

        # 第二阶段：仅对上一帧仍活跃的未匹配轨迹用低分框延续（丢失轨迹仅在高分阶段恢复，避免抢占活跃轨迹）
        active_unm_idx = [i for i in unm_trk_idx if self._tracks[i].lost_frames == 0]
        rem_tracks = [self._tracks[i] for i in active_unm_idx]
        matched2, _, _ = self._associate(
            rem_tracks, lb, ls, min(0.5, self.match_thresh), use_fuse_score=False
        )
        for r_rel, c in matched2:
            rem_tracks[r_rel].update(lb[c], float(ls[c]), self._frame_id)

        matched_global_indices = {r for r, _ in matched1} | {active_unm_idx[r_rel] for r_rel, _ in matched2}
        for i, trk in enumerate(self._tracks):
            if i not in matched_global_indices:
                trk.lost_frames += 1

        # 清理超出 track_buffer 的过期轨迹
        self._tracks = [t for t in self._tracks if t.lost_frames <= self.track_buffer]

        # 未匹配的高分框达到 new_track_thresh 时初始化新轨迹
        for c in unm_high_idx:
            if float(hs[c]) >= self.new_track_thresh:
                self._tracks.append(
                    _STrack(
                        track_id=self._next_id,
                        bbox=hb[c].copy(),
                        velocity=np.zeros(2, dtype=np.float32),
                        score=float(hs[c]),
                        last_frame=self._frame_id,
                    )
                )
                self._next_id += 1

        return [
            {
                "local_track_id": t.track_id,
                "bbox": tuple(map(float, t.bbox)),
                "confidence": float(t.score),
                "timestamp": float(timestamp),
            }
            for t in self._tracks
            if t.last_frame == self._frame_id
        ]
