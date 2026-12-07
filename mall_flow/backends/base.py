"""多平台视觉推理后端公共基座：无厂商SDK/Torch依赖。

提供统一契约 (DetectionBox / DetectorBackend / ReIDBackend)、
整数对齐 Letterbox 正反变换、共享 NMS 与特征向量清洗。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Protocol, Tuple

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class DetectionBox:
    """原图像素坐标系下的统一检测框"""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int = 0


@dataclass(frozen=True, slots=True)
class LetterboxInfo:
    """精确整数对齐的 Letterbox 几何信息（保证奇偶填充零偏差反算）"""

    src_w: int
    src_h: int
    model_w: int
    model_h: int
    scale: float
    left: int
    top: int


def letterbox_rgb(
    frame_bgr: np.ndarray,
    model_w: int = 640,
    model_h: int = 640,
    pad_value: int = 114,
) -> Tuple[np.ndarray, LetterboxInfo]:
    """将 BGR 原图按等比例缩放并居中填充为 RGB (model_h, model_w, 3) uint8"""
    src_h, src_w = frame_bgr.shape[:2]
    scale = min(model_w / float(src_w), model_h / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    pad_w = model_w - new_w
    pad_h = model_h - new_h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top

    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    padded = cv2.copyMakeBorder(
        rgb, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value),
    )
    info = LetterboxInfo(
        src_w=src_w, src_h=src_h,
        model_w=model_w, model_h=model_h,
        scale=scale, left=left, top=top,
    )
    return np.ascontiguousarray(padded, dtype=np.uint8), info


def unletterbox_xyxy(boxes_model: np.ndarray, info: LetterboxInfo) -> np.ndarray:
    """将模型画布坐标 [N, 4] (x1, y1, x2, y2) 反算回原图像素坐标并裁剪"""
    if boxes_model.size == 0:
        return boxes_model.reshape(0, 4).astype(np.float32)
    out = boxes_model.astype(np.float32).copy()
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - info.left) / info.scale, 0.0, float(info.src_w))
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - info.top) / info.scale, 0.0, float(info.src_h))
    return out


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> List[int]:
    """共享贪心 NMS，过滤非有限/退化框并按置信度降序返回原始索引"""
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    valid_mask = (
        np.isfinite(scores)
        & np.all(np.isfinite(boxes), axis=1)
        & (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
    )
    valid_idx = np.flatnonzero(valid_mask)
    if valid_idx.size == 0:
        return []

    vboxes = boxes[valid_idx]
    vscores = scores[valid_idx]
    order = vscores.argsort()[::-1]
    keep: List[int] = []
    areas = (vboxes[:, 2] - vboxes[:, 0]) * (vboxes[:, 3] - vboxes[:, 1])
    while order.size:
        i = int(order[0])
        keep.append(int(valid_idx[i]))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(vboxes[i, 0], vboxes[rest, 0])
        yy1 = np.maximum(vboxes[i, 1], vboxes[rest, 1])
        xx2 = np.minimum(vboxes[i, 2], vboxes[rest, 2])
        yy2 = np.minimum(vboxes[i, 3], vboxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


def finalize_detections(
    boxes_model: np.ndarray,
    scores: np.ndarray,
    info: LetterboxInfo,
    nms_thresh: float = 0.45,
    class_id: int = 0,
) -> List[DetectionBox]:
    """统一后处理：先反算裁剪到原图并剔除纯 padding 零面积框，再执行共享 NMS"""
    if len(boxes_model) == 0:
        return []
    boxes_arr = np.asarray(boxes_model, dtype=np.float32)
    scores_arr = np.asarray(scores, dtype=np.float32)
    finite_mask = np.isfinite(scores_arr) & np.all(np.isfinite(boxes_arr), axis=1)
    if not np.any(finite_mask):
        return []
    boxes_arr = boxes_arr[finite_mask]
    scores_arr = scores_arr[finite_mask]

    orig_boxes = unletterbox_xyxy(boxes_arr, info)
    vis_mask = (orig_boxes[:, 2] > orig_boxes[:, 0]) & (orig_boxes[:, 3] > orig_boxes[:, 1])
    if not np.any(vis_mask):
        return []
    orig_vis = orig_boxes[vis_mask]
    scores_vis = scores_arr[vis_mask]

    keep = nms_xyxy(orig_vis, scores_vis, iou_threshold=nms_thresh)
    return [
        DetectionBox(
            x1=float(orig_vis[idx, 0]),
            y1=float(orig_vis[idx, 1]),
            x2=float(orig_vis[idx, 2]),
            y2=float(orig_vis[idx, 3]),
            score=float(scores_vis[idx]),
            class_id=class_id,
        )
        for idx in keep
    ]


def sanitize_embedding(
    feat: Optional[np.ndarray],
    expected_dim: Optional[int] = None,
) -> Optional[np.ndarray]:
    """校验并 L2 归一化特征向量（float64 计算范数防 float32 溢出）；异常时返回 None"""
    if feat is None:
        return None
    arr = np.asarray(feat, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    if expected_dim is not None and arr.shape[0] != expected_dim:
        return None
    arr64 = arr.astype(np.float64)
    norm = float(np.linalg.norm(arr64))
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    out = (arr64 / norm).astype(np.float32)
    if not np.all(np.isfinite(out)):
        return None
    return out


class DetectorBackend(Protocol):
    """硬件后端检测协议：仅负责单帧推理并输出原图坐标系 DetectionBox"""

    def detect(
        self, frame_bgr: np.ndarray, conf_thresh: Optional[float] = None
    ) -> List[DetectionBox]: ...

    def close(self) -> None: ...


class ReIDBackend(Protocol):
    """硬件后端 Re-ID 协议：按索引一一对应返回 L2 归一化特征或 None"""

    def extract_feature(self, crop_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]: ...

    def extract_batch(self, crops_bgr: List[Optional[np.ndarray]]) -> List[Optional[np.ndarray]]: ...

    def close(self) -> None: ...
