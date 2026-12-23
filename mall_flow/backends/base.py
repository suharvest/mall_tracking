"""多平台视觉推理后端公共基座：无厂商SDK/Torch依赖。

提供统一契约 (DetectionBox / DetectorBackend / ReIDBackend)、
整数对齐 Letterbox 正反变换、共享 NMS 与特征向量清洗。
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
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


def letterbox_bgr(
    frame_bgr: np.ndarray,
    model_w: int = 640,
    model_h: int = 640,
    pad_value: int = 114,
    top_left: bool = True,
) -> Tuple[np.ndarray, LetterboxInfo]:
    """将 BGR 原图按等比例缩放并填充为 BGR (model_h, model_w, 3) uint8（匹配 YOLOX 契约）"""
    src_h, src_w = frame_bgr.shape[:2]
    scale = min(model_w / float(src_w), model_h / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    pad_w = model_w - new_w
    pad_h = model_h - new_h
    if top_left:
        left, right, top, bottom = 0, pad_w, 0, pad_h
    else:
        left = pad_w // 2
        right = pad_w - left
        top = pad_h // 2
        bottom = pad_h - top

    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value),
    )
    info = LetterboxInfo(
        src_w=src_w, src_h=src_h,
        model_w=model_w, model_h=model_h,
        scale=scale, left=left, top=top,
    )
    return np.ascontiguousarray(padded, dtype=np.uint8), info


@lru_cache(maxsize=16)
def _yolox_grids_and_strides(
    model_h: int,
    model_w: int,
    strides: Tuple[int, ...] = (8, 16, 32),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """生成并缓存 YOLOX 多尺度网格坐标与步长向量"""
    gx_list, gy_list, st_list = [], [], []
    for stride in strides:
        if model_h % stride != 0 or model_w % stride != 0:
            raise ValueError(
                f"YOLOX 输入尺寸 {(model_h, model_w)} 不能被步长 {stride} 整除"
            )
        gh, gw = model_h // stride, model_w // stride
        xv, yv = np.meshgrid(np.arange(gw, dtype=np.float32), np.arange(gh, dtype=np.float32))
        gx_list.append(xv.reshape(-1))
        gy_list.append(yv.reshape(-1))
        st_list.append(np.full(gh * gw, float(stride), dtype=np.float32))
    return (
        np.concatenate(gx_list, axis=0),
        np.concatenate(gy_list, axis=0),
        np.concatenate(st_list, axis=0),
    )


def expected_yolox_anchors(
    model_h: int,
    model_w: int,
    strides: Tuple[int, ...] = (8, 16, 32),
) -> int:
    """计算给定输入分辨率与步长集合对应的 YOLOX 预测框总数（如 640->8400, 416->3549）"""
    total = 0
    for stride in strides:
        if model_h % stride != 0 or model_w % stride != 0:
            raise ValueError(f"YOLOX 输入尺寸 {(model_h, model_w)} 不能被步长 {stride} 整除")
        total += (model_h // stride) * (model_w // stride)
    return total


def decode_yolox(
    output: np.ndarray,
    info: LetterboxInfo,
    conf_thresh: float = 0.25,
    nms_thresh: float = 0.45,
    class_id: int = 0,
    strides: Tuple[int, ...] = (8, 16, 32),
    decoded_in_inference: bool = False,
) -> List[DetectionBox]:
    """解码 YOLOX [1, N, 5+num_classes] 输出头（默认 decode_in_inference=False，COCO person=0）"""
    arr = np.asarray(output, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 1:
        raise ValueError(f"非预期的 YOLOX 输出维度（期望 [1, N, C]）: {np.shape(output)}")
    n_anchors, channels = int(arr.shape[1]), int(arr.shape[2])
    expected_n = expected_yolox_anchors(info.model_h, info.model_w, strides=strides)
    if n_anchors != expected_n:
        raise ValueError(
            f"非预期的 YOLOX 锚点数量: 实际 {n_anchors}, 期望 {expected_n} "
            f"(model={(info.model_h, info.model_w)}, strides={strides})"
        )
    if channels < 6 or (5 + class_id) >= channels:
        raise ValueError(f"非预期的 YOLOX 通道数: {channels} (class_id={class_id})")

    raw = arr[0]
    scores = raw[:, 4] * raw[:, 5 + class_id]
    mask = np.isfinite(scores) & (scores >= conf_thresh)
    if not np.any(mask):
        return []

    kept = raw[mask]
    kept_scores = scores[mask]
    if decoded_in_inference:
        cx, cy, w, h = kept[:, 0], kept[:, 1], kept[:, 2], kept[:, 3]
    else:
        gx, gy, st = _yolox_grids_and_strides(info.model_h, info.model_w, strides=strides)
        gx_m, gy_m, st_m = gx[mask], gy[mask], st[mask]
        cx = (kept[:, 0] + gx_m) * st_m
        cy = (kept[:, 1] + gy_m) * st_m
        w = np.exp(np.clip(kept[:, 2], -20.0, 20.0)) * st_m
        h = np.exp(np.clip(kept[:, 3], -20.0, 20.0)) * st_m

    boxes_model = np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=1)
    return finalize_detections(boxes_model, kept_scores, info, nms_thresh=nms_thresh, class_id=class_id)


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


class HistogramReIDExtractor:
    """零外部权重、MIT 许可的空间分条 HSV+Lab 颜色直方图外观提取器（合规无权重回退方案）"""

    def __init__(self, expected_dim: int = 256, stripes: int = 4):
        if stripes <= 0 or expected_dim not in (256, 512):
            raise ValueError(f"HistogramReIDExtractor 仅支持 expected_dim in (256, 512) 且 stripes>0, 实际 dim={expected_dim}, stripes={stripes}")
        if expected_dim % stripes != 0:
            raise ValueError(f"expected_dim ({expected_dim}) 必须能被 stripes ({stripes}) 整除")
        self.expected_dim = int(expected_dim)
        self.stripes = int(stripes)
        self._closed = False

    def extract_feature(self, crop_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if self._closed or crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
            return None
        if crop_bgr.ndim != 3 or crop_bgr.shape[2] != 3 or crop_bgr.shape[0] < 8 or crop_bgr.shape[1] < 8:
            return None

        resized = cv2.resize(crop_bgr, (64, 128), interpolation=cv2.INTER_LINEAR)
        # 裁去左右各 15% 背景边缘，聚焦人体躯干与下装外观
        inner = resized[:, 10:54, :]
        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB)

        per_stripe = self.expected_dim // self.stripes
        # 将每条维度按比例分配给 H / S / a / b 四个光照鲁棒通道
        h_bins = per_stripe // 2
        s_bins = per_stripe // 4
        a_bins = per_stripe // 8
        b_bins = per_stripe - h_bins - s_bins - a_bins

        stripe_h = inner.shape[0] // self.stripes
        parts: List[np.ndarray] = []
        for idx in range(self.stripes):
            y0 = idx * stripe_h
            y1 = inner.shape[0] if idx == self.stripes - 1 else (idx + 1) * stripe_h
            sh = hsv[y0:y1]
            sl = lab[y0:y1]
            hist_h = cv2.calcHist([sh], [0], None, [h_bins], [0, 180]).reshape(-1)
            hist_s = cv2.calcHist([sh], [1], None, [s_bins], [0, 256]).reshape(-1)
            hist_a = cv2.calcHist([sl], [1], None, [a_bins], [0, 256]).reshape(-1)
            hist_b = cv2.calcHist([sl], [2], None, [b_bins], [0, 256]).reshape(-1)
            # 根号变换（Hellinger / RootSIFT 风格）抑制单一主色支配余弦相似度
            stripe_vec = np.sqrt(np.maximum(np.concatenate([hist_h, hist_s, hist_a, hist_b]), 0.0))
            parts.append(stripe_vec.astype(np.float32))

        feat = np.concatenate(parts, axis=0)
        return sanitize_embedding(feat, expected_dim=self.expected_dim)

    def extract_batch(self, crops_bgr: List[Optional[np.ndarray]]) -> List[Optional[np.ndarray]]:
        return [self.extract_feature(c) for c in crops_bgr]

    def close(self) -> None:
        self._closed = True


_IMAGENET_MEAN_CHW = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD_CHW = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class ONNXReIDExtractor:
    """ONNXRuntime CPU/CUDA Re-ID 特征提取器（支持 OpenVINO 0287 bgr_raw 与 imagenet_rgb）"""

    def __init__(
        self,
        model_path: str,
        input_hw: Tuple[int, int] = (256, 128),
        expected_dim: int = 256,
        preprocess_mode: str = "bgr_raw",
        providers: Optional[List[str]] = None,
    ):
        import onnxruntime as ort

        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.expected_dim = int(expected_dim)
        mode = (preprocess_mode or "bgr_raw").strip().lower()
        if mode not in ("bgr_raw", "imagenet_rgb"):
            raise ValueError(f"不支持的 ONNX Re-ID preprocess_mode={preprocess_mode!r}")
        self.preprocess_mode = mode
        self._closed = False
        self.session = ort.InferenceSession(
            str(model_path),
            providers=providers or ["CPUExecutionProvider"],
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(f"期望单输入单输出 ONNX Re-ID 模型，实际 in={len(inputs)} out={len(outputs)}")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        expected_in = [1, 3, self.input_hw[0], self.input_hw[1]]
        actual_in = list(inputs[0].shape)
        if actual_in != expected_in:
            raise ValueError(f"ONNX Re-ID 输入形状不匹配: 期望 {expected_in}, 实际 {actual_in}")
        actual_out = list(outputs[0].shape)
        if actual_out != [1, self.expected_dim]:
            raise ValueError(f"ONNX Re-ID 输出形状不匹配: 期望 [1, {self.expected_dim}], 实际 {actual_out}")

    def extract_feature(self, crop_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if self._closed or crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
            return None
        if crop_bgr.ndim != 3 or crop_bgr.shape[2] != 3 or crop_bgr.shape[0] < 8 or crop_bgr.shape[1] < 8:
            return None
        h, w = self.input_hw
        resized = cv2.resize(crop_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        if self.preprocess_mode == "bgr_raw":
            inp = np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype=np.float32)
        else:
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
            inp = np.ascontiguousarray((rgb[None] - _IMAGENET_MEAN_CHW) / _IMAGENET_STD_CHW, dtype=np.float32)
        out = self.session.run([self.output_name], {self.input_name: inp})[0]
        return sanitize_embedding(out, expected_dim=self.expected_dim)

    def extract_batch(self, crops_bgr: List[Optional[np.ndarray]]) -> List[Optional[np.ndarray]]:
        return [self.extract_feature(c) for c in crops_bgr]

    def close(self) -> None:
        self._closed = True
        self.session = None
