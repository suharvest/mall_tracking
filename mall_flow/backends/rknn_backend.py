"""Rockchip RK3588/RK3576 RKNN Lite 推理后端（零 torch / ultralytics 依赖）"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .base import (
    DetectionBox,
    LetterboxInfo,
    decode_yolox,
    finalize_detections,
    letterbox_bgr,
    letterbox_rgb,
    sanitize_embedding,
)

_PROJ = np.arange(16, dtype=np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _softmax(x: np.ndarray, axis: int = 1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def _to_nchw(output: np.ndarray) -> np.ndarray:
    a = np.asarray(output)
    if a.dtype != np.float32:
        raise ValueError(f"RKNN 检测输出必须为反量化 float32，实际 dtype={a.dtype}")
    if a.ndim == 3:
        a = a[None]
    channels = (1, 51, 64)
    if a.ndim == 4 and a.shape[1] not in channels and a.shape[-1] in channels:
        a = a.transpose(0, 3, 1, 2)
    return a


def decode_rknn_dfl(
    outputs: List[np.ndarray],
    info: LetterboxInfo,
    conf_thresh: float = 0.25,
    nms_thresh: float = 0.45,
) -> List[DetectionBox]:
    """解码 YOLO11n/v8 raw DFL head（rknnlite 默认返回反量化 float32 logits + DFL 分布）"""
    outs = [_to_nchw(x) for x in outputs]
    cls_maps, box_maps = [], []
    for x in outs:
        if x.ndim != 4 or x.shape[0] != 1:
            raise ValueError(f"非预期的 RKNN 张量维度（期望 batch=1 4D）: {x.shape}")
        if x.shape[1] == 1:
            cls_maps.append(x)
        elif x.shape[1] == 64:
            box_maps.append(x)
        else:
            raise ValueError(f"非预期的 RKNN DFL 通道数: {x.shape}")

    if len(cls_maps) != 3 or len(box_maps) != 3:
        raise ValueError(f"期望 3 个 stride (8/16/32) 的 RKNN DFL 输出头，实际 cls={len(cls_maps)}, box={len(box_maps)}")

    cls_by_hw = {(x.shape[2], x.shape[3]): x for x in cls_maps}
    box_by_hw = {(x.shape[2], x.shape[3]): x for x in box_maps}
    if set(cls_by_hw.keys()) != set(box_by_hw.keys()):
        raise ValueError(f"RKNN cls/box 空间尺寸不匹配: {set(cls_by_hw.keys())} vs {set(box_by_hw.keys())}")

    seen_strides = set()
    boxes_list, scores_list = [], []
    for (h, w), bd in sorted(box_by_hw.items(), key=lambda kv: -kv[0][1]):
        cl = cls_by_hw[(h, w)]
        stride = info.model_h // h
        if stride not in (8, 16, 32) or info.model_h != h * stride or info.model_w != w * stride:
            raise ValueError(f"非预期的 RKNN 特征图步长: shape={(h, w)}, model={(info.model_h, info.model_w)}")
        seen_strides.add(stride)
        n = h * w
        raw_score = cl.reshape(-1, n).max(0).astype(np.float32)
        finite_mask = np.isfinite(raw_score)
        score = np.where(finite_mask, _sigmoid(np.where(finite_mask, raw_score, -60.0)), -1.0)

        sel = np.flatnonzero(finite_mask & (score >= conf_thresh))
        if not sel.size:
            continue

        gx = (sel % w).astype(np.float32)
        gy = (sel // w).astype(np.float32)
        dist = (_softmax(bd.reshape(4, 16, n)[:, :, sel], axis=1) * _PROJ[None, :, None]).sum(1)
        boxes_list.append(
            np.stack(
                (
                    (gx + 0.5 - dist[0]) * stride,
                    (gy + 0.5 - dist[1]) * stride,
                    (gx + 0.5 + dist[2]) * stride,
                    (gy + 0.5 + dist[3]) * stride,
                ),
                axis=1,
            )
        )
        scores_list.append(score[sel])

    if seen_strides != {8, 16, 32}:
        raise ValueError(f"RKNN 输出头缺少必需步长 {{8,16,32}}: 实际 {seen_strides}")

    if not boxes_list:
        return []

    boxes_model = np.concatenate(boxes_list, axis=0)
    scores = np.concatenate(scores_list, axis=0)
    return finalize_detections(boxes_model, scores, info, nms_thresh=nms_thresh, class_id=0)


def _restore_stdlib_log_levels() -> None:
    """Restore standard logging level names after rknn-toolkit-lite2 overwrites them (INFO->I)."""
    import logging

    for lvl_name, lvl_val in (
        ("CRITICAL", logging.CRITICAL),
        ("ERROR", logging.ERROR),
        ("WARNING", logging.WARNING),
        ("INFO", logging.INFO),
        ("DEBUG", logging.DEBUG),
        ("NOTSET", logging.NOTSET),
    ):
        logging.addLevelName(lvl_val, lvl_name)


def _init_rknn_runtime(model_path: str, core_mask=None):
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"RKNN 模型不存在: {model_path}")
    from rknnlite.api import RKNNLite

    rknn = RKNNLite(verbose=False)
    try:
        ret = rknn.load_rknn(model_path)
        if ret != 0:
            raise RuntimeError(f"load_rknn({model_path}) 失败: {ret}")
        kwargs = {"core_mask": core_mask} if core_mask is not None else {}
        ret = rknn.init_runtime(**kwargs)
        if ret != 0:
            raise RuntimeError(f"init_runtime({model_path}) 失败: {ret}")
        _restore_stdlib_log_levels()
        return rknn
    except Exception:
        _restore_stdlib_log_levels()
        try:
            rknn.release()
        except Exception:
            pass
        raise


class RKNNPersonDetector:
    """Rockchip RKNN 人员检测器（兼容单张量 YOLOX 与 6 张量 YOLO raw DFL head）"""

    def __init__(
        self,
        model_path: str,
        input_size: int = 640,
        confidence: float = 0.35,
        iou_threshold: float = 0.45,
        core_mask=None,
        detector_format: str = "auto",
    ):
        self.input_size = int(input_size)
        self.confidence = float(confidence)
        self.iou_threshold = float(iou_threshold)
        fmt = (detector_format or "auto").strip().lower()
        if fmt not in ("auto", "yolo_dfl", "yolox"):
            raise ValueError(f"不支持的 RKNN detector_format={detector_format!r}（仅支持 auto|yolo_dfl|yolox）")
        self._closed = False
        self.resolved_format = "yolo_dfl"
        self.rknn = _init_rknn_runtime(model_path, core_mask=core_mask)
        try:
            probe_out = self.rknn.inference(
                inputs=[np.zeros((1, self.input_size, self.input_size, 3), dtype=np.uint8)]
            )
            probe_info = LetterboxInfo(
                self.input_size, self.input_size, self.input_size, self.input_size, 1.0, 0, 0
            )
            use_yolox = fmt == "yolox" or (fmt == "auto" and probe_out and len(probe_out) == 1)
            if use_yolox:
                if not probe_out or len(probe_out) != 1:
                    raise ValueError(f"RKNN YOLOX 期望 1 个输出张量，实际 {0 if not probe_out else len(probe_out)}")
                out_arr = np.asarray(probe_out[0])
                if out_arr.dtype != np.float32:
                    raise ValueError(f"RKNN YOLOX 检测输出必须为反量化 float32，实际 dtype={out_arr.dtype}")
                decode_yolox(out_arr, probe_info, conf_thresh=0.99, nms_thresh=self.iou_threshold, class_id=0)
                self.resolved_format = "yolox"
            else:
                decode_rknn_dfl(probe_out, probe_info, conf_thresh=0.99, nms_thresh=self.iou_threshold)
                self.resolved_format = "yolo_dfl"
        except Exception:
            self.close()
            raise

    def detect(
        self, frame_bgr: np.ndarray, conf_thresh: Optional[float] = None
    ) -> List[DetectionBox]:
        if self._closed:
            raise RuntimeError("RKNNPersonDetector 已关闭")
        conf = self.confidence if conf_thresh is None else float(conf_thresh)
        if self.resolved_format == "yolox":
            padded_bgr, info = letterbox_bgr(
                frame_bgr, self.input_size, self.input_size, pad_value=114, top_left=True
            )
            outputs = self.rknn.inference(inputs=[padded_bgr[None]])
            out_arr = np.asarray(outputs[0])
            if out_arr.dtype != np.float32:
                raise ValueError(f"RKNN YOLOX 检测输出必须为反量化 float32，实际 dtype={out_arr.dtype}")
            return decode_yolox(out_arr, info, conf_thresh=conf, nms_thresh=self.iou_threshold, class_id=0)

        padded_rgb, info = letterbox_rgb(frame_bgr, self.input_size, self.input_size)
        outputs = self.rknn.inference(inputs=[padded_rgb[None]])
        return decode_rknn_dfl(outputs, info, conf_thresh=conf, nms_thresh=self.iou_threshold)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self.rknn is not None:
                try:
                    self.rknn.release()
                except Exception:
                    pass
                self.rknn = None


class RKNNReIDExtractor:
    """Rockchip RKNN Re-ID 特征提取器（输入 NHWC uint8，支持 rgb_uint8 / bgr_uint8）"""

    def __init__(
        self,
        model_path: str,
        input_hw: Tuple[int, int] = (256, 128),
        expected_dim: int = 512,
        core_mask=None,
        preprocess_mode: str = "rgb_uint8",
    ):
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.expected_dim = int(expected_dim)
        mode = (preprocess_mode or "rgb_uint8").strip().lower()
        if mode not in ("rgb_uint8", "bgr_uint8"):
            raise ValueError(f"不支持的 RKNN Re-ID preprocess_mode={preprocess_mode!r}")
        self.preprocess_mode = mode
        self._closed = False
        self.rknn = _init_rknn_runtime(model_path, core_mask=core_mask)
        try:
            probe_out = self.rknn.inference(
                inputs=[np.zeros((1, self.input_hw[0], self.input_hw[1], 3), dtype=np.uint8)]
            )
            self._validate_reid_outputs(probe_out)
        except Exception:
            self.close()
            raise

    def _validate_reid_outputs(self, outputs) -> np.ndarray:
        if not outputs or len(outputs) != 1:
            raise ValueError(f"期望 1 个 RKNN Re-ID 输出张量，实际 {0 if not outputs else len(outputs)}")
        out_arr = np.asarray(outputs[0])
        if out_arr.dtype != np.float32:
            raise ValueError(f"RKNN Re-ID 输出必须为反量化 float32，实际 dtype={out_arr.dtype}")
        if out_arr.shape != (1, self.expected_dim):
            raise ValueError(f"非预期的 RKNN Re-ID 输出维度: {out_arr.shape}, 期望 (1, {self.expected_dim})")
        return out_arr

    def extract_feature(self, crop_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if self._closed or crop_bgr is None or getattr(crop_bgr, "size", 0) == 0 or crop_bgr.shape[0] < 8 or crop_bgr.shape[1] < 8:
            return None
        h, w = self.input_hw
        resized = cv2.resize(crop_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        if self.preprocess_mode == "bgr_uint8":
            inp = np.ascontiguousarray(resized[None], dtype=np.uint8)
        else:
            inp = np.ascontiguousarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)[None], dtype=np.uint8)
        outputs = self.rknn.inference(inputs=[inp])
        out_arr = self._validate_reid_outputs(outputs)
        return sanitize_embedding(out_arr, expected_dim=self.expected_dim)

    def extract_batch(self, crops_bgr: List[Optional[np.ndarray]]) -> List[Optional[np.ndarray]]:
        return [self.extract_feature(c) for c in crops_bgr]

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self.rknn is not None:
                try:
                    self.rknn.release()
                except Exception:
                    pass
                self.rknn = None
