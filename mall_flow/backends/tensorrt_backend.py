"""NVIDIA Jetson TensorRT 直连推理后端（零 torch / ultralytics 依赖）"""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import cuda_rt
from .base import (
    DetectionBox,
    LetterboxInfo,
    decode_yolox,
    expected_yolox_anchors,
    finalize_detections,
    letterbox_bgr,
    letterbox_rgb,
    sanitize_embedding,
)

PERSON_CLASS = 0
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def read_plan(path: str) -> Tuple[bytes, Dict]:
    """剥离 Ultralytics .engine 的 4 字节小端长度 + JSON 元数据头，返回裸 TensorRT plan"""
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) > 5 and raw[4:5] == b"{":
        length = int.from_bytes(raw[:4], "little")
        if 0 < length <= len(raw) - 4:
            try:
                return raw[4 + length:], json.loads(raw[4:4 + length].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass
    return raw, {}


def _resolve_trt_yolo_axes(shape: Tuple[int, ...]) -> int:
    """严格校验文档声明的两种 raw head 布局 [1, 84, 8400] 与 [1, 8400, 84]，返回通道轴"""
    if shape == (1, 84, 8400):
        return 1
    if shape == (1, 8400, 84):
        return 2
    raise ValueError(f"非预期的 TRT YOLO 输出维度（仅支持 [1,84,8400] 或 [1,8400,84]）: {shape}")


def decode_trt_yolo(
    output: np.ndarray,
    info: LetterboxInfo,
    conf_thresh: float = 0.25,
    nms_thresh: float = 0.45,
) -> List[DetectionBox]:
    """解码 [1, 84, 8400] / [1, 8400, 84] 原始检测头，经共享后处理输出原图坐标"""
    arr = np.asarray(output, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"非预期的 TRT 检测头维度: {np.shape(output)}")
    chan_axis = _resolve_trt_yolo_axes(tuple(arr.shape))
    arr = arr[0] if chan_axis == 1 else arr[0].T

    scores = arr[4 + PERSON_CLASS]
    mask = np.isfinite(scores) & (scores >= conf_thresh)
    if not np.any(mask):
        return []

    cx, cy, w, h = arr[0, mask], arr[1, mask], arr[2, mask], arr[3, mask]
    kept_scores = scores[mask]
    boxes_model = np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=1)
    return finalize_detections(boxes_model, kept_scores, info, nms_thresh=nms_thresh, class_id=PERSON_CLASS)


class _TRTEngineRunner:
    """单输入单输出 TensorRT plan 执行器（使用独立 non-blocking stream，异常安全释放）"""

    def __init__(self, engine_path: str, expected_in_shape: Optional[Tuple[int, ...]] = None, output_validator=None):
        if not Path(engine_path).is_file():
            raise FileNotFoundError(f"TensorRT engine 不存在: {engine_path}")
        import tensorrt as trt

        self._closed = False
        self.engine = None
        self.context = None
        self.stream = None
        self.d_in = None
        self.d_out = None
        self.h_in = None
        self.h_out = None

        try:
            cuda_rt.ensure_cuda()
            plan_bytes, _ = read_plan(engine_path)
            logger = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(logger)
            self.engine = runtime.deserialize_cuda_engine(plan_bytes)
            if self.engine is None:
                raise RuntimeError(f"反序列化 TensorRT engine 失败: {engine_path}")
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError(f"创建 TensorRT execution context 失败: {engine_path}")

            if self.engine.num_io_tensors != 2:
                raise ValueError(f"期望 2 个 I/O 张量，实际 {self.engine.num_io_tensors}: {engine_path}")

            in_names, out_names = [], []
            for i in range(2):
                name = self.engine.get_tensor_name(i)
                mode = self.engine.get_tensor_mode(name)
                if mode == trt.TensorIOMode.INPUT:
                    in_names.append(name)
                elif mode == trt.TensorIOMode.OUTPUT:
                    out_names.append(name)
            if len(in_names) != 1 or len(out_names) != 1:
                raise ValueError(f"期望 1 INPUT + 1 OUTPUT，实际 {in_names} / {out_names}")

            self.in_name, self.out_name = in_names[0], out_names[0]
            self.in_shape = tuple(int(d) for d in self.engine.get_tensor_shape(self.in_name))
            self.out_shape = tuple(int(d) for d in self.engine.get_tensor_shape(self.out_name))
            if any(d <= 0 for d in self.in_shape) or any(d <= 0 for d in self.out_shape):
                raise ValueError(f"不支持动态或非正张量维度: in={self.in_shape}, out={self.out_shape}")
            if self.engine.get_tensor_dtype(self.in_name) != trt.float32 or self.engine.get_tensor_dtype(self.out_name) != trt.float32:
                raise ValueError("仅支持 float32 TensorRT I/O 张量")
            for tname in (self.in_name, self.out_name):
                if hasattr(self.engine, "get_tensor_location") and hasattr(trt, "TensorLocation"):
                    if self.engine.get_tensor_location(tname) != trt.TensorLocation.DEVICE:
                        raise ValueError(f"TensorRT 张量 {tname} 必须位于 DEVICE")
                if hasattr(self.engine, "get_tensor_format") and hasattr(trt, "TensorFormat"):
                    if self.engine.get_tensor_format(tname) != trt.TensorFormat.LINEAR:
                        raise ValueError(f"TensorRT 张量 {tname} 必须为 LINEAR 布局")
                if hasattr(self.engine, "get_tensor_vectorized_dim"):
                    if self.engine.get_tensor_vectorized_dim(tname) != -1:
                        raise ValueError(f"不支持向量化打包 TensorRT 张量: {tname}")
                if hasattr(self.engine, "get_tensor_bytes_per_component"):
                    if self.engine.get_tensor_bytes_per_component(tname) not in (-1, 4):
                        raise ValueError(f"TensorRT 张量 {tname} 组件字节数异常")
            if expected_in_shape is not None and self.in_shape != expected_in_shape:
                raise ValueError(f"TRT 输入维度不匹配: 期望 {expected_in_shape}, 实际 {self.in_shape}")
            if output_validator is not None:
                output_validator(self.out_shape)

            in_bytes = int(np.prod(self.in_shape)) * 4
            out_bytes = int(np.prod(self.out_shape)) * 4
            self.stream = cuda_rt.stream_create()
            self.d_in = cuda_rt.malloc(in_bytes)
            self.d_out = cuda_rt.malloc(out_bytes)
            self.h_in = cuda_rt.host_alloc(in_bytes)
            self.h_out = cuda_rt.host_alloc(out_bytes)
            self.in_nbytes = in_bytes
            self.out_nbytes = out_bytes
            if not self.context.set_tensor_address(self.in_name, int(self.d_in.value)):
                raise RuntimeError(f"绑定输入张量地址失败: {self.in_name}")
            if not self.context.set_tensor_address(self.out_name, int(self.d_out.value)):
                raise RuntimeError(f"绑定输出张量地址失败: {self.out_name}")
        except Exception:
            self.close()
            raise

    def infer(self, inp_f32: np.ndarray) -> np.ndarray:
        if self._closed:
            raise RuntimeError("TRTEngineRunner 已关闭")
        arr = np.ascontiguousarray(inp_f32, dtype=np.float32)
        if arr.shape != self.in_shape or arr.nbytes != self.in_nbytes:
            raise ValueError(f"TRT 输入形状/字节数不匹配: 期望 {self.in_shape}({self.in_nbytes}B), 实际 {arr.shape}({arr.nbytes}B)")
        ctypes.memmove(self.h_in, arr.ctypes.data, self.in_nbytes)
        try:
            cuda_rt.memcpy_async(self.d_in, self.h_in, self.in_nbytes, cuda_rt.MEMCPY_HOST_TO_DEVICE, self.stream)
            if not self.context.execute_async_v3(int(self.stream.value)):
                raise RuntimeError("TensorRT execute_async_v3 返回失败")
            cuda_rt.memcpy_async(self.h_out, self.d_out, self.out_nbytes, cuda_rt.MEMCPY_DEVICE_TO_HOST, self.stream)
        finally:
            cuda_rt.stream_synchronize(self.stream)
        out = np.empty(self.out_shape, dtype=np.float32)
        ctypes.memmove(out.ctypes.data, self.h_out, self.out_nbytes)
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.stream is not None:
            try:
                cuda_rt.stream_synchronize(self.stream)
            except Exception:
                pass
        for attr in ("d_in", "d_out"):
            ptr = getattr(self, attr, None)
            if ptr is not None:
                try:
                    cuda_rt.free(ptr)
                except Exception:
                    pass
                setattr(self, attr, None)
        for attr in ("h_in", "h_out"):
            ptr = getattr(self, attr, None)
            if ptr is not None:
                try:
                    cuda_rt.free_host(ptr)
                except Exception:
                    pass
                setattr(self, attr, None)
        if self.stream is not None:
            try:
                cuda_rt.stream_destroy(self.stream)
            except Exception:
                pass
            self.stream = None
        self.context = None
        self.engine = None


def _validate_trt_yolo_out(out_shape: Tuple[int, ...]) -> None:
    _resolve_trt_yolo_axes(out_shape)


def _resolve_trt_detector_format(
    out_shape: Tuple[int, ...],
    input_size: int,
    detector_format: str = "auto",
) -> str:
    """根据配置与输出张量形状解析 TensorRT 检测器格式（yolo vs yolox），未知形状 fail-closed"""
    fmt = (detector_format or "auto").strip().lower()
    if fmt not in ("auto", "yolo", "yolox"):
        raise ValueError(f"不支持的 detector_format={detector_format!r}（仅支持 auto|yolo|yolox）")

    yolox_n = expected_yolox_anchors(input_size, input_size)
    is_yolo = out_shape in ((1, 84, 8400), (1, 8400, 84)) and input_size == 640
    is_yolox = (
        len(out_shape) == 3
        and out_shape[0] == 1
        and out_shape[1] == yolox_n
        and out_shape[2] >= 6
        and out_shape != (1, 8400, 84)
    )

    if fmt == "yolo":
        _resolve_trt_yolo_axes(out_shape)
        return "yolo"
    if fmt == "yolox":
        if not (len(out_shape) == 3 and out_shape[0] == 1 and out_shape[1] == yolox_n and out_shape[2] >= 6):
            raise ValueError(
                f"非预期的 TRT YOLOX 输出维度: 实际 {out_shape}, 期望 (1, {yolox_n}, >=6)"
            )
        return "yolox"

    if is_yolox:
        return "yolox"
    if is_yolo:
        return "yolo"
    raise ValueError(
        f"非预期的 TRT 检测输出维度: {out_shape}（支持 YOLO [1,84,8400]/[1,8400,84] 或 YOLOX [1,{yolox_n},85]）"
    )


class TRTPersonDetector:
    """Jetson TensorRT 人员检测器（兼容 YOLOX Apache-2.0 与历史 YOLO raw head）"""

    def __init__(
        self,
        engine_path: str,
        input_size: int = 640,
        confidence: float = 0.35,
        iou_threshold: float = 0.45,
        detector_format: str = "auto",
    ):
        self.input_size = int(input_size)
        self.confidence = float(confidence)
        self.iou_threshold = float(iou_threshold)
        self.resolved_format = "yolo"

        def _validate_out(out_shape: Tuple[int, ...]) -> None:
            self.resolved_format = _resolve_trt_detector_format(
                out_shape, self.input_size, detector_format=detector_format
            )

        self.runner = _TRTEngineRunner(
            engine_path,
            expected_in_shape=(1, 3, self.input_size, self.input_size),
            output_validator=_validate_out,
        )

    def detect(
        self, frame_bgr: np.ndarray, conf_thresh: Optional[float] = None
    ) -> List[DetectionBox]:
        conf = self.confidence if conf_thresh is None else float(conf_thresh)
        if self.resolved_format == "yolox":
            padded_bgr, info = letterbox_bgr(
                frame_bgr, self.input_size, self.input_size, pad_value=114, top_left=True
            )
            chw = padded_bgr.transpose(2, 0, 1).astype(np.float32)
            out = self.runner.infer(chw[None])
            return decode_yolox(
                out, info, conf_thresh=conf, nms_thresh=self.iou_threshold, class_id=PERSON_CLASS
            )

        padded_rgb, info = letterbox_rgb(frame_bgr, self.input_size, self.input_size)
        chw = padded_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        out = self.runner.infer(chw[None])
        return decode_trt_yolo(out, info, conf_thresh=conf, nms_thresh=self.iou_threshold)

    def close(self) -> None:
        self.runner.close()


class TRTReIDExtractor:
    """Jetson TensorRT Re-ID 特征提取器（支持 imagenet_rgb 与 OpenVINO bgr_raw 两种预处理）"""

    def __init__(
        self,
        engine_path: str,
        input_hw: Tuple[int, int] = (256, 128),
        expected_dim: int = 512,
        preprocess_mode: str = "imagenet_rgb",
    ):
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.expected_dim = int(expected_dim)
        mode = (preprocess_mode or "imagenet_rgb").strip().lower()
        if mode not in ("imagenet_rgb", "bgr_raw"):
            raise ValueError(f"不支持的 TRT Re-ID preprocess_mode={preprocess_mode!r}")
        self.preprocess_mode = mode

        def _validate_reid_out(out_shape: Tuple[int, ...]) -> None:
            if out_shape != (1, self.expected_dim):
                raise ValueError(f"非预期的 TRT Re-ID 输出维度: {out_shape}, 期望 (1, {self.expected_dim})")

        self.runner = _TRTEngineRunner(
            engine_path,
            expected_in_shape=(1, 3, self.input_hw[0], self.input_hw[1]),
            output_validator=_validate_reid_out,
        )

    def extract_feature(self, crop_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if crop_bgr is None or getattr(crop_bgr, "size", 0) == 0 or crop_bgr.shape[0] < 8 or crop_bgr.shape[1] < 8:
            return None
        h, w = self.input_hw
        resized = cv2.resize(crop_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        if self.preprocess_mode == "bgr_raw":
            inp = resized.transpose(2, 0, 1).astype(np.float32)[None]
        else:
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
            inp = (rgb[None] - _IMAGENET_MEAN) / _IMAGENET_STD
        out = self.runner.infer(inp)
        return sanitize_embedding(out, expected_dim=self.expected_dim)

    def extract_batch(self, crops_bgr: List[Optional[np.ndarray]]) -> List[Optional[np.ndarray]]:
        return [self.extract_feature(c) for c in crops_bgr]

    def close(self) -> None:
        self.runner.close()
