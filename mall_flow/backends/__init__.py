"""多平台推理后端工厂：统一解析板卡配置、优先级与资源生命周期"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .base import (
    DetectionBox,
    DetectorBackend,
    HistogramReIDExtractor,
    ONNXReIDExtractor,
    ReIDBackend,
    decode_yolox,
    letterbox_bgr,
    sanitize_embedding,
)

__all__ = [
    "BackendBundle",
    "DetectionBox",
    "DetectorBackend",
    "HistogramReIDExtractor",
    "ONNXReIDExtractor",
    "ReIDBackend",
    "create_backend_bundle",
    "decode_yolox",
    "letterbox_bgr",
    "load_board_config",
    "resolve_backend_name",
    "sanitize_embedding",
]

_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class BackendBundle:
    """一次运行时选定的检测器字典 + Re-ID 提取器 + 幂等资源释放"""

    backend_name: str
    detectors: Dict[str, DetectorBackend]
    reid_extractor: ReIDBackend
    _closed: bool = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        seen = set()
        for det in self.detectors.values():
            if id(det) not in seen:
                seen.add(id(det))
                try:
                    det.close()
                except Exception:
                    pass
        if self.reid_extractor is not None:
            try:
                self.reid_extractor.close()
            except Exception:
                pass


def load_board_config(board: Optional[str]) -> Dict[str, Any]:
    """加载 boards/<board>.yaml（仅配置无代码）"""
    if not board:
        return {}
    path = Path(board)
    if not path.exists():
        path = _REPO_ROOT / "boards" / f"{board}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"板卡配置文件不存在: {board}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or not cfg.get("backend"):
        raise ValueError(f"板卡配置必须包含非空 backend 字段: {board}")
    norm_backend = str(cfg["backend"]).strip().lower()
    if norm_backend not in ("pytorch", "tensorrt", "rknn"):
        raise ValueError(f"不支持的板卡 backend={norm_backend!r}: {board}")
    cfg["backend"] = norm_backend
    return cfg


def resolve_backend_name(
    cli_backend: Optional[str] = None,
    board_config: Optional[Dict[str, Any]] = None,
) -> str:
    """优先级: 1. CLI --backend > 2. INFERENCE_BACKEND > 3. board.backend > 'pytorch'"""
    cli_norm = (cli_backend or "").strip().lower()
    if cli_norm:
        return cli_norm
    env_norm = (os.getenv("INFERENCE_BACKEND") or "").strip().lower()
    if env_norm:
        return env_norm
    if board_config and board_config.get("backend"):
        return str(board_config["backend"]).strip().lower()
    return "pytorch"


def _resolve_path(p: str) -> str:
    path = Path(p)
    if path.is_absolute():
        return str(path)
    return str(_REPO_ROOT / path)


def _build_single_backend(
    name: str,
    camera_configs: Dict[str, Any],
    board_config: Dict[str, Any],
    device_override: Optional[str] = None,
    confidence: float = 0.35,
    iou_threshold: float = 0.5,
) -> BackendBundle:
    detectors: Dict[str, DetectorBackend] = {}
    reid_extractor: Optional[ReIDBackend] = None
    det_models = board_config.get("detector_models", {})
    input_size = int(board_config.get("detector_input_size", 640))
    det_format = str(board_config.get("detector_format", "auto"))
    reid_hw = tuple(board_config.get("reid_input_size", [256, 128]))
    reid_dim = int(board_config.get("reid_dim", 512))
    reid_backend = (
        (os.getenv("REID_BACKEND") or "").strip().lower()
        or str(board_config.get("reid_backend", "model")).strip().lower()
    )
    reid_preprocess = str(board_config.get("reid_preprocess", "")).strip().lower() or None

    try:
        if name == "pytorch":
            from .pytorch_backend import PyTorchPersonDetector, PyTorchReIDExtractor

            det_device = device_override or board_config.get("device") or os.getenv("REMOTE_TORCH_DEVICE", "cpu")
            reid_device = device_override or board_config.get("reid_device") or os.getenv("REID_DEVICE", det_device)
            default_pt = det_models.get("default")
            for cam_id, cfg in camera_configs.items():
                mkey = cfg.get("model_key", "yolov8n")
                mpath = _resolve_path(det_models.get(mkey, default_pt or f"models/{mkey}.pt"))
                detectors[cam_id] = PyTorchPersonDetector(
                    model_path=mpath,
                    device=det_device,
                    confidence=confidence,
                    iou_threshold=iou_threshold,
                    target_classes=[0],
                )
            if reid_backend == "histogram":
                reid_extractor = HistogramReIDExtractor(expected_dim=reid_dim)
            elif reid_backend == "onnx" or str(board_config.get("reid_model_path", "")).endswith(".onnx"):
                reid_path = _resolve_path(
                    board_config.get("reid_model_path", "models/reid/person_reid_retail_0287.onnx")
                )
                reid_extractor = ONNXReIDExtractor(
                    model_path=reid_path,
                    input_hw=reid_hw,
                    expected_dim=reid_dim,
                    preprocess_mode=reid_preprocess or "bgr_raw",
                )
            else:
                reid_path = _resolve_path(
                    board_config.get("reid_model_path", "models/reid/osnet_x0_5_msmt17_combineall_256x128.pth")
                )
                reid_extractor = PyTorchReIDExtractor(
                    model_name="osnet_x0_5",
                    model_path=reid_path,
                    device=reid_device,
                    expected_dim=reid_dim,
                )
        elif name == "tensorrt":
            from .tensorrt_backend import TRTPersonDetector, TRTReIDExtractor

            default_engine = det_models.get("default", "models/yolox_tiny_coco_640.engine")
            for cam_id, cfg in camera_configs.items():
                mkey = cfg.get("model_key", "yolov8n")
                mpath = _resolve_path(det_models.get(mkey, default_engine))
                detectors[cam_id] = TRTPersonDetector(
                    engine_path=mpath,
                    input_size=input_size,
                    confidence=confidence,
                    iou_threshold=iou_threshold,
                    detector_format=det_format,
                )
            if reid_backend == "histogram":
                reid_extractor = HistogramReIDExtractor(expected_dim=reid_dim)
            elif reid_backend == "onnx":
                reid_path = _resolve_path(
                    board_config.get("reid_model_path", "models/reid/person_reid_retail_0287.onnx")
                )
                reid_extractor = ONNXReIDExtractor(
                    model_path=reid_path,
                    input_hw=reid_hw,
                    expected_dim=reid_dim,
                    preprocess_mode=reid_preprocess or "bgr_raw",
                )
            else:
                reid_path = _resolve_path(board_config.get("reid_model_path", "models/reid/person_reid_retail_0287_fp16.engine"))
                reid_extractor = TRTReIDExtractor(
                    engine_path=reid_path,
                    input_hw=reid_hw,
                    expected_dim=reid_dim,
                    preprocess_mode=reid_preprocess or "imagenet_rgb",
                )
        elif name == "rknn":
            from .rknn_backend import RKNNPersonDetector, RKNNReIDExtractor

            default_rknn = det_models.get("default", "models/yolox_tiny_coco_640_rk3588.rknn")
            for cam_id, cfg in camera_configs.items():
                mkey = cfg.get("model_key", "yolov8n")
                mpath = _resolve_path(det_models.get(mkey, default_rknn))
                detectors[cam_id] = RKNNPersonDetector(
                    model_path=mpath,
                    input_size=input_size,
                    confidence=confidence,
                    iou_threshold=iou_threshold,
                    detector_format=det_format,
                )
            if reid_backend == "histogram":
                reid_extractor = HistogramReIDExtractor(expected_dim=reid_dim)
            elif reid_backend == "onnx":
                reid_path = _resolve_path(
                    board_config.get("reid_model_path", "models/reid/person_reid_retail_0287.onnx")
                )
                reid_extractor = ONNXReIDExtractor(
                    model_path=reid_path,
                    input_hw=reid_hw,
                    expected_dim=reid_dim,
                    preprocess_mode=reid_preprocess or "bgr_raw",
                )
            else:
                reid_path = _resolve_path(board_config.get("reid_model_path", "models/reid/person_reid_retail_0287_rk3588.rknn"))
                reid_extractor = RKNNReIDExtractor(
                    model_path=reid_path,
                    input_hw=reid_hw,
                    expected_dim=reid_dim,
                    preprocess_mode=reid_preprocess or "rgb_uint8",
                )
        else:
            raise ValueError(f"未知的推理后端: {name}")

        return BackendBundle(backend_name=name, detectors=detectors, reid_extractor=reid_extractor)
    except Exception:
        for det in detectors.values():
            try:
                det.close()
            except Exception:
                pass
        if reid_extractor is not None:
            try:
                reid_extractor.close()
            except Exception:
                pass
        raise


def create_backend_bundle(
    camera_configs: Dict[str, Any],
    backend: Optional[str] = None,
    board: Optional[str] = None,
    device: Optional[str] = None,
    confidence: float = 0.35,
    iou_threshold: float = 0.5,
) -> BackendBundle:
    """构建推理后端组合（显式后端 fail-closed；auto 按 tensorrt -> rknn -> pytorch 探测）"""
    board_name = (board or "").strip() or (os.getenv("BOARD") or "").strip() or None
    board_cfg = load_board_config(board_name) if board_name else {}
    target = resolve_backend_name(cli_backend=backend, board_config=board_cfg)

    if target != "auto":
        board_backend = board_cfg.get("backend") if board_cfg else None
        if board_backend and board_backend != target:
            raise ValueError(f"指定后端 backend={target} 与板卡配置 {board_name}(backend={board_backend}) 冲突")
        if not board_cfg and target in ("tensorrt", "rknn", "pytorch"):
            default_board = {"tensorrt": "jetson_orin", "rknn": "rk3588", "pytorch": "pytorch_cpu"}[target]
            try:
                board_cfg = load_board_config(default_board)
            except FileNotFoundError:
                pass
        return _build_single_backend(
            target, camera_configs, board_cfg,
            device_override=device, confidence=confidence, iou_threshold=iou_threshold,
        )

    errors: List[str] = []
    board_backend = board_cfg.get("backend") if board_cfg else None
    for cand, default_b in (("tensorrt", "jetson_orin"), ("rknn", "rk3588"), ("pytorch", "pytorch_cpu")):
        try:
            if board_cfg and board_backend == cand:
                cand_cfg = board_cfg
            else:
                try:
                    cand_cfg = load_board_config(default_b)
                except FileNotFoundError:
                    cand_cfg = {}
            return _build_single_backend(
                cand, camera_configs, cand_cfg,
                device_override=device, confidence=confidence, iou_threshold=iou_threshold,
            )
        except Exception as exc:
            errors.append(f"{cand}: {exc}")

    raise RuntimeError("auto 模式所有候选推理后端均不可用:\n  " + "\n  ".join(errors))
