"""PyTorch / Ultralytics 推理后端适配器"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

from .base import DetectionBox, sanitize_embedding


class PyTorchPersonDetector:
    """封装 Ultralytics YOLO 纯检测（不含 tracker，局部跟踪由共享 LocalTracker 完成）"""

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        confidence: float = 0.25,
        iou_threshold: float = 0.5,
        target_classes: Optional[List[int]] = None,
    ):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"PyTorch YOLO 模型不存在: {model_path}")
        import torch
        from ultralytics import YOLO

        self.device = torch.device(device)
        self.model = YOLO(model_path)
        self.model.to(self.device)
        self.confidence = float(confidence)
        self.iou_threshold = float(iou_threshold)
        self.target_classes = target_classes if target_classes is not None else [0]
        self._closed = False

    def detect(
        self, frame_bgr: np.ndarray, conf_thresh: Optional[float] = None
    ) -> List[DetectionBox]:
        if self._closed:
            raise RuntimeError("PyTorchPersonDetector 已关闭")
        conf = self.confidence if conf_thresh is None else float(conf_thresh)
        results = self.model.predict(
            source=frame_bgr,
            conf=conf,
            iou=self.iou_threshold,
            classes=self.target_classes,
            verbose=False,
            device=self.device,
        )
        if not results or results[0].boxes is None:
            return []
        boxes = results[0].boxes.xyxy.cpu().numpy()
        scores = results[0].boxes.conf.cpu().numpy()
        cls_ids = results[0].boxes.cls.int().cpu().tolist() if results[0].boxes.cls is not None else [0] * len(boxes)
        return [
            DetectionBox(
                x1=float(boxes[i][0]),
                y1=float(boxes[i][1]),
                x2=float(boxes[i][2]),
                y2=float(boxes[i][3]),
                score=float(scores[i]),
                class_id=int(cls_ids[i]),
            )
            for i in range(len(boxes))
        ]

    def close(self) -> None:
        self._closed = True
        self.model = None


class PyTorchReIDExtractor:
    """封装 TorchReidExtractor，将全零/NaN/异常回退统一转为 None"""

    def __init__(
        self,
        model_name: str = "osnet_x0_5",
        model_path: Optional[str] = None,
        device: str = "cpu",
        expected_dim: Optional[int] = 512,
    ):
        if model_path is not None and str(model_path).strip():
            if not Path(model_path).is_file():
                raise FileNotFoundError(f"PyTorch Re-ID 权重不存在: {model_path}")
        from ..reid.torchreid_extractor import TorchReidExtractor

        self._extractor = TorchReidExtractor(
            model_name=model_name,
            model_path=model_path,
            device=device,
            strict_load=True,
        )
        self.expected_dim = expected_dim
        actual_dim = getattr(self._extractor, "feature_dim", None)
        if self.expected_dim is not None and actual_dim is not None and int(actual_dim) != int(self.expected_dim):
            raise ValueError(f"PyTorch Re-ID 维度不匹配: expected_dim={self.expected_dim}, 实际={actual_dim}")
        self._closed = False

    def extract_feature(self, crop_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if self._closed or crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
            return None
        feat = self._extractor.extract_feature(crop_bgr)
        return sanitize_embedding(feat, expected_dim=self.expected_dim)

    def extract_batch(
        self, crops_bgr: List[Optional[np.ndarray]]
    ) -> List[Optional[np.ndarray]]:
        if self._closed or not crops_bgr:
            return [None] * len(crops_bgr)
        valid_indices = [
            i for i, c in enumerate(crops_bgr)
            if c is not None and getattr(c, "size", 0) > 0 and c.shape[0] >= 8 and c.shape[1] >= 8
        ]
        out: List[Optional[np.ndarray]] = [None] * len(crops_bgr)
        if not valid_indices:
            return out
        valid_crops = [crops_bgr[i] for i in valid_indices]
        feats = self._extractor.extract_features_batched(valid_crops)
        for idx, feat in zip(valid_indices, feats):
            out[idx] = sanitize_embedding(feat, expected_dim=self.expected_dim)
        return out

    def close(self) -> None:
        self._closed = True
        self._extractor = None
