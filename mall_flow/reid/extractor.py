"""异步特征提取器 - 用于异步流水线"""

import numpy as np
import torch
import torch.nn as nn
import cv2
from typing import Optional
import gc

from ..utils import get_logger


class FeatureExtractor:
    """轻量级特征提取器 - 用于异步流水线"""
    
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.logger = get_logger("feature_extractor")
        
        # 构建轻量级模型
        self.model = self._build_model()
        self.model.to(self.device)
        self.model.eval()
        
        # 预处理参数
        self.input_size = (128, 256)  # 标准ReID输入尺寸
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        
        self.logger.info(f"特征提取器已初始化 - 设备: {device}")
    
    def _build_model(self) -> nn.Module:
        """构建轻量级特征提取模型"""
        class LightReIDNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Sequential(
                    # Conv Block 1 - 减少通道数
                    nn.Conv2d(3, 16, 3, stride=2, padding=1),
                    nn.BatchNorm2d(16),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    
                    # Conv Block 2
                    nn.Conv2d(16, 32, 3, stride=2, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    
                    # Conv Block 3
                    nn.Conv2d(32, 64, 3, stride=2, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.AdaptiveAvgPool2d((1, 1))
                )
                
                self.classifier = nn.Sequential(
                    nn.Dropout(0.3),
                    nn.Linear(64, 256),
                    nn.ReLU(inplace=True),
                    nn.Linear(256, 256)  # 256-d特征向量（减少维度）
                )
            
            def forward(self, x):
                x = self.backbone(x)
                x = x.view(x.size(0), -1)
                x = self.classifier(x)
                return nn.functional.normalize(x, p=2, dim=1)
        
        return LightReIDNet()
    
    def preprocess_single(self, image: np.ndarray) -> Optional[torch.Tensor]:
        """Preprocesses a single image for batching."""
        try:
            if image is None or image.size == 0:
                return None
            
            image = cv2.resize(image, self.input_size)
            image = image.astype(np.float32) / 255.0
            image = (image - self.mean) / self.std
            
            # Return tensor without the batch dimension, ready for stacking
            return torch.from_numpy(image).permute(2, 0, 1)
            
        except Exception as e:
            self.logger.error(f"Single image preprocess failed: {e}")
            return None

    def extract_features_batched(self, crops: list[np.ndarray]) -> list[np.ndarray]:
        """Extracts features from a batch of image crops."""
        if not crops:
            return []

        preprocessed_crops = [self.preprocess_single(crop) for crop in crops]
        
        # Filter out any crops that failed preprocessing
        valid_crops_tensors = [tensor for tensor in preprocessed_crops if tensor is not None]
        if not valid_crops_tensors:
            return [np.zeros(256, dtype=np.float32) for _ in crops]

        # Stack tensors into a single batch and move to device
        input_batch = torch.stack(valid_crops_tensors).to(self.device)

        try:
            with torch.no_grad():
                batch_features = self.model(input_batch).cpu().numpy()
            
            # Create a full list of features, inserting zeros for failed crops
            features_iter = iter(batch_features)
            result_features = [
                next(features_iter) if tensor is not None else np.zeros(256, dtype=np.float32)
                for tensor in preprocessed_crops
            ]
            return result_features

        except Exception as e:
            self.logger.error(f"Batched feature extraction failed: {e}")
            # Return zeros for all crops in case of a batch-level error
            return [np.zeros(256, dtype=np.float32) for _ in crops]
        finally:
            del input_batch
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
            gc.collect()
    
    def extract_feature(self, crop: np.ndarray) -> np.ndarray:
        """从图像裁剪中提取特征向量"""
        try:
            # 输入验证
            if crop is None or crop.size == 0:
                return np.zeros(256, dtype=np.float32)
            
            # 检查图像尺寸
            if len(crop.shape) != 3 or crop.shape[2] != 3:
                self.logger.warning(f"无效的图像格式: {crop.shape}")
                return np.zeros(256, dtype=np.float32)
            
            h, w = crop.shape[:2]
            if h < 5 or w < 5:
                self.logger.warning(f"图像太小: {w}x{h}")
                return np.zeros(256, dtype=np.float32)
            
            # 预处理
            input_tensor = self.preprocess(crop)
            if input_tensor is None:
                return np.zeros(256, dtype=np.float32)
            
            # 特征提取
            with torch.no_grad():
                features = self.model(input_tensor)
                features = features.cpu().numpy().flatten()
                
                # 清理GPU内存
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
                
                # 清理临时变量
                del input_tensor
                
                return features.astype(np.float32)
                
        except Exception as e:
            self.logger.error(f"特征提取失败: {e}")
            return np.zeros(256, dtype=np.float32)
        finally:
            # 强制垃圾回收
            gc.collect()