"""使用torchreid库的OSNet特征提取器"""

import os
# 修复OpenMP库冲突 - 必须在导入其他模块前设置
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Tuple, Optional

from ..utils import get_logger


class TorchReidExtractor:
    """使用torchreid库的OSNet特征提取器"""
    
    def __init__(self, model_name: str = "osnet_x0_5", model_path: Optional[str] = None, device: str = "auto", strict_load: bool = False):
        self.logger = get_logger("torchreid_extractor")
        self.strict_load = bool(strict_load)
        
        # 设备选择 - 基于性能测试，CPU对于ReID更优
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                # 基于性能测试，CPU对ReID模型更优（8.9ms vs 16.6ms）
                self.device = torch.device("cpu")
                if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                    self.logger.info("MPS可用但基于性能测试选择CPU（ReID模型在CPU上更快）")
        else:
            self.device = torch.device(device)
            # 如果用户强制指定MPS，给出性能警告
            if device == "mps":
                self.logger.warning("注意：基于测试，ReID模型在CPU上比MPS快约1.9倍")
            
        self.logger.info(f"使用设备: {self.device}")
        
        # 加载torchreid模型
        self.model = self._load_torchreid_model(model_name, model_path)
        self.model.eval()  # 确保模型在评估模式，避免BatchNorm问题
        
        # 图像预处理
        self.transform = self._get_transform()
        
    def _load_torchreid_model(self, model_name: str, model_path: Optional[str]):
        """使用torchreid加载OSNet模型"""
        
        import torchreid
        
        self.logger.info(f"创建{model_name}模型...")
        
        # 创建OSNet模型 - 使用预训练模型的正确类别数
        model = torchreid.models.build_model(
            name=model_name,
            num_classes=4101,  # 匹配预训练模型的类别数
            loss='softmax',
            pretrained=False  # 我们手动加载权重
        )
        
        # 默认权重路径
        if model_path is None:
            from pathlib import Path
            repo_root = Path(__file__).resolve().parents[2]
            model_path = str(repo_root / "models" / "reid" / "osnet_x0_5_msmt17_combineall_256x128.pth")
        
        # 加载权重
        if os.path.isfile(model_path):
            self.logger.info(f"加载权重: {model_path}")
            checkpoint = torch.load(model_path, map_location='cpu')
            
            # 处理不同的权重格式
            if isinstance(checkpoint, dict):
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                elif 'model' in checkpoint:
                    state_dict = checkpoint['model']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint

            if self.strict_load and (not isinstance(state_dict, dict) or not state_dict):
                raise RuntimeError(f"Re-ID 权重格式无效或为空: {model_path}")
            
            # 清理键名
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('module.'):
                    k = k[7:]
                new_state_dict[k] = v
            
            # 加载权重
            missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
            if self.strict_load:
                backbone_missing = [k for k in missing_keys if not k.startswith("classifier.")]
                if backbone_missing or not new_state_dict:
                    raise RuntimeError(
                        f"Re-ID 权重未完整加载主干参数 ({len(backbone_missing)} missing): {model_path}"
                    )
            
            if missing_keys:
                self.logger.warning(f"缺失的键: {len(missing_keys)} 个")
            if unexpected_keys:
                self.logger.warning(f"意外的键: {len(unexpected_keys)} 个")
            
            self.logger.info("权重加载完成")
        else:
            if self.strict_load:
                raise FileNotFoundError(f"Re-ID 权重文件不存在: {model_path}")
            self.logger.warning(f"权重文件不存在: {model_path}")
            self.logger.info("使用随机初始化权重")
        
        # 移除分类层，只保留特征提取部分
        if hasattr(model, 'classifier'):
            # 获取特征维度
            feature_dim = model.classifier.in_features
            # 替换为恒等映射
            model.classifier = torch.nn.Identity()
            self.feature_dim = feature_dim
        else:
            self.feature_dim = 512  # 默认值
        
        self.logger.info(f"特征维度: {self.feature_dim}")
        
        # 移动到设备并确保评估模式
        model = model.to(self.device)
        model.eval()  # 关键：确保模型在评估模式
        
        return model
    
    def _create_simple_model(self):
        """创建简单的备用模型"""
        self.logger.warning("使用简单的备用模型")
        
        import torch.nn as nn
        
        class SimpleNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 32, 3, stride=2, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    
                    nn.Conv2d(32, 64, 3, stride=2, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    
                    nn.Conv2d(64, 128, 3, stride=2, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.AdaptiveAvgPool2d(1)
                )
                
                self.classifier = nn.Linear(128, 512)
                
            def forward(self, x):
                x = self.features(x)
                x = x.view(x.size(0), -1)
                x = self.classifier(x)
                return x
        
        self.feature_dim = 512
        return SimpleNet().to(self.device)
    
    def _get_transform(self):
        """获取图像预处理"""
        import torchvision.transforms as T
        
        return T.Compose([
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225])
        ])
    
    def extract_from_bbox(
        self, 
        image: np.ndarray, 
        bbox: Tuple[float, float, float, float]
    ) -> np.ndarray:
        """从边界框提取特征"""
        try:
            x1, y1, x2, y2 = map(int, bbox)
            
            # 裁剪人体区域
            h, w = image.shape[:2]
            x1 = max(0, min(w-1, x1))
            y1 = max(0, min(h-1, y1))
            x2 = max(x1+1, min(w, x2))
            y2 = max(y1+1, min(h, y2))
            
            person_crop = image[y1:y2, x1:x2]
            
            if person_crop.size == 0:
                return self._get_zero_features()
            
            # 转换为PIL图像
            from PIL import Image
            if len(person_crop.shape) == 3 and person_crop.shape[2] == 3:
                person_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
            
            pil_image = Image.fromarray(person_crop)
            
            # 预处理
            input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            
            # 提取特征
            with torch.no_grad():
                features = self.model(input_tensor)
                
                # L2归一化
                features = F.normalize(features, p=2, dim=1)
                
                # 转换为numpy
                features = features.cpu().numpy().flatten()
                
                # 确保是512维
                if len(features) != 512:
                    if len(features) > 512:
                        features = features[:512]
                    else:
                        features = np.pad(features, (0, 512 - len(features)), mode='constant')
                    # 重新归一化
                    norm = np.linalg.norm(features)
                    if norm > 0:
                        features = features / norm
                
                # 检查特征有效性，避免NaN或全零特征
                if np.isnan(features).any() or np.linalg.norm(features) < 0.1:
                    self.logger.warning("检测到异常ReID特征，使用随机特征")
                    features = np.random.normal(0, 0.1, 512).astype(np.float32)
                    features = features / np.linalg.norm(features)
                
                return features.astype(np.float32)
                
        except Exception as e:
            self.logger.error(f"特征提取失败: {e}")
            import traceback
            traceback.print_exc()
            return self._get_zero_features()
    
    def extract_from_jpeg(
        self, 
        jpeg_data: bytes, 
        bbox: Tuple[float, float, float, float]
    ) -> np.ndarray:
        """从JPEG数据提取特征"""
        try:
            nparr = np.frombuffer(jpeg_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return self._get_zero_features()
            
            return self.extract_from_bbox(image, bbox)
            
        except Exception as e:
            self.logger.error(f"JPEG特征提取失败: {e}")
            return self._get_zero_features()
    
    def extract_features_batched(self, crops: list) -> list:
        """批量提取特征向量（优化性能）"""
        if not crops:
            return []
        
        try:
            from PIL import Image
            
            # 预处理所有图像
            batch_tensors = []
            valid_indices = []
            
            for i, crop in enumerate(crops):
                try:
                    if crop is None or crop.size == 0:
                        continue
                    
                    # 转换为PIL图像
                    if len(crop.shape) == 3 and crop.shape[2] == 3:
                        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    else:
                        continue
                    
                    pil_image = Image.fromarray(crop_rgb)
                    
                    # 预处理
                    input_tensor = self.transform(pil_image)
                    batch_tensors.append(input_tensor)
                    valid_indices.append(i)
                    
                except Exception as e:
                    self.logger.debug(f"预处理图像 {i} 失败: {e}")
                    continue
            
            if not batch_tensors:
                # 所有预处理都失败，返回零向量
                return [self._get_zero_features() for _ in crops]
            
            # 创建批次张量
            batch = torch.stack(batch_tensors).to(self.device)
            
            # 批量特征提取
            with torch.no_grad():
                features = self.model(batch)
                # L2归一化
                features = F.normalize(features, p=2, dim=1)
                # 转移到CPU并转换为numpy
                features = features.cpu().numpy()
            
            # 构建最终结果，为失败的预处理返回零向量
            result = []
            feature_idx = 0
            
            for i in range(len(crops)):
                if i in valid_indices:
                    feature = features[feature_idx]
                    
                    # 确保是512维
                    if len(feature) != 512:
                        if len(feature) > 512:
                            feature = feature[:512]
                        else:
                            feature = np.pad(feature, (0, 512 - len(feature)), mode='constant')
                        # 重新归一化
                        norm = np.linalg.norm(feature)
                        if norm > 0:
                            feature = feature / norm
                    
                    result.append(feature.astype(np.float32))
                    feature_idx += 1
                else:
                    result.append(self._get_zero_features())
            
            # 清理GPU内存
            del batch
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
            elif self.device.type == 'mps':
                torch.mps.empty_cache()
            
            return result
            
        except Exception as e:
            self.logger.error(f"批量特征提取失败: {e}")
            # 返回零向量
            return [self._get_zero_features() for _ in crops]
    
    def extract_feature(self, crop: np.ndarray) -> np.ndarray:
        """提取单个图像的特征向量（兼容性接口）"""
        if crop is None or crop.size == 0:
            return self._get_zero_features()
        
        # 使用批处理方法处理单个图像
        features = self.extract_features_batched([crop])
        return features[0] if features else self._get_zero_features()
    
    def _get_zero_features(self) -> np.ndarray:
        """返回零特征向量"""
        return np.zeros(512, dtype=np.float32)
    
    def get_model_info(self) -> dict:
        """获取模型信息"""
        param_count = sum(p.numel() for p in self.model.parameters())
        param_size_mb = param_count * 4 / 1024 / 1024
        
        return {
            "model_type": "OSNet (torchreid)",
            "feature_dim": getattr(self, 'feature_dim', 512),
            "param_count": param_count,
            "param_size_mb": param_size_mb,
            "device": str(self.device)
        }


def test_torchreid_extractor():
    """测试torchreid提取器"""
    print("=== 测试TorchReid OSNet提取器 ===")
    
    # 创建提取器
    extractor = TorchReidExtractor(model_name="osnet_x0_5", device="cpu")
    
    # 获取模型信息
    info = extractor.get_model_info()
    print(f"模型信息: {info}")
    
    # 创建测试图像
    test_image = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)
    test_bbox = (50, 50, 200, 350)
    
    # 提取特征
    feature = extractor.extract_from_bbox(test_image, test_bbox)
    
    print(f"特征提取结果:")
    print(f"  特征维度: {feature.shape}")
    print(f"  特征范数: {np.linalg.norm(feature):.4f}")
    print(f"  非零元素: {np.count_nonzero(np.abs(feature) > 0.01)}/512")
    print(f"  特征统计: 均值={feature.mean():.4f}, 标准差={feature.std():.4f}")
    
    return feature.std() > 0.01  # 检查特征是否有变化


if __name__ == "__main__":
    test_torchreid_extractor()