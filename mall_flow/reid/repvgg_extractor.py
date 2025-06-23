"""基于RepVGG的ReID特征提取器"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from typing import Tuple, Optional
import os

from ..utils import get_logger


class RepVGGFeatureExtractor:
    """使用RepVGG预训练的ReID特征提取器"""
    
    def __init__(self, model_name: str = "repvgg_a0", device: str = "auto"):
        self.logger = get_logger("repvgg_reid")
        
        # 设备选择
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
            
        self.logger.info(f"使用设备: {self.device}")
        
        # 加载模型
        self.model = self._load_repvgg_model(model_name)
        self.model.eval()
        
        # 图像预处理
        self.transform = self._get_transform()
        
    def _load_repvgg_model(self, model_name: str) -> nn.Module:
        """加载RepVGG ReID模型"""
        try:
            # 尝试从timm加载
            import timm
            
            # RepVGG-A0专门训练的ReID模型
            if model_name == "repvgg_a0_person_reid":
                # 创建基础RepVGG-A0模型
                model = timm.create_model('repvgg_a0', pretrained=False, num_classes=2048)
                
                # 加载ReID预训练权重（如果有）
                checkpoint_path = "models/reid/repvgg_a0_person_reid_2048.pth"
                if os.path.exists(checkpoint_path):
                    self.logger.info(f"加载ReID预训练权重: {checkpoint_path}")
                    checkpoint = torch.load(checkpoint_path, map_location=self.device)
                    
                    # 处理状态字典
                    if 'state_dict' in checkpoint:
                        state_dict = checkpoint['state_dict']
                    elif 'model' in checkpoint:
                        state_dict = checkpoint['model']
                    else:
                        state_dict = checkpoint
                    
                    # 移除不必要的前缀
                    new_state_dict = {}
                    for k, v in state_dict.items():
                        if k.startswith('module.'):
                            k = k[7:]  # 移除 'module.'
                        new_state_dict[k] = v
                    
                    model.load_state_dict(new_state_dict, strict=False)
                    self.logger.info("成功加载ReID预训练权重")
                else:
                    self.logger.warning(f"未找到ReID权重文件: {checkpoint_path}")
                    self.logger.info("使用ImageNet预训练权重")
                    model = timm.create_model('repvgg_a0', pretrained=True, num_classes=2048)
            
            else:
                # 使用标准RepVGG模型
                self.logger.info(f"加载标准{model_name}模型")
                model = timm.create_model(model_name, pretrained=True, num_classes=2048)
            
            # 获取特征维度并添加适配层
            # 先运行一个dummy输入来确定实际输出维度
            model.eval()
            with torch.no_grad():
                dummy_input = torch.randn(1, 3, 256, 128).to(self.device)
                dummy_output = model(dummy_input)
                actual_feature_dim = dummy_output.shape[1] if dummy_output.dim() > 1 else dummy_output.numel()
            
            self.logger.info(f"模型实际输出维度: {actual_feature_dim}")
            
            # 移除分类头（如果存在）
            if hasattr(model, 'head') and not isinstance(model.head, nn.Identity):
                model.head = nn.Identity()
            elif hasattr(model, 'classifier') and not isinstance(model.classifier, nn.Identity):
                model.classifier = nn.Identity()
            
            # 添加适配层将实际输出降维到512
            self.feature_dim = actual_feature_dim
            if actual_feature_dim > 512:
                self.adapter = nn.Sequential(
                    nn.Linear(actual_feature_dim, 1024),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.3),
                    nn.Linear(1024, 512)
                ).to(self.device)
            else:
                # 如果输出已经是512或更小，只需要投影到512
                self.adapter = nn.Linear(actual_feature_dim, 512).to(self.device)
            
            return model.to(self.device)
            
        except ImportError:
            self.logger.error("需要安装timm库: pip install timm")
            return self._create_simple_repvgg()
        except Exception as e:
            self.logger.error(f"加载RepVGG失败: {e}")
            return self._create_simple_repvgg()
    
    def _create_simple_repvgg(self) -> nn.Module:
        """创建简化的RepVGG结构作为备用"""
        self.logger.warning("使用简化的RepVGG结构")
        
        class SimpleRepVGG(nn.Module):
            def __init__(self):
                super().__init__()
                # 简化的RepVGG块
                self.stage0 = nn.Sequential(
                    nn.Conv2d(3, 48, 3, stride=2, padding=1),
                    nn.BatchNorm2d(48),
                    nn.ReLU(inplace=True)
                )
                self.stage1 = self._make_stage(48, 96, 2)
                self.stage2 = self._make_stage(96, 192, 2)
                self.stage3 = self._make_stage(192, 384, 2)
                self.stage4 = self._make_stage(384, 1280, 2)
                
                self.gap = nn.AdaptiveAvgPool2d(1)
                self.fc = nn.Linear(1280, 2048)
                
            def _make_stage(self, in_channels, out_channels, stride):
                return nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
            
            def forward(self, x):
                x = self.stage0(x)
                x = self.stage1(x)
                x = self.stage2(x)
                x = self.stage3(x)
                x = self.stage4(x)
                x = self.gap(x)
                x = x.view(x.size(0), -1)
                x = self.fc(x)
                return torch.nn.functional.normalize(x, p=2, dim=1)
        
        return SimpleRepVGG().to(self.device)
    
    def _get_transform(self):
        """获取图像预处理transform"""
        import torchvision.transforms as T
        
        # RepVGG标准预处理
        return T.Compose([
            T.Resize((256, 128)),  # ReID标准尺寸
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
            if person_crop.shape[2] == 3:
                pil_image = Image.fromarray(cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB))
            else:
                pil_image = Image.fromarray(person_crop)
            
            # 预处理
            input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            
            # 提取特征
            with torch.no_grad():
                features = self.model(input_tensor)
                
                # 确保是2D张量
                if features.dim() > 2:
                    features = features.view(features.size(0), -1)
                
                # 通过适配层降维到512
                if hasattr(self, 'adapter'):
                    features = self.adapter(features)
                
                # L2归一化
                features = torch.nn.functional.normalize(features, p=2, dim=1)
                
                # 转换为numpy
                features = features.cpu().numpy().flatten()
                
                # 确保是512维
                if len(features) != 512:
                    self.logger.warning(f"特征维度异常: {len(features)}，调整为512维")
                    if len(features) > 512:
                        features = features[:512]
                    else:
                        features = np.pad(features, (0, 512 - len(features)), mode='constant')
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
        """从JPEG数据和边界框提取特征"""
        try:
            # 解码JPEG
            nparr = np.frombuffer(jpeg_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return self._get_zero_features()
            
            return self.extract_from_bbox(image, bbox)
            
        except Exception as e:
            self.logger.error(f"JPEG特征提取失败: {e}")
            return self._get_zero_features()
    
    def _get_zero_features(self) -> np.ndarray:
        """返回零特征向量"""
        return np.zeros(512, dtype=np.float32)
    
    def get_model_info(self) -> dict:
        """获取模型信息"""
        param_count = sum(p.numel() for p in self.model.parameters())
        param_size_mb = param_count * 4 / 1024 / 1024  # 假设float32
        
        return {
            "model_type": "RepVGG-A0",
            "feature_dim": 2048,
            "output_dim": 512,  # 兼容维度
            "param_count": param_count,
            "param_size_mb": param_size_mb,
            "device": str(self.device)
        }


def download_repvgg_reid_model():
    """下载RepVGG ReID模型的指南"""
    
    models_dir = "models/reid"
    os.makedirs(models_dir, exist_ok=True)
    
    print("=== RepVGG ReID模型下载指南 ===")
    print()
    print("RepVGG-A0是一个高效的ReID模型，专门为行人重识别优化")
    print()
    print("模型下载选项：")
    print()
    print("1. 从ModelScope下载（推荐）:")
    print("   https://modelscope.cn/models/damo/cv_repvgg-a0_person-reid/summary")
    print()
    print("2. 从GitHub下载:")
    print("   https://github.com/DingXiaoH/RepVGG")
    print()
    print("3. 使用wget下载（如果有直接链接）:")
    print(f"   wget -O {models_dir}/repvgg_a0_person_reid_2048.pth <URL>")
    print()
    print("安装依赖:")
    print("   pip install timm")
    print()
    print("使用示例:")
    print("""
from mall_flow.reid.repvgg_extractor import RepVGGFeatureExtractor

# 使用RepVGG ReID模型
extractor = RepVGGFeatureExtractor(
    model_name="repvgg_a0_person_reid",
    device="cpu"  # 或 "cuda"
)

# 提取特征
feature = extractor.extract_from_bbox(image, bbox)
print(f"特征维度: {feature.shape}")

# 获取模型信息
info = extractor.get_model_info()
print(f"模型信息: {info}")
""")


if __name__ == "__main__":
    download_repvgg_reid_model()