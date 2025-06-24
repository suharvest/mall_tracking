"""基于OSNet的ReID特征提取器"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Tuple, Optional
import os

from ..utils import get_logger


class OSNetFeatureExtractor:
    """使用OSNet预训练的ReID特征提取器"""
    
    def __init__(self, model_path: Optional[str] = None, device: str = "auto"):
        self.logger = get_logger("osnet_reid")
        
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
        
        # 加载OSNet模型
        self.model = self._load_osnet_model(model_path)
        self.model.eval()
        
        # 图像预处理
        self.transform = self._get_transform()
        
    def _load_osnet_model(self, model_path: Optional[str]) -> nn.Module:
        """加载OSNet模型"""
        
        # 默认权重路径
        if model_path is None:
            model_path = "/Users/harvest/project/mall_tracking/models/reid/osnet_x0_5_msmt17_combineall_256x128.pth"
        
        # 检查权重文件
        if not os.path.exists(model_path):
            self.logger.warning(f"OSNet权重文件不存在: {model_path}")
            return self._create_simple_osnet()
        
        self.logger.info(f"加载OSNet权重: {model_path}")
        
        try:
            # 创建OSNet模型
            model = self._create_osnet_architecture()
            
            # 加载预训练权重
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # 处理不同的权重文件格式
            if isinstance(checkpoint, dict):
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                elif 'model' in checkpoint:
                    state_dict = checkpoint['model']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint
            
            # 清理权重键名
            new_state_dict = {}
            for k, v in state_dict.items():
                # 移除模块前缀
                if k.startswith('module.'):
                    k = k[7:]
                new_state_dict[k] = v
            
            # 加载权重
            model.load_state_dict(new_state_dict, strict=False)
            self.logger.info("成功加载OSNet预训练权重")
            
            return model.to(self.device)
            
        except Exception as e:
            self.logger.error(f"加载OSNet失败: {e}")
            return self._create_simple_osnet()
    
    def _create_osnet_architecture(self) -> nn.Module:
        """创建OSNet架构"""
        
        class OSNet(nn.Module):
            """OSNet-x0.5架构实现"""
            
            def __init__(self, num_classes=512):
                super().__init__()
                
                # Stem层
                self.conv1 = nn.Conv2d(3, 32, 3, stride=1, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(32)
                self.relu = nn.ReLU(inplace=True)
                self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
                
                # Stage 1: OSBlock
                self.stage1 = self._make_stage(32, 96, 2, 2)
                
                # Stage 2: OSBlock 
                self.stage2 = self._make_stage(96, 192, 2, 2)
                
                # Stage 3: OSBlock
                self.stage3 = self._make_stage(192, 384, 2, 2)
                
                # Stage 4: OSBlock
                self.stage4 = self._make_stage(384, 512, 1, 2)
                
                # 全局平均池化
                self.global_avgpool = nn.AdaptiveAvgPool2d(1)
                
                # 特征投影层
                self.fc = nn.Linear(512, num_classes)
                
                # 初始化权重
                self._init_weights()
            
            def _make_stage(self, inplanes, planes, stride, num_blocks):
                """创建OSBlock阶段"""
                layers = []
                
                # 第一个块（可能有下采样）
                layers.append(OSBlock(inplanes, planes, stride))
                
                # 后续块
                for _ in range(1, num_blocks):
                    layers.append(OSBlock(planes, planes, 1))
                
                return nn.Sequential(*layers)
            
            def _init_weights(self):
                """初始化权重"""
                for m in self.modules():
                    if isinstance(m, nn.Conv2d):
                        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    elif isinstance(m, nn.BatchNorm2d):
                        nn.init.constant_(m.weight, 1)
                        nn.init.constant_(m.bias, 0)
                    elif isinstance(m, nn.Linear):
                        nn.init.normal_(m.weight, 0, 0.01)
                        if m.bias is not None:
                            nn.init.constant_(m.bias, 0)
            
            def forward(self, x):
                x = self.conv1(x)
                x = self.bn1(x)
                x = self.relu(x)
                x = self.maxpool(x)
                
                x = self.stage1(x)
                x = self.stage2(x)
                x = self.stage3(x)
                x = self.stage4(x)
                
                x = self.global_avgpool(x)
                x = x.view(x.size(0), -1)
                x = self.fc(x)
                
                return x
        
        return OSNet()
    
    def _create_simple_osnet(self) -> nn.Module:
        """创建简化的OSNet作为备用"""
        self.logger.warning("使用简化的OSNet结构")
        
        class SimpleOSNet(nn.Module):
            def __init__(self):
                super().__init__()
                
                # 简化的特征提取网络
                self.features = nn.Sequential(
                    # Stage 1
                    nn.Conv2d(3, 32, 3, stride=2, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    
                    # Stage 2
                    nn.Conv2d(32, 64, 3, stride=2, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    
                    # Stage 3
                    nn.Conv2d(64, 128, 3, stride=2, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    
                    # Stage 4
                    nn.Conv2d(128, 256, 3, stride=1, padding=1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                    
                    # 全局池化
                    nn.AdaptiveAvgPool2d(1)
                )
                
                self.classifier = nn.Linear(256, 512)
                
            def forward(self, x):
                x = self.features(x)
                x = x.view(x.size(0), -1)
                x = self.classifier(x)
                return x
        
        return SimpleOSNet().to(self.device)
    
    def _get_transform(self):
        """获取图像预处理transform"""
        import torchvision.transforms as T
        
        return T.Compose([
            T.Resize((256, 128)),  # OSNet标准输入尺寸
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
                # BGR to RGB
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
        param_size_mb = param_count * 4 / 1024 / 1024
        
        return {
            "model_type": "OSNet-x0.5",
            "feature_dim": 512,
            "param_count": param_count,
            "param_size_mb": param_size_mb,
            "device": str(self.device)
        }


class OSBlock(nn.Module):
    """OSNet的核心模块：Omni-Scale Block"""
    
    def __init__(self, inplanes, planes, stride=1):
        super().__init__()
        
        # 1x1卷积分支
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(inplanes, planes // 4, 1, bias=False),
            nn.BatchNorm2d(planes // 4),
            nn.ReLU(inplace=True)
        )
        
        # 3x3卷积分支
        self.conv3x3 = nn.Sequential(
            nn.Conv2d(inplanes, planes // 4, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(planes // 4),
            nn.ReLU(inplace=True)
        )
        
        # 5x5卷积分支（用两个3x3代替）
        if stride == 1:
            self.conv5x5 = nn.Sequential(
                nn.Conv2d(inplanes, planes // 4, 3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(planes // 4),
                nn.ReLU(inplace=True),
                nn.Conv2d(planes // 4, planes // 4, 3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(planes // 4),
                nn.ReLU(inplace=True)
            )
        else:
            self.conv5x5 = nn.Sequential(
                nn.Conv2d(inplanes, planes // 4, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(planes // 4),
                nn.ReLU(inplace=True)
            )
        
        # 最大池化分支
        if stride == 1:
            self.maxpool_branch = nn.Sequential(
                nn.MaxPool2d(3, stride=1, padding=1),
                nn.Conv2d(inplanes, planes // 4, 1, bias=False),
                nn.BatchNorm2d(planes // 4),
                nn.ReLU(inplace=True)
            )
        else:
            self.maxpool_branch = nn.Sequential(
                nn.MaxPool2d(3, stride=stride, padding=1),
                nn.Conv2d(inplanes, planes // 4, 1, bias=False),
                nn.BatchNorm2d(planes // 4),
                nn.ReLU(inplace=True)
            )
        
        # 下采样
        self.downsample = None
        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes)
            )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        identity = x
        
        # 四个分支
        out1 = self.conv1x1(x)
        out2 = self.conv3x3(x)
        out3 = self.conv5x5(x)
        out4 = self.maxpool_branch(x)
        
        # 拼接所有分支
        out = torch.cat([out1, out2, out3, out4], 1)
        
        # 残差连接
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


def download_osnet_model():
    """下载OSNet模型的指南"""
    
    models_dir = "models/reid"
    os.makedirs(models_dir, exist_ok=True)
    
    print("=== OSNet ReID模型下载指南 ===")
    print()
    print("OSNet是专门为行人重识别设计的高效网络")
    print()
    print("模型下载选项：")
    print()
    print("1. 官方GitHub:")
    print("   https://github.com/KaiyangZhou/deep-person-reid")
    print("   Models: osnet_x0_25, osnet_x0_5, osnet_x0_75, osnet_x1_0")
    print()
    print("2. 预训练权重:")
    print("   - ImageNet预训练: osnet_x0_5_imagenet.pth")
    print("   - Market-1501: osnet_x0_5_market1501.pth")
    print("   - DukeMTMC: osnet_x0_5_dukemtmcreid.pth")
    print()
    print("3. 模型特点:")
    print("   - OSNet-x0.5: ~1.3M参数，适合边缘设备")
    print("   - 多尺度特征融合")
    print("   - 优秀的ReID性能")
    print()
    print("使用示例:")
    print("""
from mall_flow.reid.osnet_extractor import OSNetFeatureExtractor

# 使用OSNet模型
extractor = OSNetFeatureExtractor(
    model_path="/path/to/osnet_x0_5_imagenet.pth",
    device="cpu"
)

# 提取特征
feature = extractor.extract_from_bbox(image, bbox)
print(f"特征维度: {feature.shape}")
""")


if __name__ == "__main__":
    download_osnet_model()