"""边缘设备优化的ReID特征提取器"""

import torch
import torch.nn as nn
import torchvision.transforms as T
import numpy as np
import cv2
from typing import Tuple, Optional
import os
import time

from ..utils import get_logger


class EdgeReIDExtractor:
    """边缘设备优化的ReID特征提取器"""
    
    def __init__(self, model_type: str = "mobilenet_v3", model_path: Optional[str] = None, device: str = "cpu"):
        self.logger = get_logger("edge_reid")
        
        # 边缘设备通常使用CPU
        self.device = torch.device(device)
        self.logger.info(f"边缘设备使用: {self.device}")
        
        # 加载轻量级模型
        self.model = self._load_edge_model(model_type, model_path)
        self.model.eval()
        
        # 优化推理设置
        if device == "cpu":
            torch.set_num_threads(2)  # 限制CPU线程数
        
        # 轻量级预处理
        self.transform = T.Compose([
            T.Resize((128, 64)),  # 更小的输入尺寸
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # 性能监控
        self.inference_times = []
        
    def _load_edge_model(self, model_type: str, model_path: Optional[str]) -> nn.Module:
        """加载边缘设备优化模型"""
        
        if model_type == "mobilenet_v3":
            return self._create_mobilenet_reid(model_path)
        elif model_type == "shufflenet_v2":
            return self._create_shufflenet_reid(model_path)
        elif model_type == "osnet_ain":
            return self._create_osnet_ain(model_path)
        else:
            return self._create_mobilenet_reid(model_path)  # 默认使用MobileNet
    
    def _create_mobilenet_reid(self, model_path: Optional[str]) -> nn.Module:
        """创建MobileNetV3 ReID模型"""
        
        class MobileNetV3ReID(nn.Module):
            def __init__(self):
                super().__init__()
                
                # 使用预训练的MobileNetV3作为backbone
                import torchvision.models as models
                self.backbone = models.mobilenet_v3_small(pretrained=True)
                
                # 移除分类层
                self.backbone.classifier = nn.Identity()
                
                # 添加ReID头部
                self.reid_head = nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Linear(576, 256),  # MobileNetV3-small特征维度
                    nn.BatchNorm1d(256),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.5),
                    nn.Linear(256, 256)  # 最终特征维度
                )
                
            def forward(self, x):
                # Backbone特征提取
                features = self.backbone.features(x)
                # ReID特征
                reid_features = self.reid_head(features)
                return reid_features
        
        model = MobileNetV3ReID()
        
        if model_path and os.path.exists(model_path):
            self.logger.info(f"加载MobileNet ReID权重: {model_path}")
            checkpoint = torch.load(model_path, map_location=self.device)
            model.load_state_dict(checkpoint)
        else:
            self.logger.warning("使用随机初始化的MobileNet模型")
        
        return model.to(self.device)
    
    def _create_shufflenet_reid(self, model_path: Optional[str]) -> nn.Module:
        """创建ShuffleNetV2 ReID模型"""
        
        class ShuffleNetV2ReID(nn.Module):
            def __init__(self):
                super().__init__()
                
                import torchvision.models as models
                self.backbone = models.shufflenet_v2_x0_5(pretrained=True)
                
                # 移除分类层
                self.backbone.fc = nn.Identity()
                
                # ReID头部
                self.reid_head = nn.Sequential(
                    nn.Linear(192, 256),  # ShuffleNetV2-0.5x特征维度
                    nn.BatchNorm1d(256),
                    nn.ReLU(inplace=True),
                    nn.Linear(256, 256)
                )
                
            def forward(self, x):
                features = self.backbone(x)
                reid_features = self.reid_head(features)
                return reid_features
        
        model = ShuffleNetV2ReID()
        
        if model_path and os.path.exists(model_path):
            self.logger.info(f"加载ShuffleNet ReID权重: {model_path}")
            checkpoint = torch.load(model_path, map_location=self.device)
            model.load_state_dict(checkpoint)
        
        return model.to(self.device)
    
    def _create_osnet_ain(self, model_path: Optional[str]) -> nn.Module:
        """创建OSNet-AIN轻量级模型"""
        
        class OSNetAIN(nn.Module):
            """简化的OSNet-AIN实现"""
            
            def __init__(self):
                super().__init__()
                
                # 轻量级卷积块
                self.conv1 = nn.Sequential(
                    nn.Conv2d(3, 32, 3, stride=2, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True)
                )
                
                # 深度可分离卷积
                self.dw_conv1 = self._make_dw_conv(32, 64, 2)
                self.dw_conv2 = self._make_dw_conv(64, 128, 2)
                self.dw_conv3 = self._make_dw_conv(128, 256, 2)
                
                # 全局平均池化
                self.gap = nn.AdaptiveAvgPool2d(1)
                
                # 特征映射
                self.fc = nn.Sequential(
                    nn.Linear(256, 512),
                    nn.BatchNorm1d(512),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.3)
                )
                
            def _make_dw_conv(self, in_channels, out_channels, stride):
                """深度可分离卷积块"""
                return nn.Sequential(
                    # 深度卷积
                    nn.Conv2d(in_channels, in_channels, 3, stride=stride, 
                             padding=1, groups=in_channels),
                    nn.BatchNorm2d(in_channels),
                    nn.ReLU(inplace=True),
                    # 点卷积
                    nn.Conv2d(in_channels, out_channels, 1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
                
            def forward(self, x):
                x = self.conv1(x)
                x = self.dw_conv1(x)
                x = self.dw_conv2(x)
                x = self.dw_conv3(x)
                
                x = self.gap(x)
                x = x.view(x.size(0), -1)
                x = self.fc(x)
                
                return x
        
        model = OSNetAIN()
        
        if model_path and os.path.exists(model_path):
            self.logger.info(f"加载OSNet-AIN权重: {model_path}")
            checkpoint = torch.load(model_path, map_location=self.device)
            model.load_state_dict(checkpoint)
        
        return model.to(self.device)
    
    def extract_from_bbox(
        self, 
        image: np.ndarray, 
        bbox: Tuple[float, float, float, float]
    ) -> np.ndarray:
        """从边界框提取特征（优化版）"""
        start_time = time.time()
        
        try:
            x1, y1, x2, y2 = map(int, bbox)
            
            # 快速边界检查
            h, w = image.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if x2 <= x1 or y2 <= y1:
                return self._get_zero_features()
            
            # 裁剪
            person_crop = image[y1:y2, x1:x2]
            
            # 快速resize（使用线性插值）
            person_crop = cv2.resize(person_crop, (64, 128), interpolation=cv2.INTER_LINEAR)
            
            # 转换为tensor（避免PIL转换开销）
            if person_crop.dtype != np.uint8:
                person_crop = person_crop.astype(np.uint8)
            
            # 直接numpy到tensor转换
            input_tensor = torch.from_numpy(person_crop).float().permute(2, 0, 1) / 255.0
            
            # 快速归一化
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            input_tensor = (input_tensor - mean) / std
            
            input_tensor = input_tensor.unsqueeze(0).to(self.device)
            
            # 推理
            with torch.no_grad():
                features = self.model(input_tensor)
                
                # L2归一化
                features = torch.nn.functional.normalize(features, p=2, dim=1)
                features = features.cpu().numpy().flatten()
                
                # 确保512维兼容性
                if len(features) < 512:
                    features = np.pad(features, (0, 512 - len(features)), mode='constant')
                else:
                    features = features[:512]
                
                # 记录推理时间
                inference_time = time.time() - start_time
                self.inference_times.append(inference_time)
                
                # 保持最近100次记录
                if len(self.inference_times) > 100:
                    self.inference_times = self.inference_times[-100:]
                
                return features.astype(np.float32)
                
        except Exception as e:
            self.logger.error(f"边缘特征提取失败: {e}")
            return self._get_zero_features()
    
    def extract_from_jpeg(
        self, 
        jpeg_data: bytes, 
        bbox: Tuple[float, float, float, float]
    ) -> np.ndarray:
        """从JPEG数据提取特征（边缘优化版）"""
        try:
            # 快速JPEG解码
            nparr = np.frombuffer(jpeg_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return self._get_zero_features()
            
            # 直接使用BGR（避免颜色空间转换）
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            return self.extract_from_bbox(image, bbox)
            
        except Exception as e:
            self.logger.error(f"JPEG特征提取失败: {e}")
            return self._get_zero_features()
    
    def get_performance_stats(self) -> dict:
        """获取性能统计"""
        if not self.inference_times:
            return {"avg_time": 0, "fps": 0, "total_inferences": 0}
        
        avg_time = np.mean(self.inference_times)
        fps = 1.0 / avg_time if avg_time > 0 else 0
        
        return {
            "avg_inference_time_ms": avg_time * 1000,
            "fps": fps,
            "total_inferences": len(self.inference_times),
            "min_time_ms": min(self.inference_times) * 1000,
            "max_time_ms": max(self.inference_times) * 1000
        }
    
    def optimize_for_inference(self):
        """针对推理优化模型"""
        # 图优化
        if hasattr(torch.jit, 'optimize_for_inference'):
            self.model = torch.jit.optimize_for_inference(torch.jit.script(self.model))
            self.logger.info("应用JIT推理优化")
        
        # 内存优化
        if self.device.type == 'cpu':
            # 启用CPU优化
            torch.set_num_threads(1)  # 单线程推理
            self.logger.info("启用CPU单线程优化")
    
    def _get_zero_features(self) -> np.ndarray:
        """返回零特征向量"""
        return np.zeros(512, dtype=np.float32)


class EdgeReIDQuantized(EdgeReIDExtractor):
    """量化版本的边缘ReID提取器"""
    
    def __init__(self, model_type: str = "mobilenet_v3", model_path: Optional[str] = None):
        super().__init__(model_type, model_path, device="cpu")
        
        # 应用动态量化
        self.model = torch.quantization.quantize_dynamic(
            self.model, 
            {nn.Linear, nn.Conv2d}, 
            dtype=torch.qint8
        )
        
        self.logger.info("应用INT8动态量化")
    
    def get_model_size(self) -> float:
        """获取模型大小（MB）"""
        param_size = 0
        buffer_size = 0
        
        for param in self.model.parameters():
            param_size += param.nelement() * param.element_size()
        
        for buffer in self.model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        size_mb = (param_size + buffer_size) / 1024 / 1024
        return size_mb


def benchmark_edge_models():
    """边缘模型性能基准测试"""
    print("=== 边缘ReID模型基准测试 ===")
    
    models = {
        "MobileNetV3": EdgeReIDExtractor("mobilenet_v3"),
        "ShuffleNetV2": EdgeReIDExtractor("shufflenet_v2"), 
        "OSNet-AIN": EdgeReIDExtractor("osnet_ain"),
        "MobileNetV3-量化": EdgeReIDQuantized("mobilenet_v3")
    }
    
    # 创建测试数据
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    test_bbox = (100, 100, 200, 400)
    
    print(f"{'模型':<15} {'推理时间(ms)':<12} {'FPS':<8} {'模型大小(MB)':<12}")
    print("-" * 55)
    
    for name, extractor in models.items():
        # 预热
        for _ in range(5):
            extractor.extract_from_bbox(test_image, test_bbox)
        
        # 性能测试
        start_time = time.time()
        for _ in range(50):
            features = extractor.extract_from_bbox(test_image, test_bbox)
        end_time = time.time()
        
        avg_time = (end_time - start_time) / 50
        fps = 1.0 / avg_time
        
        # 模型大小
        if hasattr(extractor, 'get_model_size'):
            model_size = extractor.get_model_size()
        else:
            model_size = 0
        
        print(f"{name:<15} {avg_time*1000:<12.2f} {fps:<8.1f} {model_size:<12.1f}")
        
        # 特征质量检查
        sim = np.dot(features, features)
        print(f"  特征归一化检查: {sim:.4f}")


if __name__ == "__main__":
    benchmark_edge_models()