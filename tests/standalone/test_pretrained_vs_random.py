"""测试预训练模型 vs 随机初始化的区别"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import matplotlib.pyplot as plt
from mall_flow.reid.edge_extractor import EdgeReIDExtractor
from mall_flow.reid.service import FeatureExtractor


def test_mobilenet_features():
    """测试MobileNet的ImageNet特征提取能力"""
    print("=== 测试MobileNetV3预训练特征 ===")
    
    # 创建边缘ReID提取器（使用MobileNet预训练）
    edge_extractor = EdgeReIDExtractor(model_type="mobilenet_v3")
    
    # 创建原始ReID提取器（随机初始化CNN）
    original_extractor = FeatureExtractor(device="cpu")
    
    # 创建测试图像
    test_image = np.zeros((600, 800, 3), dtype=np.uint8)
    
    # 人物1: 红色上衣
    cv2.rectangle(test_image, (50, 50), (150, 200), (200, 50, 50), -1)
    cv2.rectangle(test_image, (50, 200), (150, 400), (50, 50, 200), -1)
    
    # 人物2: 绿色上衣
    cv2.rectangle(test_image, (250, 80), (350, 230), (50, 200, 50), -1)
    cv2.rectangle(test_image, (250, 230), (350, 430), (20, 20, 20), -1)
    
    # 人物3: 黄色上衣
    cv2.rectangle(test_image, (450, 50), (550, 200), (200, 200, 50), -1)
    cv2.rectangle(test_image, (450, 200), (550, 400), (200, 200, 200), -1)
    
    bboxes = [
        (50, 50, 150, 400),    # 人物1
        (250, 80, 350, 430),   # 人物2
        (450, 50, 550, 400),   # 人物3
        (60, 60, 140, 390),    # 人物1偏移
    ]
    
    # 测试MobileNet特征
    print("\n1. MobileNetV3 (ImageNet预训练) 特征:")
    edge_features = []
    for i, bbox in enumerate(bboxes):
        feature = edge_extractor.extract_from_bbox(test_image, bbox)
        edge_features.append(feature)
        print(f"   BBox {i}: 均值={feature.mean():.4f}, 标准差={feature.std():.4f}")
    
    # 计算相似度
    print("\n   相似度矩阵:")
    for i in range(len(edge_features)):
        print("   ", end="")
        for j in range(len(edge_features)):
            sim = np.dot(edge_features[i], edge_features[j])
            print(f"{sim:6.3f}", end=" ")
        print()
    
    # 测试原始CNN特征
    print("\n2. 原始CNN (随机初始化) 特征:")
    original_features = []
    for i, bbox in enumerate(bboxes):
        feature = original_extractor.extract_from_bbox(test_image, bbox)
        original_features.append(feature)
        print(f"   BBox {i}: 均值={feature.mean():.4f}, 标准差={feature.std():.4f}")
    
    # 计算相似度
    print("\n   相似度矩阵:")
    for i in range(len(original_features)):
        print("   ", end="")
        for j in range(len(original_features)):
            sim = np.dot(original_features[i], original_features[j])
            print(f"{sim:6.3f}", end=" ")
        print()
    
    # 对比分析
    print("\n=== 对比分析 ===")
    
    # MobileNet区分度
    mobile_same = np.dot(edge_features[0], edge_features[3])
    mobile_diff = np.mean([
        np.dot(edge_features[0], edge_features[1]),
        np.dot(edge_features[0], edge_features[2]),
        np.dot(edge_features[1], edge_features[2])
    ])
    mobile_discrimination = mobile_same - mobile_diff
    
    # 原始CNN区分度
    orig_same = np.dot(original_features[0], original_features[3])
    orig_diff = np.mean([
        np.dot(original_features[0], original_features[1]),
        np.dot(original_features[0], original_features[2]),
        np.dot(original_features[1], original_features[2])
    ])
    orig_discrimination = orig_same - orig_diff
    
    print(f"MobileNetV3预训练:")
    print(f"  同一人物相似度: {mobile_same:.4f}")
    print(f"  不同人物相似度: {mobile_diff:.4f}")
    print(f"  区分度得分: {mobile_discrimination:.4f}")
    
    print(f"\n原始CNN随机初始化:")
    print(f"  同一人物相似度: {orig_same:.4f}")
    print(f"  不同人物相似度: {orig_diff:.4f}")
    print(f"  区分度得分: {orig_discrimination:.4f}")
    
    print(f"\n改善程度: {mobile_discrimination - orig_discrimination:.4f}")


def test_feature_visualization():
    """可视化特征分布"""
    print("\n=== 特征分布可视化 ===")
    
    edge_extractor = EdgeReIDExtractor(model_type="mobilenet_v3")
    original_extractor = FeatureExtractor(device="cpu")
    
    # 创建多样化的测试数据
    test_images = []
    
    # 纯色图像
    for color in [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]:
        img = np.ones((256, 128, 3), dtype=np.uint8)
        img[:, :] = color
        test_images.append(img)
    
    # 随机图像
    for _ in range(4):
        img = np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
        test_images.append(img)
    
    # 提取特征
    edge_features = []
    orig_features = []
    
    for img in test_images:
        edge_feat = edge_extractor.extract_from_bbox(img, (0, 0, 128, 256))
        orig_feat = original_extractor.extract_from_bbox(img, (0, 0, 128, 256))
        
        edge_features.append(edge_feat)
        orig_features.append(orig_feat)
    
    # 绘制特征分布
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # MobileNet特征分布
    edge_features_array = np.array(edge_features)
    ax1.imshow(edge_features_array[:, :64], cmap='coolwarm', aspect='auto')
    ax1.set_title('MobileNetV3 Features (First 64 dims)')
    ax1.set_xlabel('Feature Dimension')
    ax1.set_ylabel('Sample')
    
    # 原始CNN特征分布
    orig_features_array = np.array(orig_features)
    ax2.imshow(orig_features_array[:, :64], cmap='coolwarm', aspect='auto')
    ax2.set_title('Original CNN Features (First 64 dims)')
    ax2.set_xlabel('Feature Dimension')
    ax2.set_ylabel('Sample')
    
    plt.tight_layout()
    plt.savefig('debug/feature_distribution.png')
    print("特征分布图已保存到 debug/feature_distribution.png")
    
    # 计算特征方差
    edge_var = np.var(edge_features_array, axis=0)
    orig_var = np.var(orig_features_array, axis=0)
    
    print(f"\nMobileNet特征方差: 均值={edge_var.mean():.6f}, 最大={edge_var.max():.6f}")
    print(f"原始CNN特征方差: 均值={orig_var.mean():.6f}, 最大={orig_var.max():.6f}")


def test_imagenet_transfer():
    """测试ImageNet预训练的迁移效果"""
    print("\n=== ImageNet预训练迁移效果测试 ===")
    
    # 直接使用MobileNet提取ImageNet特征
    model = models.mobilenet_v3_small(pretrained=True)
    model.eval()
    
    # 获取特征提取部分（去掉分类头）
    feature_extractor = nn.Sequential(*list(model.features))
    
    # 创建测试图像（包含一些ImageNet类别相关的模式）
    test_image = np.zeros((224, 224, 3), dtype=np.uint8)
    
    # 添加一些结构
    cv2.circle(test_image, (112, 112), 50, (255, 0, 0), -1)  # 圆形
    cv2.rectangle(test_image, (50, 50), (100, 100), (0, 255, 0), -1)  # 矩形
    cv2.line(test_image, (0, 0), (224, 224), (0, 0, 255), 5)  # 线条
    
    # 转换为tensor
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(test_image).unsqueeze(0)
    
    # 提取特征
    with torch.no_grad():
        features = feature_extractor(input_tensor)
        features = features.mean([2, 3])  # 全局平均池化
        features = features.numpy().flatten()
    
    print(f"ImageNet特征统计:")
    print(f"  维度: {features.shape}")
    print(f"  均值: {features.mean():.4f}")
    print(f"  标准差: {features.std():.4f}")
    print(f"  非零元素: {np.count_nonzero(np.abs(features) > 0.1)}/{len(features)}")
    
    # 测试不同输入的区分性
    print("\n测试不同输入的特征距离:")
    
    # 创建另一个不同的图像
    test_image2 = np.ones((224, 224, 3), dtype=np.uint8) * 128
    cv2.rectangle(test_image2, (100, 100), (200, 200), (255, 255, 255), -1)
    
    input_tensor2 = transform(test_image2).unsqueeze(0)
    with torch.no_grad():
        features2 = feature_extractor(input_tensor2)
        features2 = features2.mean([2, 3]).numpy().flatten()
    
    # 归一化
    features_norm = features / np.linalg.norm(features)
    features2_norm = features2 / np.linalg.norm(features2)
    
    similarity = np.dot(features_norm, features2_norm)
    print(f"  不同图像的特征相似度: {similarity:.4f}")
    
    print("\n结论:")
    print("- ImageNet预训练提供了更好的初始特征表示")
    print("- 但这些特征是为物体分类优化的，不是为ReID优化的")
    print("- ReID需要专门的预训练（在行人数据集上）")
    print("- 或者需要在ReID任务上微调")


def main():
    """主函数"""
    print("预训练 vs 随机初始化 对比测试")
    print("=" * 50)
    
    Path("debug").mkdir(exist_ok=True)
    
    # 运行测试
    test_mobilenet_features()
    test_feature_visualization()
    test_imagenet_transfer()
    
    print("\n" + "=" * 50)
    print("关键发现:")
    print("1. MobileNetV3使用了ImageNet预训练权重（backbone部分）")
    print("2. 但ReID头部（reid_head）是随机初始化的")
    print("3. ImageNet特征对ReID有一定帮助，但不够理想")
    print("4. 最佳方案：使用ReID专用的预训练模型")


if __name__ == "__main__":
    main()