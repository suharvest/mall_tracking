"""ReID特征提取调试"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from mall_flow.reid.service import FeatureExtractor


def visualize_feature_extraction():
    """可视化特征提取过程"""
    print("=== 特征提取调试 ===")
    
    extractor = FeatureExtractor(device="cpu")
    
    # 创建有明显差异的测试图像
    test_image = np.zeros((600, 800, 3), dtype=np.uint8)
    
    # 在不同位置绘制不同颜色的矩形（模拟不同的人）
    cv2.rectangle(test_image, (100, 100), (200, 400), (255, 0, 0), -1)  # 蓝色人
    cv2.rectangle(test_image, (300, 150), (400, 450), (0, 255, 0), -1)  # 绿色人
    cv2.rectangle(test_image, (500, 100), (600, 400), (0, 0, 255), -1)  # 红色人
    
    # 保存测试图像
    cv2.imwrite("debug/test_reid_image.jpg", test_image)
    print("测试图像已保存到 debug/test_reid_image.jpg")
    
    # 提取不同bbox的特征
    bboxes = [
        (100, 100, 200, 400),  # 蓝色人
        (300, 150, 400, 450),  # 绿色人  
        (500, 100, 600, 400),  # 红色人
        (150, 150, 250, 350),  # 部分蓝色人
        (350, 200, 450, 400),  # 部分绿色人
    ]
    
    features = []
    for i, bbox in enumerate(bboxes):
        feature = extractor.extract_from_bbox(test_image, bbox)
        features.append(feature)
        
        # 显示裁剪的区域
        x1, y1, x2, y2 = bbox
        crop = test_image[y1:y2, x1:x2]
        cv2.imwrite(f"debug/crop_{i}.jpg", crop)
        
        print(f"\nBBox {i}: {bbox}")
        print(f"特征统计 - 均值: {feature.mean():.4f}, 标准差: {feature.std():.4f}")
        print(f"特征范数: {np.linalg.norm(feature):.4f}")
    
    # 计算特征相似度矩阵
    n = len(features)
    similarity_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            similarity_matrix[i, j] = np.dot(features[i], features[j])
    
    print("\n相似度矩阵:")
    print("     ", end="")
    for i in range(n):
        print(f"  {i:4d}", end="")
    print()
    
    for i in range(n):
        print(f"{i:4d}:", end="")
        for j in range(n):
            print(f"{similarity_matrix[i, j]:6.3f}", end="")
        print()
    
    # 保存相似度矩阵热图
    plt.figure(figsize=(8, 6))
    plt.imshow(similarity_matrix, cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar(label='Similarity')
    plt.title('Feature Similarity Matrix')
    plt.xlabel('BBox Index')
    plt.ylabel('BBox Index')
    
    # 添加数值标注
    for i in range(n):
        for j in range(n):
            plt.text(j, i, f'{similarity_matrix[i, j]:.2f}', 
                    ha='center', va='center', 
                    color='white' if abs(similarity_matrix[i, j]) > 0.5 else 'black')
    
    plt.tight_layout()
    plt.savefig("debug/similarity_matrix.png")
    print("\n相似度矩阵热图已保存到 debug/similarity_matrix.png")
    
    # 测试特征的区分性
    print("\n特征区分性测试:")
    print("相同颜色人的相似度:")
    print(f"  蓝色人完整 vs 部分: {similarity_matrix[0, 3]:.4f}")
    print(f"  绿色人完整 vs 部分: {similarity_matrix[1, 4]:.4f}")
    
    print("\n不同颜色人的相似度:")
    print(f"  蓝色 vs 绿色: {similarity_matrix[0, 1]:.4f}")
    print(f"  蓝色 vs 红色: {similarity_matrix[0, 2]:.4f}")
    print(f"  绿色 vs 红色: {similarity_matrix[1, 2]:.4f}")


def test_random_initialization():
    """测试随机初始化的影响"""
    print("\n=== 测试随机初始化 ===")
    
    # 创建两个特征提取器
    extractor1 = FeatureExtractor(device="cpu")
    extractor2 = FeatureExtractor(device="cpu")
    
    # 使用相同的图像和bbox
    test_image = np.random.randint(0, 255, (400, 600, 3), dtype=np.uint8)
    bbox = (100, 100, 200, 300)
    
    # 提取特征
    feature1 = extractor1.extract_from_bbox(test_image, bbox)
    feature2 = extractor2.extract_from_bbox(test_image, bbox)
    
    similarity = np.dot(feature1, feature2)
    print(f"不同模型实例提取的特征相似度: {similarity:.4f}")
    
    # 多次提取测试
    print("\n同一模型多次提取:")
    for i in range(5):
        feature = extractor1.extract_from_bbox(test_image, bbox)
        sim = np.dot(feature1, feature)
        print(f"  第{i+1}次: {sim:.4f}")


if __name__ == "__main__":
    visualize_feature_extraction()
    test_random_initialization()