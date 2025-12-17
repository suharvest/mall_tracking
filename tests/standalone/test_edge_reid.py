"""边缘ReID模型测试脚本"""

import time
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# 添加项目路径
sys.path.append(str(Path(__file__).parent.parent.parent))

from mall_flow.reid.edge_extractor import EdgeReIDExtractor, EdgeReIDQuantized, benchmark_edge_models


def test_edge_model_accuracy():
    """测试边缘模型的特征区分能力"""
    print("=== 边缘模型准确性测试 ===")
    
    # 创建不同的模型
    models = {
        "MobileNetV3": EdgeReIDExtractor("mobilenet_v3"),
        "ShuffleNetV2": EdgeReIDExtractor("shufflenet_v2"),
        "OSNet-AIN": EdgeReIDExtractor("osnet_ain"),
        "MobileNetV3-量化": EdgeReIDQuantized("mobilenet_v3")
    }
    
    # 创建测试图像
    test_image = create_test_image()
    
    # 测试bbox
    bboxes = [
        (50, 50, 150, 350),    # 蓝色人
        (200, 80, 300, 380),   # 绿色人
        (350, 50, 450, 350),   # 红色人
        (75, 75, 175, 325),    # 蓝色人部分重叠
    ]
    
    results = {}
    
    for model_name, extractor in models.items():
        print(f"\n测试 {model_name}:")
        
        # 提取特征
        features = []
        extraction_times = []
        
        for i, bbox in enumerate(bboxes):
            start_time = time.time()
            feature = extractor.extract_from_bbox(test_image, bbox)
            extraction_time = time.time() - start_time
            
            features.append(feature)
            extraction_times.append(extraction_time)
            
            print(f"  BBox {i}: 提取时间 {extraction_time*1000:.2f}ms")
        
        # 计算相似度矩阵
        similarity_matrix = compute_similarity_matrix(features)
        
        # 评估特征质量
        quality_score = evaluate_feature_quality(similarity_matrix)
        
        results[model_name] = {
            "features": features,
            "similarity_matrix": similarity_matrix,
            "avg_extraction_time": np.mean(extraction_times) * 1000,
            "quality_score": quality_score
        }
        
        print(f"  平均提取时间: {results[model_name]['avg_extraction_time']:.2f}ms")
        print(f"  特征质量分数: {quality_score:.3f}")
        
        # 打印相似度
        print("  相似度矩阵:")
        for i in range(len(features)):
            print("    ", end="")
            for j in range(len(features)):
                print(f"{similarity_matrix[i,j]:.3f} ", end="")
            print()
    
    # 生成对比图表
    plot_model_comparison(results)
    
    return results


def create_test_image():
    """创建测试图像"""
    image = np.zeros((500, 600, 3), dtype=np.uint8)
    
    # 绘制不同颜色的矩形（模拟不同的人）
    cv2.rectangle(image, (50, 50), (150, 350), (255, 100, 100), -1)   # 蓝色人
    cv2.rectangle(image, (200, 80), (300, 380), (100, 255, 100), -1)  # 绿色人
    cv2.rectangle(image, (350, 50), (450, 350), (100, 100, 255), -1)  # 红色人
    
    # 添加一些纹理和细节
    cv2.rectangle(image, (70, 150), (130, 200), (200, 150, 150), -1)  # 蓝色人的衣服
    cv2.rectangle(image, (220, 180), (280, 230), (150, 200, 150), -1) # 绿色人的衣服
    cv2.rectangle(image, (370, 160), (430, 210), (150, 150, 200), -1) # 红色人的衣服
    
    # 添加噪声
    noise = np.random.randint(0, 30, image.shape, dtype=np.uint8)
    image = cv2.add(image, noise)
    
    return image


def compute_similarity_matrix(features):
    """计算特征相似度矩阵"""
    n = len(features)
    similarity_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            similarity_matrix[i, j] = np.dot(features[i], features[j])
    
    return similarity_matrix


def evaluate_feature_quality(similarity_matrix):
    """评估特征质量
    
    好的特征应该满足：
    1. 相同对象的相似度高
    2. 不同对象的相似度低
    3. 对角线元素为1（归一化）
    """
    n = similarity_matrix.shape[0]
    
    # 对角线应该全为1
    diagonal_score = np.mean(np.diag(similarity_matrix))
    
    # 同类相似度（假设0和3是同一人）
    same_class_sim = similarity_matrix[0, 3]
    
    # 不同类相似度
    diff_class_sims = [
        similarity_matrix[0, 1], similarity_matrix[0, 2],
        similarity_matrix[1, 2], similarity_matrix[1, 3],
        similarity_matrix[2, 3]
    ]
    avg_diff_class_sim = np.mean(diff_class_sims)
    
    # 计算区分性分数（同类相似度高，异类相似度低）
    discriminative_score = same_class_sim - avg_diff_class_sim
    
    # 综合分数
    quality_score = 0.3 * diagonal_score + 0.7 * discriminative_score
    
    return quality_score


def plot_model_comparison(results):
    """绘制模型对比图表"""
    models = list(results.keys())
    extraction_times = [results[model]["avg_extraction_time"] for model in models]
    quality_scores = [results[model]["quality_score"] for model in models]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 提取时间对比
    ax1.bar(models, extraction_times, color=['skyblue', 'lightgreen', 'salmon', 'orange'])
    ax1.set_title('平均特征提取时间')
    ax1.set_ylabel('时间 (ms)')
    ax1.tick_params(axis='x', rotation=45)
    
    # 在每个柱子上显示数值
    for i, v in enumerate(extraction_times):
        ax1.text(i, v + 0.1, f'{v:.1f}', ha='center', va='bottom')
    
    # 特征质量对比
    ax2.bar(models, quality_scores, color=['skyblue', 'lightgreen', 'salmon', 'orange'])
    ax2.set_title('特征质量分数')
    ax2.set_ylabel('质量分数')
    ax2.tick_params(axis='x', rotation=45)
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.7)
    
    # 在每个柱子上显示数值
    for i, v in enumerate(quality_scores):
        ax2.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('debug/edge_model_comparison.png', dpi=150, bbox_inches='tight')
    print("\n对比图表已保存到 debug/edge_model_comparison.png")


def test_real_time_performance():
    """测试实时性能"""
    print("\n=== 实时性能测试 ===")
    
    extractor = EdgeReIDQuantized("mobilenet_v3")
    
    # 创建视频流模拟
    test_image = create_test_image()
    test_bbox = (50, 50, 150, 350)
    
    # 预热
    for _ in range(10):
        extractor.extract_from_bbox(test_image, test_bbox)
    
    # 性能测试
    num_frames = 100
    start_time = time.time()
    
    for i in range(num_frames):
        feature = extractor.extract_from_bbox(test_image, test_bbox)
        
        if i % 20 == 0:
            print(f"处理进度: {i}/{num_frames}")
    
    total_time = time.time() - start_time
    fps = num_frames / total_time
    avg_time = total_time / num_frames * 1000
    
    print(f"\n性能结果:")
    print(f"总处理时间: {total_time:.2f}秒")
    print(f"平均处理时间: {avg_time:.2f}ms")
    print(f"处理帧率: {fps:.1f} FPS")
    
    # 获取详细统计
    stats = extractor.get_performance_stats()
    print(f"模型统计: {stats}")
    
    # 评估是否满足实时要求
    target_fps = 30
    if fps >= target_fps:
        print(f"✅ 满足实时要求 (目标: {target_fps} FPS)")
    else:
        print(f"❌ 不满足实时要求 (目标: {target_fps} FPS)")


def test_memory_usage():
    """测试内存使用"""
    print("\n=== 内存使用测试 ===")
    
    try:
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        
        # 初始内存
        initial_memory = process.memory_info().rss / 1024 / 1024
        print(f"初始内存: {initial_memory:.1f} MB")
        
        # 创建模型
        extractor = EdgeReIDQuantized("mobilenet_v3")
        model_memory = process.memory_info().rss / 1024 / 1024
        print(f"加载模型后: {model_memory:.1f} MB (+{model_memory-initial_memory:.1f} MB)")
        
        # 运行推理
        test_image = create_test_image()
        test_bbox = (50, 50, 150, 350)
        
        for i in range(100):
            feature = extractor.extract_from_bbox(test_image, test_bbox)
            
            if i % 25 == 0:
                current_memory = process.memory_info().rss / 1024 / 1024
                print(f"推理{i}次后: {current_memory:.1f} MB")
        
        final_memory = process.memory_info().rss / 1024 / 1024
        print(f"最终内存: {final_memory:.1f} MB")
        
        # 检查内存泄漏
        memory_increase = final_memory - model_memory
        if memory_increase > 50:  # 50MB
            print(f"⚠️  可能存在内存泄漏: +{memory_increase:.1f} MB")
        else:
            print(f"✅ 内存使用正常: +{memory_increase:.1f} MB")
            
    except ImportError:
        print("需要安装psutil: pip install psutil")


def test_edge_deployment_compatibility():
    """测试边缘部署兼容性"""
    print("\n=== 边缘部署兼容性测试 ===")
    
    # 测试不同设备
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        devices.append("mps")
    
    for device in devices:
        print(f"\n测试设备: {device}")
        
        try:
            extractor = EdgeReIDExtractor("mobilenet_v3", device=device)
            
            # 简单推理测试
            test_image = create_test_image()
            test_bbox = (50, 50, 150, 350)
            
            start_time = time.time()
            feature = extractor.extract_from_bbox(test_image, test_bbox)
            inference_time = time.time() - start_time
            
            print(f"  推理时间: {inference_time*1000:.2f}ms")
            print(f"  特征形状: {feature.shape}")
            print(f"  特征范数: {np.linalg.norm(feature):.4f}")
            print(f"  ✅ {device} 设备兼容")
            
        except Exception as e:
            print(f"  ❌ {device} 设备不兼容: {e}")


def main():
    """主测试函数"""
    print("边缘ReID模型测试")
    print("=" * 50)
    
    # 创建调试目录
    Path("debug").mkdir(exist_ok=True)
    
    # 运行所有测试
    test_edge_deployment_compatibility()
    test_memory_usage()
    test_real_time_performance()
    results = test_edge_model_accuracy()
    
    print("\n" + "=" * 50)
    print("边缘ReID基准测试")
    benchmark_edge_models()
    
    print("\n" + "=" * 50)
    print("测试完成！")
    
    # 推荐配置
    print("\n推荐边缘部署配置：")
    print("- 模型: MobileNetV3 + 量化")
    print("- 输入尺寸: 128x64")
    print("- 批处理大小: 1")
    print("- 内存限制: 500MB")
    print("- 预期性能: ~20ms推理时间, 可达30+ FPS")


if __name__ == "__main__":
    import torch
    main()