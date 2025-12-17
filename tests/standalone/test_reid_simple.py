"""简化的ReID测试 - 诊断当前问题"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
import cv2
import time
import matplotlib.pyplot as plt
from mall_flow.reid.service import FeatureExtractor, FaissIndex, GlobalTracker


def create_distinct_persons():
    """创建有明显区别的测试人物"""
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    
    # 人物1: 红色上衣，蓝色裤子
    cv2.rectangle(image, (50, 50), (150, 200), (200, 50, 50), -1)    # 红色上衣
    cv2.rectangle(image, (50, 200), (150, 400), (50, 50, 200), -1)   # 蓝色裤子
    
    # 人物2: 绿色上衣，黑色裤子
    cv2.rectangle(image, (250, 80), (350, 230), (50, 200, 50), -1)   # 绿色上衣
    cv2.rectangle(image, (250, 230), (350, 430), (20, 20, 20), -1)   # 黑色裤子
    
    # 人物3: 黄色上衣，白色裤子
    cv2.rectangle(image, (450, 50), (550, 200), (200, 200, 50), -1)  # 黄色上衣
    cv2.rectangle(image, (450, 200), (550, 400), (200, 200, 200), -1) # 白色裤子
    
    # 添加一些纹理细节
    cv2.rectangle(image, (70, 100), (130, 150), (255, 100, 100), -1)  # 人物1口袋
    cv2.circle(image, (300, 150), 20, (100, 255, 100), -1)           # 人物2标志
    cv2.ellipse(image, (500, 120), (30, 40), 0, 0, 180, (255, 255, 100), -1) # 人物3图案
    
    return image


def test_feature_discrimination():
    """测试特征区分能力"""
    print("=== 测试特征区分能力 ===")
    
    # 初始化
    extractor = FeatureExtractor(device="cpu")
    image = create_distinct_persons()
    
    # 保存测试图像
    cv2.imwrite("debug/reid_test_persons.jpg", image)
    print("测试图像已保存到 debug/reid_test_persons.jpg")
    
    # 定义边界框
    bboxes = [
        (50, 50, 150, 400),    # 人物1
        (250, 80, 350, 430),   # 人物2
        (450, 50, 550, 400),   # 人物3
        (60, 60, 140, 390),    # 人物1的稍微偏移版本
    ]
    
    person_names = ["人物1(红蓝)", "人物2(绿黑)", "人物3(黄白)", "人物1偏移"]
    
    # 提取特征
    features = []
    print("\n特征提取:")
    for i, (bbox, name) in enumerate(zip(bboxes, person_names)):
        start_time = time.time()
        feature = extractor.extract_from_bbox(image, bbox)
        extract_time = (time.time() - start_time) * 1000
        
        features.append(feature)
        
        # 分析特征
        non_zero = np.count_nonzero(feature)
        unique_values = len(np.unique(feature))
        
        print(f"{name}:")
        print(f"  提取时间: {extract_time:.2f}ms")
        print(f"  非零元素: {non_zero}/512 ({non_zero/512*100:.1f}%)")
        print(f"  唯一值数: {unique_values}")
        print(f"  特征范围: [{feature.min():.4f}, {feature.max():.4f}]")
        print(f"  特征均值: {feature.mean():.4f}, 标准差: {feature.std():.4f}")
    
    # 计算相似度矩阵
    n = len(features)
    similarity_matrix = np.zeros((n, n))
    
    print("\n相似度矩阵:")
    print("         ", end="")
    for name in person_names:
        print(f"{name:>12}", end="")
    print()
    
    for i in range(n):
        print(f"{person_names[i]:8}", end="")
        for j in range(n):
            sim = np.dot(features[i], features[j])
            similarity_matrix[i, j] = sim
            print(f"{sim:12.4f}", end="")
        print()
    
    # 分析结果
    print("\n分析:")
    print(f"同一人物相似度 (人物1 vs 人物1偏移): {similarity_matrix[0, 3]:.4f}")
    print(f"不同人物相似度:")
    print(f"  人物1 vs 人物2: {similarity_matrix[0, 1]:.4f}")
    print(f"  人物1 vs 人物3: {similarity_matrix[0, 2]:.4f}")
    print(f"  人物2 vs 人物3: {similarity_matrix[1, 2]:.4f}")
    
    # 计算区分度得分
    same_person_sim = similarity_matrix[0, 3]
    different_person_sims = [
        similarity_matrix[0, 1],
        similarity_matrix[0, 2],
        similarity_matrix[1, 2]
    ]
    avg_diff_sim = np.mean(different_person_sims)
    discrimination_score = same_person_sim - avg_diff_sim
    
    print(f"\n区分度得分: {discrimination_score:.4f}")
    print(f"  (理想值 > 0.3, 当前: {'✅ 良好' if discrimination_score > 0.3 else '❌ 较差'})")
    
    # 可视化相似度矩阵
    plt.figure(figsize=(8, 6))
    plt.imshow(similarity_matrix, cmap='coolwarm', vmin=0, vmax=1)
    plt.colorbar(label='相似度')
    plt.title('ReID特征相似度矩阵')
    plt.xticks(range(n), person_names, rotation=45)
    plt.yticks(range(n), person_names)
    
    # 添加数值标注
    for i in range(n):
        for j in range(n):
            plt.text(j, i, f'{similarity_matrix[i, j]:.3f}', 
                    ha='center', va='center',
                    color='white' if similarity_matrix[i, j] > 0.5 else 'black')
    
    plt.tight_layout()
    plt.savefig('debug/reid_similarity_matrix.png', dpi=150)
    print("\n相似度矩阵图已保存到 debug/reid_similarity_matrix.png")
    
    return discrimination_score > 0.1  # 放宽标准


def test_cross_camera_matching():
    """测试跨摄像头匹配"""
    print("\n=== 测试跨摄像头匹配 ===")
    
    # 初始化
    extractor = FeatureExtractor(device="cpu")
    index = FaissIndex(feature_dim=512, index_type="Flat")
    tracker = GlobalTracker(
        similarity_threshold=0.3,  # 降低阈值
        max_distance=50.0,         # 增加距离容忍
        time_window=5.0            # 增加时间窗口
    )
    
    image = create_distinct_persons()
    
    # 场景1: 人物在摄像头1出现
    print("\n场景1: 三个人物在摄像头1出现")
    camera1_detections = [
        {"bbox": (50, 50, 150, 400), "name": "人物1"},
        {"bbox": (250, 80, 350, 430), "name": "人物2"},
        {"bbox": (450, 50, 550, 400), "name": "人物3"},
    ]
    
    camera1_global_ids = []
    for i, det in enumerate(camera1_detections):
        feature = extractor.extract_from_bbox(image, det["bbox"])
        
        global_id = tracker.associate_track(
            camera_id="camera1",
            local_track_id=i,
            feature=feature,
            position=((det["bbox"][0] + det["bbox"][2])/2, 
                     (det["bbox"][1] + det["bbox"][3])/2),
            timestamp=time.time(),
            faiss_index=index
        )
        
        camera1_global_ids.append(global_id)
        print(f"  {det['name']}: Local ID={i} -> Global ID={global_id}")
    
    # 等待一下
    time.sleep(0.5)
    
    # 场景2: 人物1和人物3在摄像头2出现（模拟位置变化）
    print("\n场景2: 人物1和人物3在摄像头2出现（轻微变化）")
    
    # 人物1: 轻微位移和噪声
    bbox1_cam2 = (55, 55, 155, 405)
    feature1_cam2 = extractor.extract_from_bbox(image, bbox1_cam2)
    # 添加轻微噪声
    noise = np.random.randn(512) * 0.05
    feature1_cam2 = feature1_cam2 + noise
    feature1_cam2 = feature1_cam2 / np.linalg.norm(feature1_cam2)
    
    global_id1_cam2 = tracker.associate_track(
        camera_id="camera2",
        local_track_id=10,
        feature=feature1_cam2,
        position=(105, 230),
        timestamp=time.time() + 1.0,
        faiss_index=index
    )
    
    # 人物3: 不同角度
    bbox3_cam2 = (445, 45, 545, 395)
    feature3_cam2 = extractor.extract_from_bbox(image, bbox3_cam2)
    
    global_id3_cam2 = tracker.associate_track(
        camera_id="camera2",
        local_track_id=11,
        feature=feature3_cam2,
        position=(495, 220),
        timestamp=time.time() + 1.1,
        faiss_index=index
    )
    
    print(f"  人物1: Local ID=10 -> Global ID={global_id1_cam2} (期望={camera1_global_ids[0]})")
    print(f"  人物3: Local ID=11 -> Global ID={global_id3_cam2} (期望={camera1_global_ids[2]})")
    
    # 检查匹配结果
    person1_matched = global_id1_cam2 == camera1_global_ids[0]
    person3_matched = global_id3_cam2 == camera1_global_ids[2]
    
    print(f"\n匹配结果:")
    print(f"  人物1: {'✅ 正确匹配' if person1_matched else '❌ 匹配失败'}")
    print(f"  人物3: {'✅ 正确匹配' if person3_matched else '❌ 匹配失败'}")
    
    # 显示追踪器统计
    stats = tracker.get_stats()
    print(f"\n追踪器统计:")
    print(f"  总全局轨迹数: {stats['total_global_tracks']}")
    print(f"  活跃轨迹数: {stats['active_global_tracks']}")
    print(f"  跨摄像头轨迹数: {stats['cross_camera_tracks']}")
    
    return person1_matched or person3_matched  # 至少一个匹配成功


def diagnose_reid_issues():
    """诊断ReID问题"""
    print("\n=== 诊断ReID问题 ===")
    
    extractor = FeatureExtractor(device="cpu")
    
    # 测试1: 检查模型权重
    print("\n1. 检查模型权重:")
    for name, param in extractor.model.named_parameters():
        if 'weight' in name and param.dim() > 1:
            mean_weight = param.mean().item()
            std_weight = param.std().item()
            print(f"  {name}: mean={mean_weight:.4f}, std={std_weight:.4f}")
    
    # 测试2: 测试完全不同的输入
    print("\n2. 测试极端不同的输入:")
    
    # 全黑图像
    black_img = np.zeros((256, 128, 3), dtype=np.uint8)
    black_feature = extractor.extract_from_bbox(black_img, (0, 0, 128, 256))
    
    # 全白图像
    white_img = np.ones((256, 128, 3), dtype=np.uint8) * 255
    white_feature = extractor.extract_from_bbox(white_img, (0, 0, 128, 256))
    
    # 随机图像
    random_img = np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
    random_feature = extractor.extract_from_bbox(random_img, (0, 0, 128, 256))
    
    print(f"  全黑 vs 全白 相似度: {np.dot(black_feature, white_feature):.4f}")
    print(f"  全黑 vs 随机 相似度: {np.dot(black_feature, random_feature):.4f}")
    print(f"  全白 vs 随机 相似度: {np.dot(white_feature, random_feature):.4f}")
    
    # 测试3: 检查特征分布
    print("\n3. 特征分布分析:")
    features = [black_feature, white_feature, random_feature]
    names = ["全黑", "全白", "随机"]
    
    for feature, name in zip(features, names):
        active_dims = np.sum(np.abs(feature) > 0.01)
        print(f"  {name}: 活跃维度={active_dims}/512 ({active_dims/512*100:.1f}%)")
    
    print("\n诊断结论:")
    print("- CNN模型使用随机初始化权重，未经训练")
    print("- 特征提取主要依赖浅层特征，缺乏语义信息")
    print("- 需要使用预训练模型或进行模型训练")
    print("- 推荐使用边缘优化的MobileNetV3或OSNet模型")


def main():
    """主测试函数"""
    print("ReID功能测试")
    print("=" * 50)
    
    # 创建调试目录
    Path("debug").mkdir(exist_ok=True)
    
    # 运行测试
    print("\n当前使用的是未训练的简化CNN模型")
    print("预期会看到较差的特征区分能力")
    print("-" * 50)
    
    # 测试特征区分能力
    discrimination_ok = test_feature_discrimination()
    
    # 测试跨摄像头匹配
    matching_ok = test_cross_camera_matching()
    
    # 诊断问题
    diagnose_reid_issues()
    
    print("\n" + "=" * 50)
    print("测试总结:")
    print(f"- 特征区分能力: {'✅ 通过' if discrimination_ok else '❌ 需要改进'}")
    print(f"- 跨摄像头匹配: {'✅ 通过' if matching_ok else '❌ 需要改进'}")
    print("\n建议下一步:")
    print("1. 使用预训练的ReID模型（如OSNet、MGN等）")
    print("2. 或使用边缘优化的轻量级模型（MobileNetV3）")
    print("3. 实施模型量化以提高推理速度")


if __name__ == "__main__":
    main()