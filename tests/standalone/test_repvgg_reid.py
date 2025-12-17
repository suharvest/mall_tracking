"""测试RepVGG ReID模型"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
import cv2
import time
import matplotlib.pyplot as plt
from mall_flow.reid.repvgg_extractor import RepVGGFeatureExtractor
from mall_flow.reid.service import FeatureExtractor


def create_test_persons():
    """创建测试人物图像"""
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    
    # 人物1: 红衣蓝裤
    cv2.rectangle(image, (50, 50), (150, 200), (200, 50, 50), -1)    # 红色上衣
    cv2.rectangle(image, (50, 200), (150, 400), (50, 50, 200), -1)   # 蓝色裤子
    cv2.rectangle(image, (70, 100), (130, 150), (255, 100, 100), -1) # 口袋细节
    
    # 人物2: 绿衣黑裤
    cv2.rectangle(image, (250, 80), (350, 230), (50, 200, 50), -1)   # 绿色上衣
    cv2.rectangle(image, (250, 230), (350, 430), (20, 20, 20), -1)   # 黑色裤子
    cv2.circle(image, (300, 150), 20, (100, 255, 100), -1)          # 标志
    
    # 人物3: 黄衣白裤
    cv2.rectangle(image, (450, 50), (550, 200), (200, 200, 50), -1)  # 黄色上衣
    cv2.rectangle(image, (450, 200), (550, 400), (200, 200, 200), -1) # 白色裤子
    cv2.ellipse(image, (500, 120), (30, 40), 0, 0, 180, (255, 255, 100), -1) # 图案
    
    return image


def test_repvgg_features():
    """测试RepVGG特征提取"""
    print("=== 测试RepVGG ReID特征提取 ===")
    
    # 检查是否安装了timm
    try:
        import timm
        print("✅ timm库已安装")
    except ImportError:
        print("❌ 需要安装timm: pip install timm")
        return
    
    # 创建提取器
    print("\n初始化RepVGG特征提取器...")
    repvgg_extractor = RepVGGFeatureExtractor(model_name="repvgg_a0_person_reid")
    
    # 获取模型信息
    model_info = repvgg_extractor.get_model_info()
    print(f"模型信息: {model_info}")
    
    # 创建测试图像
    test_image = create_test_persons()
    cv2.imwrite("debug/test_persons_repvgg.jpg", test_image)
    print("\n测试图像已保存到 debug/test_persons_repvgg.jpg")
    
    # 定义测试边界框
    bboxes = [
        (50, 50, 150, 400),    # 人物1
        (250, 80, 350, 430),   # 人物2
        (450, 50, 550, 400),   # 人物3
        (60, 60, 140, 390),    # 人物1偏移
    ]
    
    person_names = ["人物1(红蓝)", "人物2(绿黑)", "人物3(黄白)", "人物1偏移"]
    
    # 提取特征
    print("\n提取特征:")
    features = []
    extraction_times = []
    
    for i, (bbox, name) in enumerate(zip(bboxes, person_names)):
        start_time = time.time()
        feature = repvgg_extractor.extract_from_bbox(test_image, bbox)
        extract_time = (time.time() - start_time) * 1000
        
        features.append(feature)
        extraction_times.append(extract_time)
        
        print(f"{name}:")
        print(f"  提取时间: {extract_time:.2f}ms")
        print(f"  特征维度: {feature.shape}")
        print(f"  特征范数: {np.linalg.norm(feature):.4f}")
        print(f"  非零元素: {np.count_nonzero(np.abs(feature) > 0.01)}/512")
    
    # 计算相似度矩阵
    print("\n相似度矩阵:")
    n = len(features)
    similarity_matrix = np.zeros((n, n))
    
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
    
    # 分析区分度
    same_person_sim = similarity_matrix[0, 3]
    different_person_sims = [
        similarity_matrix[0, 1],
        similarity_matrix[0, 2],
        similarity_matrix[1, 2]
    ]
    avg_diff_sim = np.mean(different_person_sims)
    discrimination_score = same_person_sim - avg_diff_sim
    
    print(f"\n区分度分析:")
    print(f"  同一人物相似度: {same_person_sim:.4f}")
    print(f"  不同人物平均相似度: {avg_diff_sim:.4f}")
    print(f"  区分度得分: {discrimination_score:.4f}")
    print(f"  评价: {'✅ 优秀' if discrimination_score > 0.3 else '⚠️ 需要改进'}")
    
    # 可视化相似度矩阵
    plt.figure(figsize=(8, 6))
    plt.imshow(similarity_matrix, cmap='coolwarm', vmin=0, vmax=1)
    plt.colorbar(label='Similarity')
    plt.title('RepVGG ReID Feature Similarity Matrix')
    plt.xticks(range(n), person_names, rotation=45)
    plt.yticks(range(n), person_names)
    
    # 添加数值标注
    for i in range(n):
        for j in range(n):
            plt.text(j, i, f'{similarity_matrix[i, j]:.3f}', 
                    ha='center', va='center',
                    color='white' if similarity_matrix[i, j] > 0.5 else 'black')
    
    plt.tight_layout()
    plt.savefig('debug/repvgg_similarity_matrix.png', dpi=150)
    print("\n相似度矩阵图已保存到 debug/repvgg_similarity_matrix.png")
    
    return discrimination_score


def compare_with_baseline():
    """与基线模型对比"""
    print("\n=== 与基线模型对比 ===")
    
    # 创建提取器
    repvgg_extractor = RepVGGFeatureExtractor()
    baseline_extractor = FeatureExtractor(device="cpu")
    
    # 测试图像
    test_image = create_test_persons()
    test_bbox = (50, 50, 150, 400)
    
    # 性能对比
    print("\n性能对比:")
    
    # RepVGG
    repvgg_times = []
    for _ in range(20):
        start_time = time.time()
        feature = repvgg_extractor.extract_from_bbox(test_image, test_bbox)
        repvgg_times.append((time.time() - start_time) * 1000)
    
    # Baseline
    baseline_times = []
    for _ in range(20):
        start_time = time.time()
        feature = baseline_extractor.extract_from_bbox(test_image, test_bbox)
        baseline_times.append((time.time() - start_time) * 1000)
    
    print(f"RepVGG平均时间: {np.mean(repvgg_times):.2f}ms (±{np.std(repvgg_times):.2f})")
    print(f"Baseline平均时间: {np.mean(baseline_times):.2f}ms (±{np.std(baseline_times):.2f})")
    
    # 特征质量对比
    print("\n特征质量对比:")
    
    # 提取不同人物的特征
    bboxes = [
        (50, 50, 150, 400),    # 人物1
        (250, 80, 350, 430),   # 人物2
        (60, 60, 140, 390),    # 人物1偏移
    ]
    
    repvgg_features = [repvgg_extractor.extract_from_bbox(test_image, bbox) for bbox in bboxes]
    baseline_features = [baseline_extractor.extract_from_bbox(test_image, bbox) for bbox in bboxes]
    
    # RepVGG区分度
    repvgg_same = np.dot(repvgg_features[0], repvgg_features[2])
    repvgg_diff = np.dot(repvgg_features[0], repvgg_features[1])
    repvgg_score = repvgg_same - repvgg_diff
    
    # Baseline区分度
    baseline_same = np.dot(baseline_features[0], baseline_features[2])
    baseline_diff = np.dot(baseline_features[0], baseline_features[1])
    baseline_score = baseline_same - baseline_diff
    
    print(f"RepVGG区分度: {repvgg_score:.4f}")
    print(f"Baseline区分度: {baseline_score:.4f}")
    print(f"改善: {(repvgg_score - baseline_score) / baseline_score * 100:.1f}%")


def test_cross_camera_reid():
    """测试跨摄像头ReID"""
    print("\n=== 测试跨摄像头ReID ===")
    
    from mall_flow.reid.service import FaissIndex, GlobalTracker
    
    extractor = RepVGGFeatureExtractor()
    index = FaissIndex(feature_dim=512, index_type="Flat")
    tracker = GlobalTracker(
        similarity_threshold=0.4,  # 适当的阈值
        max_distance=50.0,
        time_window=5.0
    )
    
    test_image = create_test_persons()
    
    # 场景1: 摄像头1的检测
    print("\n场景1: 摄像头1检测到3个人")
    cam1_detections = [
        {"bbox": (50, 50, 150, 400), "name": "人物1", "id": 1},
        {"bbox": (250, 80, 350, 430), "name": "人物2", "id": 2},
        {"bbox": (450, 50, 550, 400), "name": "人物3", "id": 3},
    ]
    
    cam1_global_ids = []
    for det in cam1_detections:
        feature = extractor.extract_from_bbox(test_image, det["bbox"])
        
        global_id = tracker.associate_track(
            camera_id="camera1",
            local_track_id=det["id"],
            feature=feature,
            position=((det["bbox"][0] + det["bbox"][2])/2, 
                     (det["bbox"][1] + det["bbox"][3])/2),
            timestamp=time.time(),
            faiss_index=index
        )
        
        cam1_global_ids.append(global_id)
        print(f"  {det['name']}: Local ID={det['id']} -> Global ID={global_id}")
    
    # 等待
    time.sleep(0.5)
    
    # 场景2: 摄像头2的检测（带噪声）
    print("\n场景2: 摄像头2检测到人物1和人物3")
    
    # 人物1带轻微变化
    bbox1_cam2 = (55, 55, 155, 405)
    feature1_cam2 = extractor.extract_from_bbox(test_image, bbox1_cam2)
    # 添加轻微噪声
    noise = np.random.randn(512) * 0.02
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
    
    # 人物3
    bbox3_cam2 = (445, 45, 545, 395)
    feature3_cam2 = extractor.extract_from_bbox(test_image, bbox3_cam2)
    
    global_id3_cam2 = tracker.associate_track(
        camera_id="camera2",
        local_track_id=11,
        feature=feature3_cam2,
        position=(495, 220),
        timestamp=time.time() + 1.1,
        faiss_index=index
    )
    
    print(f"  人物1: Local ID=10 -> Global ID={global_id1_cam2} (期望={cam1_global_ids[0]})")
    print(f"  人物3: Local ID=11 -> Global ID={global_id3_cam2} (期望={cam1_global_ids[2]})")
    
    # 检查结果
    person1_matched = global_id1_cam2 == cam1_global_ids[0]
    person3_matched = global_id3_cam2 == cam1_global_ids[2]
    
    print(f"\n匹配结果:")
    print(f"  人物1: {'✅ 正确匹配' if person1_matched else '❌ 匹配失败'}")
    print(f"  人物3: {'✅ 正确匹配' if person3_matched else '❌ 匹配失败'}")
    
    # 统计
    stats = tracker.get_stats()
    print(f"\n追踪器统计:")
    print(f"  总全局轨迹数: {stats['total_global_tracks']}")
    print(f"  跨摄像头轨迹数: {stats['cross_camera_tracks']}")
    
    return person1_matched and person3_matched


def main():
    """主函数"""
    print("RepVGG ReID模型测试")
    print("=" * 50)
    
    # 创建目录
    Path("debug").mkdir(exist_ok=True)
    Path("models/reid").mkdir(parents=True, exist_ok=True)
    
    # 运行测试
    try:
        # 测试RepVGG特征
        discrimination_score = test_repvgg_features()
        
        # 与基线对比
        compare_with_baseline()
        
        # 测试跨摄像头ReID
        cross_camera_ok = test_cross_camera_reid()
        
        print("\n" + "=" * 50)
        print("测试总结:")
        print(f"- 特征区分度: {'✅ 优秀' if discrimination_score > 0.3 else '⚠️ 需要改进'}")
        print(f"- 跨摄像头匹配: {'✅ 成功' if cross_camera_ok else '❌ 失败'}")
        
        print("\n下一步:")
        if discrimination_score < 0.3:
            print("1. 下载RepVGG ReID预训练权重")
            print("2. 或使用其他ReID专用模型（OSNet、MGN等）")
        else:
            print("1. 部署到生产环境")
            print("2. 继续优化性能")
            
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()