"""测试OSNet ReID模型"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
import cv2
import time
import matplotlib.pyplot as plt
from mall_flow.reid.osnet_extractor import OSNetFeatureExtractor


def create_test_persons():
    """创建测试人物图像"""
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    
    # 人物1: 红衣蓝裤（明显特征）
    cv2.rectangle(image, (50, 50), (150, 200), (200, 50, 50), -1)    # 红色上衣
    cv2.rectangle(image, (50, 200), (150, 400), (50, 50, 200), -1)   # 蓝色裤子
    cv2.rectangle(image, (70, 100), (130, 150), (255, 100, 100), -1) # 口袋细节
    cv2.circle(image, (100, 125), 15, (255, 255, 255), -1)          # 白色按钮
    
    # 人物2: 绿衣黑裤（不同纹理）
    cv2.rectangle(image, (250, 80), (350, 230), (50, 200, 50), -1)   # 绿色上衣
    cv2.rectangle(image, (250, 230), (350, 430), (20, 20, 20), -1)   # 黑色裤子
    cv2.circle(image, (300, 150), 20, (100, 255, 100), -1)          # 绿色标志
    # 添加条纹
    for i in range(5):
        cv2.rectangle(image, (270, 100 + i*20), (330, 110 + i*20), (80, 255, 80), -1)
    
    # 人物3: 黄衣白裤（独特图案）
    cv2.rectangle(image, (450, 50), (550, 200), (200, 200, 50), -1)  # 黄色上衣
    cv2.rectangle(image, (450, 200), (550, 400), (200, 200, 200), -1) # 白色裤子
    cv2.ellipse(image, (500, 120), (30, 40), 0, 0, 180, (255, 255, 100), -1) # 黄色图案
    # 添加菱形图案
    points = np.array([[500, 90], [520, 110], [500, 130], [480, 110]], np.int32)
    cv2.fillPoly(image, [points], (150, 150, 0))
    
    return image


def test_osnet_features():
    """测试OSNet特征提取"""
    print("=== 测试OSNet ReID特征提取 ===")
    
    # 检查权重文件
    weights_path = "/Users/harvest/project/mall_tracking/models/reid/osnet_x0_5_imagenet.pth"
    if not os.path.exists(weights_path):
        print(f"❌ OSNet权重文件不存在: {weights_path}")
        return False
    
    print(f"✅ 找到OSNet权重文件: {weights_path}")
    
    # 创建OSNet提取器
    print("\n初始化OSNet特征提取器...")
    extractor = OSNetFeatureExtractor(model_path=weights_path, device="cpu")
    
    # 获取模型信息
    model_info = extractor.get_model_info()
    print(f"模型信息: {model_info}")
    
    # 创建测试图像
    test_image = create_test_persons()
    cv2.imwrite("debug/test_persons_osnet.jpg", test_image)
    print("\n测试图像已保存到 debug/test_persons_osnet.jpg")
    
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
        feature = extractor.extract_from_bbox(test_image, bbox)
        extract_time = (time.time() - start_time) * 1000
        
        features.append(feature)
        extraction_times.append(extract_time)
        
        # 特征质量分析
        non_zero = np.count_nonzero(np.abs(feature) > 0.01)
        feature_range = (feature.min(), feature.max())
        
        print(f"{name}:")
        print(f"  提取时间: {extract_time:.2f}ms")
        print(f"  特征维度: {feature.shape}")
        print(f"  特征范数: {np.linalg.norm(feature):.4f}")
        print(f"  活跃维度: {non_zero}/512 ({non_zero/512*100:.1f}%)")
        print(f"  特征范围: [{feature_range[0]:.4f}, {feature_range[1]:.4f}]")
        print(f"  特征均值: {feature.mean():.4f}, 标准差: {feature.std():.4f}")
    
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
    same_person_sim = similarity_matrix[0, 3]  # 人物1 vs 人物1偏移
    different_person_sims = [
        similarity_matrix[0, 1],  # 人物1 vs 人物2
        similarity_matrix[0, 2],  # 人物1 vs 人物3
        similarity_matrix[1, 2]   # 人物2 vs 人物3
    ]
    avg_diff_sim = np.mean(different_person_sims)
    discrimination_score = same_person_sim - avg_diff_sim
    
    print(f"\n区分度分析:")
    print(f"  同一人物相似度: {same_person_sim:.4f}")
    print(f"  不同人物平均相似度: {avg_diff_sim:.4f}")
    print(f"  区分度得分: {discrimination_score:.4f}")
    
    # 评价
    if discrimination_score > 0.3:
        evaluation = "✅ 优秀"
    elif discrimination_score > 0.1:
        evaluation = "⚠️ 良好"
    else:
        evaluation = "❌ 需要改进"
    
    print(f"  评价: {evaluation}")
    
    # 性能统计
    print(f"\n性能统计:")
    print(f"  平均提取时间: {np.mean(extraction_times):.2f}ms")
    print(f"  处理帧率: {1000/np.mean(extraction_times):.1f} FPS")
    
    # 可视化相似度矩阵
    plot_similarity_matrix(similarity_matrix, person_names, "OSNet")
    
    return discrimination_score > 0.1


def plot_similarity_matrix(similarity_matrix, names, model_name):
    """绘制相似度矩阵"""
    n = len(names)
    
    plt.figure(figsize=(10, 8))
    plt.imshow(similarity_matrix, cmap='coolwarm', vmin=0, vmax=1)
    plt.colorbar(label='Similarity', shrink=0.8)
    plt.title(f'{model_name} ReID Feature Similarity Matrix')
    
    # 设置刻度和标签
    plt.xticks(range(n), names, rotation=45, ha='right')
    plt.yticks(range(n), names)
    
    # 添加数值标注
    for i in range(n):
        for j in range(n):
            plt.text(j, i, f'{similarity_matrix[i, j]:.3f}', 
                    ha='center', va='center',
                    color='white' if similarity_matrix[i, j] > 0.5 else 'black',
                    fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f'debug/{model_name.lower()}_similarity_matrix.png', dpi=150, bbox_inches='tight')
    print(f"\n相似度矩阵图已保存到 debug/{model_name.lower()}_similarity_matrix.png")


def compare_with_baseline():
    """与基线模型对比"""
    print("\n=== 与基线模型对比 ===")
    
    from mall_flow.reid.service import FeatureExtractor
    
    # 创建提取器
    osnet_extractor = OSNetFeatureExtractor(device="cpu")
    baseline_extractor = FeatureExtractor(device="cpu")
    
    # 测试图像
    test_image = create_test_persons()
    
    # 提取不同人物的特征进行对比
    bboxes = [
        (50, 50, 150, 400),    # 人物1
        (250, 80, 350, 430),   # 人物2
        (60, 60, 140, 390),    # 人物1偏移
    ]
    
    print("\n性能对比:")
    
    # OSNet性能
    osnet_times = []
    osnet_features = []
    for bbox in bboxes:
        start_time = time.time()
        feature = osnet_extractor.extract_from_bbox(test_image, bbox)
        osnet_times.append((time.time() - start_time) * 1000)
        osnet_features.append(feature)
    
    # Baseline性能
    baseline_times = []
    baseline_features = []
    for bbox in bboxes:
        start_time = time.time()
        feature = baseline_extractor.extract_from_bbox(test_image, bbox)
        baseline_times.append((time.time() - start_time) * 1000)
        baseline_features.append(feature)
    
    print(f"OSNet平均时间: {np.mean(osnet_times):.2f}ms")
    print(f"Baseline平均时间: {np.mean(baseline_times):.2f}ms")
    print(f"速度比: {np.mean(baseline_times)/np.mean(osnet_times):.1f}x")
    
    # 特征质量对比
    print("\n特征质量对比:")
    
    # OSNet区分度
    osnet_same = np.dot(osnet_features[0], osnet_features[2])
    osnet_diff = np.dot(osnet_features[0], osnet_features[1])
    osnet_score = osnet_same - osnet_diff
    
    # Baseline区分度
    baseline_same = np.dot(baseline_features[0], baseline_features[2])
    baseline_diff = np.dot(baseline_features[0], baseline_features[1])
    baseline_score = baseline_same - baseline_diff
    
    print(f"OSNet区分度: {osnet_score:.4f}")
    print(f"Baseline区分度: {baseline_score:.4f}")
    
    if baseline_score > 0:
        improvement = (osnet_score - baseline_score) / baseline_score * 100
        print(f"改善: {improvement:.1f}%")
    else:
        print(f"OSNet绝对改善: {osnet_score:.4f}")


def test_cross_camera_matching():
    """测试跨摄像头匹配"""
    print("\n=== 测试跨摄像头ReID ===")
    
    from mall_flow.reid.service import FaissIndex, GlobalTracker
    
    extractor = OSNetFeatureExtractor(device="cpu")
    index = FaissIndex(feature_dim=512, index_type="Flat")
    tracker = GlobalTracker(
        similarity_threshold=0.3,  # 根据OSNet性能调整
        max_distance=50.0,
        time_window=5.0
    )
    
    test_image = create_test_persons()
    
    # 摄像头1检测
    print("\n摄像头1检测到3个人:")
    cam1_bboxes = [
        (50, 50, 150, 400),    # 人物1
        (250, 80, 350, 430),   # 人物2
        (450, 50, 550, 400),   # 人物3
    ]
    
    cam1_global_ids = []
    cam1_features = []
    
    for i, bbox in enumerate(cam1_bboxes):
        feature = extractor.extract_from_bbox(test_image, bbox)
        cam1_features.append(feature)
        
        global_id = tracker.associate_track(
            camera_id="camera1",
            local_track_id=i+1,
            feature=feature,
            position=((bbox[0] + bbox[2])/2, (bbox[1] + bbox[3])/2),
            timestamp=time.time(),
            faiss_index=index
        )
        
        cam1_global_ids.append(global_id)
        print(f"  人物{i+1}: Local ID={i+1} -> Global ID={global_id}")
    
    time.sleep(0.5)
    
    # 摄像头2检测（模拟位置和光照变化）
    print("\n摄像头2检测到人物1和人物3:")
    
    # 人物1: 轻微位移 + 噪声
    bbox1_cam2 = (55, 55, 155, 405)
    feature1_cam2 = extractor.extract_from_bbox(test_image, bbox1_cam2)
    
    # 添加少量噪声模拟光照变化
    noise = np.random.randn(512) * 0.01
    feature1_cam2 = feature1_cam2 + noise
    feature1_cam2 = feature1_cam2 / np.linalg.norm(feature1_cam2)
    
    # 检查与原始特征的相似度
    original_sim = np.dot(cam1_features[0], feature1_cam2)
    print(f"  人物1原始相似度: {original_sim:.4f}")
    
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
    feature3_cam2 = extractor.extract_from_bbox(test_image, bbox3_cam2)
    
    original_sim3 = np.dot(cam1_features[2], feature3_cam2)
    print(f"  人物3原始相似度: {original_sim3:.4f}")
    
    global_id3_cam2 = tracker.associate_track(
        camera_id="camera2",
        local_track_id=11,
        feature=feature3_cam2,
        position=(495, 220),
        timestamp=time.time() + 1.1,
        faiss_index=index
    )
    
    print(f"\n匹配结果:")
    print(f"  人物1: Local ID=10 -> Global ID={global_id1_cam2} (期望={cam1_global_ids[0]})")
    print(f"  人物3: Local ID=11 -> Global ID={global_id3_cam2} (期望={cam1_global_ids[2]})")
    
    # 检查结果
    person1_matched = global_id1_cam2 == cam1_global_ids[0]
    person3_matched = global_id3_cam2 == cam1_global_ids[2]
    
    print(f"\n匹配成功率:")
    print(f"  人物1: {'✅ 正确匹配' if person1_matched else '❌ 匹配失败'}")
    print(f"  人物3: {'✅ 正确匹配' if person3_matched else '❌ 匹配失败'}")
    
    # 统计
    stats = tracker.get_stats()
    print(f"\n追踪器统计:")
    print(f"  总全局轨迹数: {stats['total_global_tracks']}")
    print(f"  跨摄像头轨迹数: {stats['cross_camera_tracks']}")
    
    success_rate = (int(person1_matched) + int(person3_matched)) / 2
    print(f"  匹配成功率: {success_rate*100:.0f}%")
    
    return success_rate > 0.5


def main():
    """主函数"""
    print("OSNet ReID模型测试")
    print("=" * 50)
    
    # 创建目录
    Path("debug").mkdir(exist_ok=True)
    
    try:
        # 测试OSNet特征
        features_ok = test_osnet_features()
        
        if features_ok:
            # 与基线对比
            compare_with_baseline()
            
            # 测试跨摄像头匹配
            cross_camera_ok = test_cross_camera_matching()
            
            print("\n" + "=" * 50)
            print("测试总结:")
            print(f"- OSNet权重加载: ✅ 成功")
            print(f"- 特征区分度: {'✅ 良好' if features_ok else '❌ 需要改进'}")
            print(f"- 跨摄像头匹配: {'✅ 成功' if cross_camera_ok else '❌ 失败'}")
            
            if features_ok and cross_camera_ok:
                print("\n🎉 OSNet ReID系统工作优秀！")
                print("建议:")
                print("1. 替换现有ReID模块使用OSNet")
                print("2. 部署到生产环境测试")
                print("3. 根据实际数据调整阈值")
            else:
                print("\n需要进一步调优")
        else:
            print("\n❌ OSNet特征测试失败")
            
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()