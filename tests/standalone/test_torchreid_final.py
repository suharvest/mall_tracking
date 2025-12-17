"""最终的torchreid OSNet测试"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
import cv2
import time
import matplotlib.pyplot as plt


def create_distinct_test_persons():
    """创建有明显区别的测试人物"""
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    
    # 人物1: 红色上衣 + 独特图案
    cv2.rectangle(image, (50, 50), (150, 200), (200, 50, 50), -1)
    cv2.rectangle(image, (50, 200), (150, 400), (50, 50, 200), -1)
    # 添加白色条纹
    for i in range(5):
        cv2.rectangle(image, (60, 70 + i*20), (140, 80 + i*20), (255, 255, 255), -1)
    # 添加圆形图案
    cv2.circle(image, (100, 300), 25, (255, 255, 255), -1)
    
    # 人物2: 绿色上衣 + 不同纹理
    cv2.rectangle(image, (250, 80), (350, 230), (50, 200, 50), -1)
    cv2.rectangle(image, (250, 230), (350, 430), (20, 20, 20), -1)
    # 添加菱形图案
    points = np.array([[300, 120], [320, 140], [300, 160], [280, 140]], np.int32)
    cv2.fillPoly(image, [points], (100, 255, 100))
    # 添加竖条纹
    for i in range(3):
        cv2.rectangle(image, (270 + i*20, 250), (280 + i*20, 400), (100, 100, 100), -1)
    
    # 人物3: 黄色上衣 + 复杂图案
    cv2.rectangle(image, (450, 50), (550, 200), (200, 200, 50), -1)
    cv2.rectangle(image, (450, 200), (550, 400), (200, 200, 200), -1)
    # 添加星形图案
    star_points = np.array([
        [500, 100], [505, 115], [520, 115], [510, 125],
        [515, 140], [500, 130], [485, 140], [490, 125],
        [480, 115], [495, 115]
    ], np.int32)
    cv2.fillPoly(image, [star_points], (255, 255, 100))
    # 添加横条纹
    for i in range(4):
        cv2.rectangle(image, (460, 220 + i*40), (540, 235 + i*40), (150, 150, 150), -1)
    
    return image


def test_torchreid_osnet():
    """测试torchreid OSNet"""
    print("=== 测试TorchReid OSNet ===")
    
    from mall_flow.reid.torchreid_extractor import TorchReidExtractor
    
    # 创建提取器
    extractor = TorchReidExtractor(model_name="osnet_x0_5", device="cpu")
    
    # 模型信息
    info = extractor.get_model_info()
    print(f"模型信息: {info}")
    
    # 创建测试图像
    test_image = create_distinct_test_persons()
    cv2.imwrite("debug/test_persons_torchreid.jpg", test_image)
    print("测试图像已保存到 debug/test_persons_torchreid.jpg")
    
    # 测试边界框
    bboxes = [
        (50, 50, 150, 400),    # 人物1
        (250, 80, 350, 430),   # 人物2  
        (450, 50, 550, 400),   # 人物3
        (60, 60, 140, 390),    # 人物1偏移
    ]
    
    names = ["人物1(红条纹)", "人物2(绿菱形)", "人物3(黄星形)", "人物1偏移"]
    
    # 提取特征
    print("\n提取特征:")
    features = []
    times = []
    
    for i, (bbox, name) in enumerate(zip(bboxes, names)):
        start_time = time.time()
        feature = extractor.extract_from_bbox(test_image, bbox)
        extract_time = (time.time() - start_time) * 1000
        
        features.append(feature)
        times.append(extract_time)
        
        # 特征分析
        active_dims = np.count_nonzero(np.abs(feature) > 0.01)
        feature_var = np.var(feature)
        
        print(f"{name}:")
        print(f"  提取时间: {extract_time:.2f}ms")
        print(f"  特征范数: {np.linalg.norm(feature):.4f}")
        print(f"  活跃维度: {active_dims}/512 ({active_dims/512*100:.1f}%)")
        print(f"  特征方差: {feature_var:.6f}")
        print(f"  特征范围: [{feature.min():.4f}, {feature.max():.4f}]")
    
    # 相似度矩阵
    print("\n相似度矩阵:")
    n = len(features)
    sim_matrix = np.zeros((n, n))
    
    print("        ", end="")
    for name in names:
        print(f"{name[:8]:>10}", end="")
    print()
    
    for i in range(n):
        print(f"{names[i][:8]:8}", end="")
        for j in range(n):
            sim = np.dot(features[i], features[j])
            sim_matrix[i, j] = sim
            print(f"{sim:10.4f}", end="")
        print()
    
    # 区分度分析
    same_person_sim = sim_matrix[0, 3]
    diff_person_sims = [sim_matrix[0, 1], sim_matrix[0, 2], sim_matrix[1, 2]]
    avg_diff_sim = np.mean(diff_person_sims)
    discrimination = same_person_sim - avg_diff_sim
    
    print(f"\n区分度分析:")
    print(f"  同一人物相似度: {same_person_sim:.4f}")
    print(f"  不同人物平均相似度: {avg_diff_sim:.4f}")
    print(f"  区分度得分: {discrimination:.4f}")
    
    # 评价
    if discrimination > 0.3:
        evaluation = "✅ 优秀"
    elif discrimination > 0.1:
        evaluation = "⚠️ 良好"  
    elif discrimination > 0.05:
        evaluation = "⚠️ 一般"
    else:
        evaluation = "❌ 较差"
    
    print(f"  评价: {evaluation}")
    
    # 性能统计
    print(f"\n性能统计:")
    print(f"  平均提取时间: {np.mean(times):.2f}ms")
    print(f"  最大提取时间: {np.max(times):.2f}ms")
    print(f"  处理帧率: {1000/np.mean(times):.1f} FPS")
    
    # 可视化
    plot_results(sim_matrix, names, discrimination)
    
    return discrimination > 0.05


def test_cross_camera_scenario():
    """测试跨摄像头场景"""
    print("\n=== 测试跨摄像头场景 ===")
    
    from mall_flow.reid.torchreid_extractor import TorchReidExtractor
    from mall_flow.reid.service import FaissIndex, GlobalTracker
    
    extractor = TorchReidExtractor(model_name="osnet_x0_5", device="cpu")
    index = FaissIndex(feature_dim=512, index_type="Flat")
    tracker = GlobalTracker(
        similarity_threshold=0.2,  # 根据实际效果调整
        max_distance=50.0,
        time_window=5.0
    )
    
    test_image = create_distinct_test_persons()
    
    # 场景1：摄像头1
    print("\n场景1：摄像头1检测到3个人")
    cam1_bboxes = [
        (50, 50, 150, 400),
        (250, 80, 350, 430),
        (450, 50, 550, 400),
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
    
    # 场景2：摄像头2（人物1和3重新出现）
    print("\n场景2：摄像头2检测到2个人")
    
    # 人物1：轻微位移
    bbox1_cam2 = (55, 55, 155, 405)
    feature1_cam2 = extractor.extract_from_bbox(test_image, bbox1_cam2)
    sim_original = np.dot(cam1_features[0], feature1_cam2)
    print(f"  人物1与原始特征相似度: {sim_original:.4f}")
    
    global_id1_cam2 = tracker.associate_track(
        camera_id="camera2",
        local_track_id=10,
        feature=feature1_cam2,
        position=(105, 230),
        timestamp=time.time() + 1.0,
        faiss_index=index
    )
    
    # 人物3：不同位置
    bbox3_cam2 = (445, 45, 545, 395)
    feature3_cam2 = extractor.extract_from_bbox(test_image, bbox3_cam2)
    sim_original3 = np.dot(cam1_features[2], feature3_cam2)
    print(f"  人物3与原始特征相似度: {sim_original3:.4f}")
    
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
    
    # 检查成功率
    success1 = global_id1_cam2 == cam1_global_ids[0]
    success3 = global_id3_cam2 == cam1_global_ids[2]
    
    print(f"\n匹配成功率:")
    print(f"  人物1: {'✅ 成功' if success1 else '❌ 失败'}")
    print(f"  人物3: {'✅ 成功' if success3 else '❌ 失败'}")
    
    stats = tracker.get_stats()
    print(f"\n追踪器统计:")
    print(f"  总全局轨迹: {stats['total_global_tracks']}")
    print(f"  跨摄像头轨迹: {stats['cross_camera_tracks']}")
    
    success_rate = (int(success1) + int(success3)) / 2
    print(f"  总成功率: {success_rate*100:.0f}%")
    
    return success_rate >= 0.5


def plot_results(sim_matrix, names, discrimination_score):
    """绘制结果"""
    n = len(names)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 相似度矩阵热图
    im = ax1.imshow(sim_matrix, cmap='coolwarm', vmin=0, vmax=1)
    ax1.set_title('TorchReid OSNet 特征相似度矩阵')
    ax1.set_xticks(range(n))
    ax1.set_yticks(range(n))
    ax1.set_xticklabels([name[:8] for name in names], rotation=45)
    ax1.set_yticklabels([name[:8] for name in names])
    
    # 添加数值
    for i in range(n):
        for j in range(n):
            ax1.text(j, i, f'{sim_matrix[i, j]:.3f}', 
                    ha='center', va='center',
                    color='white' if sim_matrix[i, j] > 0.5 else 'black')
    
    plt.colorbar(im, ax=ax1, shrink=0.8)
    
    # 区分度条形图
    categories = ['同一人物', '不同人物', '区分度得分']
    values = [
        sim_matrix[0, 3],  # 同一人物
        np.mean([sim_matrix[0, 1], sim_matrix[0, 2], sim_matrix[1, 2]]),  # 不同人物
        discrimination_score
    ]
    colors = ['green', 'red', 'blue']
    
    bars = ax2.bar(categories, values, color=colors, alpha=0.7)
    ax2.set_title('ReID 性能指标')
    ax2.set_ylabel('相似度')
    ax2.axhline(y=0.3, color='orange', linestyle='--', alpha=0.7, label='优秀阈值')
    ax2.axhline(y=0.1, color='yellow', linestyle='--', alpha=0.7, label='及格阈值')
    ax2.legend()
    
    # 添加数值标签
    for bar, value in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('debug/torchreid_osnet_results.png', dpi=150, bbox_inches='tight')
    print("\n结果图表已保存到 debug/torchreid_osnet_results.png")


def compare_all_models():
    """对比所有模型"""
    print("\n=== 对比所有ReID模型 ===")
    
    from mall_flow.reid.service import FeatureExtractor
    from mall_flow.reid.torchreid_extractor import TorchReidExtractor
    
    # 创建不同的提取器
    extractors = {
        "原始CNN": FeatureExtractor(device="cpu"),
        "TorchReid OSNet": TorchReidExtractor(model_name="osnet_x0_5", device="cpu"),
    }
    
    test_image = create_distinct_test_persons()
    test_bboxes = [
        (50, 50, 150, 400),    # 人物1
        (250, 80, 350, 430),   # 人物2
        (60, 60, 140, 390),    # 人物1偏移
    ]
    
    results = {}
    
    for name, extractor in extractors.items():
        print(f"\n测试 {name}:")
        
        # 提取特征
        features = []
        times = []
        
        for bbox in test_bboxes:
            start_time = time.time()
            feature = extractor.extract_from_bbox(test_image, bbox)
            extract_time = (time.time() - start_time) * 1000
            
            features.append(feature)
            times.append(extract_time)
        
        # 计算区分度
        same_sim = np.dot(features[0], features[2])
        diff_sim = np.dot(features[0], features[1])
        discrimination = same_sim - diff_sim
        
        results[name] = {
            "avg_time": np.mean(times),
            "discrimination": discrimination,
            "same_sim": same_sim,
            "diff_sim": diff_sim
        }
        
        print(f"  平均时间: {np.mean(times):.2f}ms")
        print(f"  区分度得分: {discrimination:.4f}")
        print(f"  同一人物相似度: {same_sim:.4f}")
        print(f"  不同人物相似度: {diff_sim:.4f}")
    
    # 总结
    print(f"\n=== 模型对比总结 ===")
    best_discrimination = max(results.values(), key=lambda x: x['discrimination'])['discrimination']
    
    for name, result in results.items():
        discrimination = result['discrimination']
        relative_performance = discrimination / best_discrimination * 100 if best_discrimination > 0 else 0
        
        print(f"{name}:")
        print(f"  区分度得分: {discrimination:.4f} ({relative_performance:.0f}%)")
        print(f"  推理速度: {result['avg_time']:.1f}ms")
        
        if discrimination > 0.3:
            evaluation = "优秀"
        elif discrimination > 0.1:
            evaluation = "良好"
        elif discrimination > 0.05:
            evaluation = "一般"
        else:
            evaluation = "较差"
        
        print(f"  总体评价: {evaluation}")


def main():
    """主函数"""
    print("TorchReid OSNet 最终测试")
    print("=" * 50)
    
    # 创建目录
    Path("debug").mkdir(exist_ok=True)
    
    try:
        # 基础特征测试
        basic_ok = test_torchreid_osnet()
        
        # 跨摄像头测试
        cross_camera_ok = test_cross_camera_scenario()
        
        # 模型对比
        compare_all_models()
        
        print("\n" + "=" * 50)
        print("最终测试总结:")
        print(f"- 基础特征提取: {'✅ 通过' if basic_ok else '❌ 失败'}")
        print(f"- 跨摄像头匹配: {'✅ 通过' if cross_camera_ok else '❌ 失败'}")
        
        if basic_ok and cross_camera_ok:
            print("\n🎉 TorchReid OSNet 可以使用！")
            print("建议:")
            print("1. 在ReID服务中使用TorchReidExtractor")
            print("2. 根据实际数据调整相似度阈值")
            print("3. 部署到生产环境进行实际测试")
        elif basic_ok:
            print("\n⚠️ 基础功能可用，但跨摄像头效果有限")
            print("建议调整阈值或使用更强的预训练模型")
        else:
            print("\n❌ 模型效果不理想")
            print("建议使用更好的预训练权重或其他模型")
            
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()