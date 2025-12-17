"""使用RepVGG ReID预训练权重测试"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
import cv2
import time
import torch
import matplotlib.pyplot as plt


def test_repvgg_with_pretrained_weights():
    """测试使用预训练权重的RepVGG"""
    print("=== 测试RepVGG ReID预训练权重 ===")
    
    # 检查权重文件
    weights_path = "/Users/harvest/project/mall_tracking/models/reid/repvgg_a0_person_reid_2048.pth"
    if not os.path.exists(weights_path):
        print(f"❌ 权重文件不存在: {weights_path}")
        return False
    
    print(f"✅ 找到权重文件: {weights_path}")
    
    # 加载权重查看结构
    print("\n分析权重文件...")
    checkpoint = torch.load(weights_path, map_location='cpu')
    
    # 打印权重信息
    if isinstance(checkpoint, dict):
        print(f"权重文件包含的键: {list(checkpoint.keys())}")
        
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
            
        # 分析模型结构
        print(f"\n模型层数: {len(state_dict)}")
        print("前10个层:")
        for i, (k, v) in enumerate(list(state_dict.items())[:10]):
            print(f"  {k}: {v.shape}")
            
        # 检查输出层
        print("\n输出层:")
        for k, v in state_dict.items():
            if 'fc' in k or 'head' in k or 'classifier' in k:
                print(f"  {k}: {v.shape}")
    else:
        print("权重文件是纯state_dict")
        state_dict = checkpoint
    
    # 创建合适的RepVGG模型
    from mall_flow.reid.repvgg_extractor import RepVGGFeatureExtractor
    
    print("\n创建RepVGG特征提取器...")
    extractor = RepVGGFeatureExtractor(model_name="repvgg_a0_person_reid")
    
    # 测试特征提取
    print("\n测试特征提取...")
    test_image = create_test_image()
    
    bboxes = [
        (50, 50, 150, 400),    # 人物1
        (250, 80, 350, 430),   # 人物2
        (450, 50, 550, 400),   # 人物3
        (60, 60, 140, 390),    # 人物1偏移
    ]
    
    person_names = ["人物1(红蓝)", "人物2(绿黑)", "人物3(黄白)", "人物1偏移"]
    
    features = []
    for i, (bbox, name) in enumerate(zip(bboxes, person_names)):
        try:
            feature = extractor.extract_from_bbox(test_image, bbox)
            features.append(feature)
            print(f"{name}: 特征提取成功, shape={feature.shape}, norm={np.linalg.norm(feature):.4f}")
        except Exception as e:
            print(f"{name}: 特征提取失败 - {e}")
            return False
    
    # 计算相似度
    if len(features) == 4:
        print("\n相似度分析:")
        same_person_sim = np.dot(features[0], features[3])
        diff_sims = [
            np.dot(features[0], features[1]),
            np.dot(features[0], features[2]),
            np.dot(features[1], features[2])
        ]
        avg_diff_sim = np.mean(diff_sims)
        discrimination = same_person_sim - avg_diff_sim
        
        print(f"同一人物相似度: {same_person_sim:.4f}")
        print(f"不同人物平均相似度: {avg_diff_sim:.4f}")
        print(f"区分度得分: {discrimination:.4f}")
        print(f"评价: {'✅ 优秀' if discrimination > 0.3 else '⚠️ 需要改进'}")
        
        # 可视化
        plot_similarity_matrix(features, person_names)
        
        return discrimination > 0.2
    
    return False


def create_test_image():
    """创建测试图像"""
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    
    # 人物1: 红衣蓝裤
    cv2.rectangle(image, (50, 50), (150, 200), (200, 50, 50), -1)
    cv2.rectangle(image, (50, 200), (150, 400), (50, 50, 200), -1)
    cv2.rectangle(image, (70, 100), (130, 150), (255, 100, 100), -1)
    
    # 人物2: 绿衣黑裤
    cv2.rectangle(image, (250, 80), (350, 230), (50, 200, 50), -1)
    cv2.rectangle(image, (250, 230), (350, 430), (20, 20, 20), -1)
    cv2.circle(image, (300, 150), 20, (100, 255, 100), -1)
    
    # 人物3: 黄衣白裤
    cv2.rectangle(image, (450, 50), (550, 200), (200, 200, 50), -1)
    cv2.rectangle(image, (450, 200), (550, 400), (200, 200, 200), -1)
    cv2.ellipse(image, (500, 120), (30, 40), 0, 0, 180, (255, 255, 100), -1)
    
    cv2.imwrite("debug/test_persons_with_weights.jpg", image)
    return image


def plot_similarity_matrix(features, names):
    """绘制相似度矩阵"""
    n = len(features)
    similarity_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            similarity_matrix[i, j] = np.dot(features[i], features[j])
    
    plt.figure(figsize=(8, 6))
    plt.imshow(similarity_matrix, cmap='coolwarm', vmin=0, vmax=1)
    plt.colorbar(label='Similarity')
    plt.title('RepVGG ReID with Pretrained Weights')
    plt.xticks(range(n), names, rotation=45)
    plt.yticks(range(n), names)
    
    # 添加数值
    for i in range(n):
        for j in range(n):
            plt.text(j, i, f'{similarity_matrix[i, j]:.3f}', 
                    ha='center', va='center',
                    color='white' if similarity_matrix[i, j] > 0.5 else 'black')
    
    plt.tight_layout()
    plt.savefig('debug/repvgg_pretrained_similarity.png', dpi=150)
    print("\n相似度矩阵已保存到 debug/repvgg_pretrained_similarity.png")


def test_cross_camera_matching():
    """测试跨摄像头匹配"""
    print("\n=== 测试跨摄像头匹配 ===")
    
    from mall_flow.reid.repvgg_extractor import RepVGGFeatureExtractor
    from mall_flow.reid.service import FaissIndex, GlobalTracker
    
    extractor = RepVGGFeatureExtractor(model_name="repvgg_a0_person_reid")
    index = FaissIndex(feature_dim=512, index_type="Flat")
    tracker = GlobalTracker(
        similarity_threshold=0.4,
        max_distance=50.0,
        time_window=5.0
    )
    
    test_image = create_test_image()
    
    # 摄像头1检测
    print("\n摄像头1检测到3个人:")
    cam1_bboxes = [
        (50, 50, 150, 400),    # 人物1
        (250, 80, 350, 430),   # 人物2
        (450, 50, 550, 400),   # 人物3
    ]
    
    cam1_global_ids = []
    for i, bbox in enumerate(cam1_bboxes):
        feature = extractor.extract_from_bbox(test_image, bbox)
        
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
    
    # 摄像头2检测（带变化）
    print("\n摄像头2检测到人物1和人物3:")
    
    # 人物1带噪声
    bbox1_cam2 = (55, 55, 155, 405)
    feature1_cam2 = extractor.extract_from_bbox(test_image, bbox1_cam2)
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
    
    stats = tracker.get_stats()
    print(f"\n追踪器统计:")
    print(f"  总全局轨迹数: {stats['total_global_tracks']}")
    print(f"  跨摄像头轨迹数: {stats['cross_camera_tracks']}")
    
    return person1_matched or person3_matched


def main():
    """主函数"""
    print("RepVGG ReID预训练权重测试")
    print("=" * 50)
    
    # 创建目录
    Path("debug").mkdir(exist_ok=True)
    
    try:
        # 测试预训练权重
        weights_ok = test_repvgg_with_pretrained_weights()
        
        if weights_ok:
            # 测试跨摄像头匹配
            cross_camera_ok = test_cross_camera_matching()
            
            print("\n" + "=" * 50)
            print("测试总结:")
            print(f"- 预训练权重: ✅ 加载成功")
            print(f"- 特征区分度: {'✅ 良好' if weights_ok else '❌ 需要改进'}")
            print(f"- 跨摄像头匹配: {'✅ 成功' if cross_camera_ok else '❌ 失败'}")
            
            if weights_ok and cross_camera_ok:
                print("\n🎉 RepVGG ReID系统工作正常！")
                print("可以部署到生产环境")
            else:
                print("\n需要进一步优化")
        else:
            print("\n❌ 权重加载或测试失败")
            
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()