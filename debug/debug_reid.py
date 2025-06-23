"""ReID调试脚本"""

import numpy as np
import time
from mall_flow.reid.service import (
    FeatureExtractor, 
    FaissIndex,
    GlobalTracker
)


def test_feature_similarity():
    """测试特征相似度"""
    print("=== 测试特征相似度 ===")
    
    extractor = FeatureExtractor(device="cpu")
    
    # 创建测试图像
    test_image = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
    
    # 提取两个不同位置的特征
    bbox1 = (100, 100, 200, 400)
    bbox2 = (300, 150, 400, 450)
    
    feature1 = extractor.extract_from_bbox(test_image, bbox1)
    feature2 = extractor.extract_from_bbox(test_image, bbox2)
    
    # 计算相似度
    similarity = np.dot(feature1, feature2)
    print(f"不同bbox的特征相似度: {similarity:.4f}")
    
    # 测试相同bbox
    feature3 = extractor.extract_from_bbox(test_image, bbox1)
    similarity_same = np.dot(feature1, feature3)
    print(f"相同bbox的特征相似度: {similarity_same:.4f}")
    
    # 测试添加噪声后的相似度
    feature_noise = feature1 + np.random.randn(512) * 0.1
    feature_noise = feature_noise / np.linalg.norm(feature_noise)
    similarity_noise = np.dot(feature1, feature_noise)
    print(f"添加噪声后的特征相似度: {similarity_noise:.4f}")
    

def test_faiss_search():
    """测试Faiss搜索"""
    print("\n=== 测试Faiss搜索 ===")
    
    index = FaissIndex(feature_dim=512, index_type="HNSW")
    
    # 添加10个特征
    features = []
    for i in range(10):
        feature = np.random.randn(512).astype(np.float32)
        feature = feature / np.linalg.norm(feature)
        features.append(feature)
        index.add_feature(global_id=i, feature=feature)
    
    # 搜索每个特征
    for i, query_feature in enumerate(features):
        results = index.search(query_feature, k=3, threshold=0.0)
        print(f"\n查询特征 {i}:")
        for global_id, similarity in results:
            print(f"  - Global ID: {global_id}, 相似度: {similarity:.4f}")
            

def test_global_tracker():
    """测试全局追踪器"""
    print("\n=== 测试全局追踪器 ===")
    
    extractor = FeatureExtractor(device="cpu")
    index = FaissIndex()
    tracker = GlobalTracker(
        similarity_threshold=0.5,  # 降低阈值
        max_distance=10.0,  # 增加距离阈值
        time_window=2.0  # 增加时间窗口
    )
    
    # 创建测试图像
    test_image = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
    
    # 第一个检测
    bbox1 = (100, 100, 200, 400)
    feature1 = extractor.extract_from_bbox(test_image, bbox1)
    timestamp1 = time.time()
    
    global_id1 = tracker.associate_track(
        camera_id="HallWide",
        local_track_id=10,
        feature=feature1,
        position=(150.0, 250.0),
        timestamp=timestamp1,
        faiss_index=index
    )
    print(f"\n第一个轨迹 - Global ID: {global_id1}")
    
    # 第二个检测（相似特征）
    feature2 = feature1 * 0.9 + np.random.randn(512) * 0.1
    feature2 = feature2 / np.linalg.norm(feature2)
    timestamp2 = timestamp1 + 0.5
    
    similarity = np.dot(feature1, feature2)
    print(f"两个特征的相似度: {similarity:.4f}")
    
    # 搜索相似特征
    search_results = index.search(feature2, k=5, threshold=0.0)
    print(f"Faiss搜索结果: {search_results}")
    
    global_id2 = tracker.associate_track(
        camera_id="HallSeg", 
        local_track_id=20,
        feature=feature2,
        position=(200.0, 300.0),  # 相对近的位置
        timestamp=timestamp2,
        faiss_index=index
    )
    print(f"第二个轨迹 - Global ID: {global_id2}")
    
    if global_id1 == global_id2:
        print("✅ 成功关联到同一个全局ID")
    else:
        print("❌ 创建了新的全局ID")
        
    # 查看统计
    stats = tracker.get_stats()
    print(f"\n追踪器统计: {stats}")
    

def test_reid_parameters():
    """测试不同的ReID参数"""
    print("\n=== 测试ReID参数影响 ===")
    
    # 测试不同相似度阈值
    thresholds = [0.3, 0.5, 0.7, 0.9]
    
    for threshold in thresholds:
        print(f"\n相似度阈值: {threshold}")
        
        index = FaissIndex()
        tracker = GlobalTracker(
            similarity_threshold=threshold,
            max_distance=10.0,
            time_window=2.0
        )
        
        # 添加一个特征
        feature1 = np.random.randn(512).astype(np.float32)
        feature1 = feature1 / np.linalg.norm(feature1)
        
        global_id1 = tracker.associate_track(
            camera_id="camera1",
            local_track_id=1,
            feature=feature1,
            position=(100.0, 100.0),
            timestamp=time.time(),
            faiss_index=index
        )
        
        # 测试不同相似度的特征
        for noise_level in [0.05, 0.1, 0.2, 0.3]:
            feature2 = feature1 + np.random.randn(512) * noise_level
            feature2 = feature2 / np.linalg.norm(feature2)
            
            similarity = np.dot(feature1, feature2)
            
            global_id2 = tracker.associate_track(
                camera_id="camera2",
                local_track_id=2,
                feature=feature2,
                position=(110.0, 110.0),
                timestamp=time.time() + 0.1,
                faiss_index=index
            )
            
            match = "✅" if global_id1 == global_id2 else "❌"
            print(f"  噪声级别: {noise_level:.2f}, 相似度: {similarity:.4f}, 匹配: {match}")


if __name__ == "__main__":
    test_feature_similarity()
    test_faiss_search()
    test_global_tracker()
    test_reid_parameters()