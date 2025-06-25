#!/usr/bin/env python3
"""
调试Faiss索引问题
"""

import numpy as np
import faiss
from mall_flow.reid.service import FaissIndex, GlobalTracker

def test_faiss_index():
    """测试Faiss索引基本功能"""
    print("=== 测试Faiss索引 ===")
    
    # 创建FaissIndex
    faiss_index = FaissIndex(feature_dim=512, index_type="HNSW")
    
    # 创建测试特征
    feature1 = np.random.rand(512).astype(np.float32)
    feature1 = feature1 / np.linalg.norm(feature1)  # 归一化
    
    # 创建一个几乎相同的特征
    feature2 = feature1.copy()
    feature2 += np.random.normal(0, 0.001, 512)  # 添加微小噪声
    feature2 = feature2 / np.linalg.norm(feature2)  # 重新归一化
    
    # 计算相似度
    similarity = np.dot(feature1, feature2)
    print(f"特征相似度: {similarity:.6f}")
    
    # 添加第一个特征
    print("\n添加第一个特征 (global_id=1)")
    faiss_index.add_feature(1, feature1)
    print(f"索引中特征数量: {len(faiss_index.features)}")
    
    # 搜索第一个特征（应该找到自己）
    print("\n搜索第一个特征 (threshold=0.5)")
    results = faiss_index.search(feature1, k=5, threshold=0.5)
    print(f"搜索结果: {results}")
    
    # 搜索相似特征
    print(f"\n搜索相似特征 (threshold=0.5, 相似度={similarity:.6f})")
    results = faiss_index.search(feature2, k=5, threshold=0.5)
    print(f"搜索结果: {results}")
    
    # 测试更低的阈值
    print(f"\n搜索相似特征 (threshold=0.1)")
    results = faiss_index.search(feature2, k=5, threshold=0.1)
    print(f"搜索结果: {results}")

def test_global_tracker():
    """测试GlobalTracker"""
    print("\n=== 测试GlobalTracker ===")
    
    # 创建GlobalTracker
    tracker = GlobalTracker(
        similarity_threshold=0.1,  # 非常低的阈值
        max_distance=100.0,
        time_window=10.0
    )
    
    # 创建FaissIndex
    faiss_index = FaissIndex()
    
    # 创建测试特征
    feature1 = np.random.rand(512).astype(np.float32)
    feature1 = feature1 / np.linalg.norm(feature1)  # 归一化
    
    # 第一次关联
    print("\n第一次关联")
    global_id1 = tracker.associate_track(
        camera_id="PC",
        local_track_id=1,
        feature=feature1,
        position=(100.0, 100.0),
        timestamp=1000.0,
        faiss_index=faiss_index
    )
    print(f"分配的global_id: {global_id1}")
    print(f"Faiss索引特征数: {len(faiss_index.features)}")
    
    # 第二次关联（相同特征）
    print("\n第二次关联（相同特征）")
    global_id2 = tracker.associate_track(
        camera_id="PC",
        local_track_id=1,
        feature=feature1,
        position=(100.0, 100.0),
        timestamp=1001.0,
        faiss_index=faiss_index
    )
    print(f"分配的global_id: {global_id2}")
    print(f"Faiss索引特征数: {len(faiss_index.features)}")
    
    # 第三次关联（微小差异特征）
    feature2 = feature1.copy()
    feature2 += np.random.normal(0, 0.001, 512)
    feature2 = feature2 / np.linalg.norm(feature2)
    similarity = np.dot(feature1, feature2)
    
    print(f"\n第三次关联（相似特征，相似度={similarity:.6f}）")
    global_id3 = tracker.associate_track(
        camera_id="PC",
        local_track_id=1,
        feature=feature2,
        position=(100.0, 100.0),
        timestamp=1002.0,
        faiss_index=faiss_index
    )
    print(f"分配的global_id: {global_id3}")
    print(f"Faiss索引特征数: {len(faiss_index.features)}")

def test_raw_faiss():
    """测试原始Faiss API"""
    print("\n=== 测试原始Faiss API ===")
    
    # 创建索引
    index = faiss.IndexHNSWFlat(512, 16)
    index.hnsw.efConstruction = 64
    index.hnsw.efSearch = 32
    
    # 创建特征
    feature1 = np.random.rand(512).astype(np.float32)
    feature1 = feature1 / np.linalg.norm(feature1)
    
    feature2 = feature1.copy()
    feature2 += np.random.normal(0, 0.001, 512)
    feature2 = feature2 / np.linalg.norm(feature2)
    
    similarity = np.dot(feature1, feature2)
    print(f"特征相似度: {similarity:.6f}")
    
    # 添加特征
    print("\n添加第一个特征")
    index.add(feature1.reshape(1, -1))
    print(f"索引大小: {index.ntotal}")
    
    # 搜索
    print("\n搜索相同特征")
    distances, indices = index.search(feature1.reshape(1, -1), k=1)
    print(f"距离: {distances[0]}, 索引: {indices[0]}")
    
    print("\n搜索相似特征")
    distances, indices = index.search(feature2.reshape(1, -1), k=1)
    print(f"距离: {distances[0]}, 索引: {indices[0]}")

if __name__ == "__main__":
    test_faiss_index()
    test_global_tracker()
    test_raw_faiss()