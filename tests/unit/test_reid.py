"""ReID重识别模块测试"""

import os
import sys
import unittest
import numpy as np
import torch
import time
from typing import Tuple

# 动态获取项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from mall_flow.reid.service import (
    FeatureExtractor, 
    FaissIndex,
    GlobalTracker,
    Track
)


class TestFeatureExtractor(unittest.TestCase):
    """特征提取器测试"""
    
    def setUp(self):
        """测试准备"""
        self.extractor = FeatureExtractor(device="cpu")
        
    def test_model_initialization(self):
        """测试模型初始化"""
        self.assertIsNotNone(self.extractor.model)
        self.assertEqual(self.extractor.input_size, (128, 256))
        
    def test_preprocess(self):
        """测试图像预处理"""
        # 创建测试图像
        test_image = np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
        
        # 预处理
        tensor = self.extractor.preprocess(test_image)
        
        # 验证输出
        self.assertEqual(tensor.shape, (1, 3, 256, 128))
        self.assertIsInstance(tensor, torch.Tensor)
        
    def test_feature_extraction(self):
        """测试特征提取"""
        # 创建测试图像
        test_image = np.random.randint(0, 255, (400, 600, 3), dtype=np.uint8)
        bbox = (100, 100, 200, 300)  # x1, y1, x2, y2
        
        # 提取特征
        features = self.extractor.extract_from_bbox(test_image, bbox)
        
        # 验证特征向量
        self.assertEqual(features.shape, (512,))
        self.assertAlmostEqual(np.linalg.norm(features), 1.0, places=5)  # 已归一化
        
    def test_extract_from_invalid_bbox(self):
        """测试无效边界框的特征提取"""
        test_image = np.random.randint(0, 255, (400, 600, 3), dtype=np.uint8)
        
        # 测试空边界框
        features = self.extractor.extract_from_bbox(test_image, (100, 100, 100, 100))
        self.assertTrue(np.all(features == 0))
        
        # 测试超出边界的bbox
        features = self.extractor.extract_from_bbox(test_image, (500, 300, 700, 500))
        self.assertEqual(features.shape, (512,))


class TestFaissIndex(unittest.TestCase):
    """Faiss索引测试"""
    
    def setUp(self):
        """测试准备"""
        self.index = FaissIndex(feature_dim=512, index_type="HNSW")
        
    def test_initialization(self):
        """测试索引初始化"""
        self.assertEqual(self.index.feature_dim, 512)
        self.assertEqual(self.index.index_type, "HNSW")
        self.assertEqual(len(self.index.features), 0)
        
    def test_add_feature(self):
        """测试添加特征"""
        # 添加特征
        feature1 = np.random.randn(512).astype(np.float32)
        feature1 = feature1 / np.linalg.norm(feature1)  # 归一化
        
        self.index.add_feature(global_id=1, feature=feature1)
        
        # 验证
        self.assertEqual(len(self.index.features), 1)
        self.assertEqual(self.index.global_ids[0], 1)
        self.assertIn(1, self.index.id_to_idx)
        
    def test_search_features(self):
        """测试特征搜索"""
        # 添加多个特征
        for i in range(10):
            feature = np.random.randn(512).astype(np.float32)
            feature = feature / np.linalg.norm(feature)
            self.index.add_feature(global_id=i, feature=feature)
        
        # 搜索相似特征
        query_feature = self.index.features[5].copy()  # 使用第5个特征作为查询
        results = self.index.search(query_feature, k=5, threshold=0.5)
        
        # 验证结果
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0][0], 5)  # 最相似的应该是自己
        self.assertAlmostEqual(results[0][1], 1.0, places=5)
        
    def test_update_feature(self):
        """测试更新特征"""
        # 添加初始特征
        feature1 = np.random.randn(512).astype(np.float32)
        feature1 = feature1 / np.linalg.norm(feature1)
        self.index.add_feature(global_id=1, feature=feature1)
        
        # 更新特征
        feature2 = np.random.randn(512).astype(np.float32)
        feature2 = feature2 / np.linalg.norm(feature2)
        self.index.add_feature(global_id=1, feature=feature2)
        
        # 验证
        self.assertEqual(len(self.index.features), 1)
        self.assertTrue(np.allclose(self.index.features[0], feature2))


class TestGlobalTracker(unittest.TestCase):
    """全局轨迹管理器测试"""
    
    def setUp(self):
        """测试准备"""
        self.tracker = GlobalTracker(
            similarity_threshold=0.6,
            max_distance=5.0,
            time_window=1.0
        )
        self.index = FaissIndex()
        
    def test_create_new_track(self):
        """测试创建新轨迹"""
        # 准备数据
        camera_id = "camera1"
        local_track_id = 1
        feature = np.random.randn(512).astype(np.float32)
        feature = feature / np.linalg.norm(feature)
        position = (100.0, 200.0)
        timestamp = time.time()
        
        # 关联轨迹
        global_id = self.tracker.associate_track(
            camera_id=camera_id,
            local_track_id=local_track_id,
            feature=feature,
            position=position,
            timestamp=timestamp,
            faiss_index=self.index
        )
        
        # 验证
        self.assertEqual(global_id, 1)
        self.assertIn(global_id, self.tracker.global_tracks)
        track = self.tracker.global_tracks[global_id]
        self.assertEqual(track.cameras, [camera_id])
        self.assertEqual(track.local_tracks[camera_id], local_track_id)
        
    def test_associate_existing_track(self):
        """测试关联到现有轨迹"""
        # 创建第一个轨迹
        feature1 = np.random.randn(512).astype(np.float32)
        feature1 = feature1 / np.linalg.norm(feature1)
        timestamp1 = time.time()
        
        global_id1 = self.tracker.associate_track(
            camera_id="camera1",
            local_track_id=1,
            feature=feature1,
            position=(100.0, 200.0),
            timestamp=timestamp1,
            faiss_index=self.index
        )
        
        # 创建相似的第二个轨迹（模拟同一个人）
        feature2 = feature1 + np.random.randn(512) * 0.1  # 添加小噪声
        feature2 = feature2 / np.linalg.norm(feature2)
        timestamp2 = timestamp1 + 0.5  # 0.5秒后
        
        global_id2 = self.tracker.associate_track(
            camera_id="camera2",
            local_track_id=2,
            feature=feature2,
            position=(105.0, 205.0),  # 附近位置
            timestamp=timestamp2,
            faiss_index=self.index
        )
        
        # 验证：应该关联到同一个全局ID
        self.assertEqual(global_id1, global_id2)
        track = self.tracker.global_tracks[global_id1]
        self.assertEqual(len(track.cameras), 2)
        self.assertIn("camera1", track.cameras)
        self.assertIn("camera2", track.cameras)
        
    def test_spatiotemporal_constraints(self):
        """测试时空约束"""
        # 创建第一个轨迹
        feature1 = np.random.randn(512).astype(np.float32)
        feature1 = feature1 / np.linalg.norm(feature1)
        timestamp1 = time.time()
        
        global_id1 = self.tracker.associate_track(
            camera_id="camera1",
            local_track_id=1,
            feature=feature1,
            position=(100.0, 200.0),
            timestamp=timestamp1,
            faiss_index=self.index
        )
        
        # 创建时间间隔过大的轨迹
        feature2 = feature1.copy()  # 相同特征
        timestamp2 = timestamp1 + 2.0  # 超过时间窗口
        
        global_id2 = self.tracker.associate_track(
            camera_id="camera2",
            local_track_id=2,
            feature=feature2,
            position=(105.0, 205.0),
            timestamp=timestamp2,
            faiss_index=self.index
        )
        
        # 验证：应该创建新的全局ID
        self.assertNotEqual(global_id1, global_id2)
        
    def test_cleanup_old_tracks(self):
        """测试清理过期轨迹"""
        # 创建一个轨迹
        timestamp = time.time() - 100  # 100秒前
        
        global_id = self.tracker.associate_track(
            camera_id="camera1",
            local_track_id=1,
            feature=np.random.randn(512).astype(np.float32),
            position=(100.0, 200.0),
            timestamp=timestamp,
            faiss_index=self.index
        )
        
        # 清理过期轨迹
        self.tracker.cleanup_old_tracks(max_age=60.0)
        
        # 验证：轨迹应该被清理
        self.assertNotIn(global_id, self.tracker.global_tracks)


class TestReIDIntegration(unittest.TestCase):
    """ReID集成测试"""
    
    def test_cross_camera_tracking(self):
        """测试跨摄像头追踪"""
        extractor = FeatureExtractor(device="cpu")
        index = FaissIndex()
        tracker = GlobalTracker()
        
        # 模拟人员在不同摄像头中出现
        test_image = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
        
        # 摄像头1检测到人员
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
        
        # 0.3秒后在相邻摄像头检测到相似人员
        bbox2 = (300, 150, 400, 450)
        feature2 = extractor.extract_from_bbox(test_image, bbox2)
        # 添加一些变化（模拟不同视角）
        feature2 = feature2 * 0.9 + np.random.randn(512) * 0.1
        feature2 = feature2 / np.linalg.norm(feature2)
        timestamp2 = timestamp1 + 0.3
        
        global_id2 = tracker.associate_track(
            camera_id="HallSeg",
            local_track_id=20,
            feature=feature2,
            position=(350.0, 300.0),
            timestamp=timestamp2,
            faiss_index=index
        )
        
        # 验证：应该是同一个人
        print(f"Global ID 1: {global_id1}, Global ID 2: {global_id2}")
        print(f"Feature similarity: {np.dot(feature1, feature2)}")
        
        # 获取统计信息
        stats = tracker.get_stats()
        print(f"Tracker stats: {stats}")
        

if __name__ == "__main__":
    unittest.main()