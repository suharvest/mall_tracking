"""ReID集成测试脚本"""

import os
import sys
import time
import numpy as np
import cv2
import msgpack
import zmq
from pathlib import Path

# 添加项目路径
sys.path.append(str(Path(__file__).parent.parent.parent))

from mall_flow.reid.service import (
    ReIDService, 
    FeatureExtractor, 
    FaissIndex, 
    GlobalTracker
)
from mall_flow.utils.zmq_utils import create_pub_socket as create_publisher
from mall_flow.utils import get_logger


def test_basic_reid_components():
    """测试ReID基础组件"""
    print("=== 测试ReID基础组件 ===")
    
    # 1. 测试特征提取器
    print("\n1. 测试特征提取器")
    extractor = FeatureExtractor(device="cpu")
    
    # 创建测试图像
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    test_bbox = (100, 100, 200, 400)
    
    feature = extractor.extract_from_bbox(test_image, test_bbox)
    print(f"   特征维度: {feature.shape}")
    print(f"   特征范数: {np.linalg.norm(feature):.4f}")
    print(f"   特征均值: {feature.mean():.4f}")
    print(f"   特征标准差: {feature.std():.4f}")
    
    # 2. 测试Faiss索引
    print("\n2. 测试Faiss索引")
    index = FaissIndex(feature_dim=512, index_type="Flat")
    
    # 添加一些特征
    for i in range(5):
        test_feature = np.random.randn(512).astype(np.float32)
        test_feature = test_feature / np.linalg.norm(test_feature)
        index.add_feature(global_id=i, feature=test_feature)
    
    print(f"   索引大小: {index.get_size()}")
    
    # 搜索测试
    results = index.search(feature, k=3, threshold=0.0)
    print(f"   搜索结果: {results}")
    
    # 3. 测试全局追踪器
    print("\n3. 测试全局追踪器")
    tracker = GlobalTracker(
        similarity_threshold=0.5,
        max_distance=10.0,
        time_window=2.0
    )
    
    # 添加一个轨迹
    global_id = tracker.associate_track(
        camera_id="test_camera",
        local_track_id=1,
        feature=feature,
        position=(150.0, 250.0),
        timestamp=time.time(),
        faiss_index=index
    )
    
    print(f"   分配的全局ID: {global_id}")
    stats = tracker.get_stats()
    print(f"   追踪器统计: {stats}")
    
    return True


def test_reid_with_real_images():
    """使用真实图像测试ReID"""
    print("\n=== 使用真实图像测试ReID ===")
    
    extractor = FeatureExtractor(device="cpu")
    index = FaissIndex()
    tracker = GlobalTracker()
    
    # 创建有明显差异的测试图像
    test_image = np.zeros((600, 800, 3), dtype=np.uint8)
    
    # 绘制不同颜色的矩形（模拟不同的人）
    cv2.rectangle(test_image, (100, 100), (200, 400), (255, 0, 0), -1)  # 蓝色人
    cv2.rectangle(test_image, (300, 150), (400, 450), (0, 255, 0), -1)  # 绿色人
    cv2.rectangle(test_image, (500, 100), (600, 400), (0, 0, 255), -1)  # 红色人
    
    # 提取特征
    bboxes = [
        (100, 100, 200, 400),  # 蓝色人
        (300, 150, 400, 450),  # 绿色人  
        (500, 100, 600, 400),  # 红色人
    ]
    
    features = []
    global_ids = []
    
    print("\n提取特征并分配全局ID:")
    for i, bbox in enumerate(bboxes):
        # 提取特征
        feature = extractor.extract_from_bbox(test_image, bbox)
        features.append(feature)
        
        # 分配全局ID
        global_id = tracker.associate_track(
            camera_id=f"camera_{i % 2}",
            local_track_id=i,
            feature=feature,
            position=((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2),
            timestamp=time.time() + i * 0.1,
            faiss_index=index
        )
        global_ids.append(global_id)
        
        print(f"   BBox {i}: Global ID = {global_id}")
    
    # 计算相似度
    print("\n特征相似度矩阵:")
    for i in range(len(features)):
        print(f"   ", end="")
        for j in range(len(features)):
            sim = np.dot(features[i], features[j])
            print(f"{sim:6.3f}", end=" ")
        print()
    
    # 测试跨摄像头匹配
    print("\n测试跨摄像头匹配:")
    
    # 模拟同一个人在不同摄像头出现（添加一些噪声）
    bbox_cam2 = (150, 120, 250, 420)
    feature_cam2 = extractor.extract_from_bbox(test_image, bbox_cam2)
    
    # 添加噪声模拟特征变化
    noise = np.random.randn(512) * 0.1
    feature_cam2 = feature_cam2 + noise
    feature_cam2 = feature_cam2 / np.linalg.norm(feature_cam2)
    
    # 尝试关联
    global_id_cam2 = tracker.associate_track(
        camera_id="camera_2",
        local_track_id=10,
        feature=feature_cam2,
        position=(200.0, 270.0),
        timestamp=time.time() + 1.0,
        faiss_index=index
    )
    
    print(f"   新检测的全局ID: {global_id_cam2}")
    print(f"   是否匹配到蓝色人: {'是' if global_id_cam2 == global_ids[0] else '否'}")
    
    # 显示统计
    stats = tracker.get_stats()
    print(f"\n最终统计: {stats}")
    
    return True


def test_reid_service():
    """测试完整的ReID服务"""
    print("\n=== 测试ReID服务 ===")
    
    # 创建ReID服务
    service = ReIDService(
        similarity_threshold=0.5,
        max_distance=15.0,
        time_window=3.0
    )
    
    print("启动ReID服务...")
    service.start()
    
    # 等待服务启动
    time.sleep(1)
    
    # 创建发布者模拟追踪数据
    publisher = create_publisher()
    
    # 创建测试数据
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    _, jpeg_data = cv2.imencode('.jpg', test_image)
    
    # 发送一些追踪数据
    print("\n发送测试追踪数据...")
    for i in range(3):
        tracks_data = {
            "camera_id": f"test_camera_{i}",
            "timestamp": time.time(),
            "frame_data": jpeg_data.tobytes(),
            "detections": [
                {
                    "track_id": j,
                    "bbox": [100 + j*50, 100, 200 + j*50, 400],
                    "confidence": 0.8 + j*0.05
                } for j in range(2)
            ]
        }
        
        topic = f"tracks.test_camera_{i}".encode()
        data = msgpack.packb(tracks_data, use_bin_type=True)
        publisher.send_multipart([topic, data])
        
        print(f"   发送摄像头 test_camera_{i} 的追踪数据")
        time.sleep(0.1)
    
    # 等待处理
    time.sleep(2)
    
    # 获取统计信息
    stats = service.get_stats()
    print(f"\n服务统计: {stats}")
    
    # 停止服务
    print("\n停止ReID服务...")
    service.stop()
    
    publisher.close()
    
    return stats.get("processed_count", 0) > 0


def test_reid_performance():
    """测试ReID性能"""
    print("\n=== 测试ReID性能 ===")
    
    extractor = FeatureExtractor(device="cpu")
    
    # 创建测试数据
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    test_bbox = (100, 100, 200, 400)
    
    # 预热
    for _ in range(5):
        extractor.extract_from_bbox(test_image, test_bbox)
    
    # 性能测试
    num_iterations = 50
    start_time = time.time()
    
    for i in range(num_iterations):
        feature = extractor.extract_from_bbox(test_image, test_bbox)
    
    total_time = time.time() - start_time
    avg_time = total_time / num_iterations * 1000
    fps = num_iterations / total_time
    
    print(f"   平均提取时间: {avg_time:.2f}ms")
    print(f"   处理帧率: {fps:.1f} FPS")
    
    # 测试批处理性能
    print("\n测试批处理性能:")
    batch_sizes = [1, 5, 10]
    
    for batch_size in batch_sizes:
        bboxes = [(100 + i*20, 100, 200 + i*20, 400) for i in range(batch_size)]
        
        start_time = time.time()
        for bbox in bboxes:
            feature = extractor.extract_from_bbox(test_image, bbox)
        
        total_time = time.time() - start_time
        avg_time = total_time / batch_size * 1000
        
        print(f"   批大小 {batch_size}: 平均 {avg_time:.2f}ms/人")
    
    return avg_time < 50  # 目标: 小于50ms


def main():
    """主测试函数"""
    print("ReID功能集成测试")
    print("=" * 50)
    
    # 创建必要的目录
    Path("debug").mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    
    # 运行测试
    tests = [
        ("基础组件测试", test_basic_reid_components),
        ("真实图像测试", test_reid_with_real_images),
        ("性能测试", test_reid_performance),
        ("服务集成测试", test_reid_service),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            print(f"\n{'='*20} {test_name} {'='*20}")
            result = test_func()
            results.append((test_name, "✅ 通过" if result else "❌ 失败"))
        except Exception as e:
            print(f"\n错误: {e}")
            results.append((test_name, f"❌ 错误: {str(e)[:50]}"))
    
    # 显示测试总结
    print("\n" + "=" * 50)
    print("测试总结:")
    for test_name, result in results:
        print(f"  {test_name}: {result}")
    
    print("\n当前ReID系统状态:")
    print("- 特征提取器: 使用简化CNN (未训练)")
    print("- 特征相似度: 不同对象相似度过高 (>0.9)")
    print("- 解决方案: 需要预训练模型或边缘优化模型")
    print("- 推荐: 使用MobileNetV3或OSNet预训练权重")


if __name__ == "__main__":
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    main()