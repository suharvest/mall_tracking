"""测试更新后的ReID服务"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
import cv2
import time

def test_reid_service_creation():
    """测试ReID服务创建"""
    print("=== 测试ReID服务创建 ===")
    
    from mall_flow.reid.service import ReIDService
    
    try:
        # 创建ReID服务
        service = ReIDService()
        
        # 获取特征提取器信息
        if hasattr(service.feature_extractor, 'get_model_info'):
            model_info = service.feature_extractor.get_model_info()
            print(f"特征提取器信息: {model_info}")
        else:
            print("特征提取器: 简单CNN模型")
        
        # 获取全局追踪器阈值
        threshold = service.global_tracker.similarity_threshold
        print(f"相似度阈值: {threshold}")
        
        # 测试特征提取
        test_image = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)
        test_bbox = (50, 50, 200, 350)
        
        start_time = time.time()
        feature = service.feature_extractor.extract_from_bbox(test_image, test_bbox)
        extract_time = (time.time() - start_time) * 1000
        
        print(f"特征提取测试:")
        print(f"  特征维度: {feature.shape}")
        print(f"  特征范数: {np.linalg.norm(feature):.4f}")
        print(f"  提取时间: {extract_time:.2f}ms")
        print(f"  非零元素: {np.count_nonzero(np.abs(feature) > 0.01)}/512")
        
        # 测试两次提取的稳定性
        feature2 = service.feature_extractor.extract_from_bbox(test_image, test_bbox)
        consistency = np.dot(feature, feature2)
        print(f"  一致性: {consistency:.4f}")
        
        # 测试不同输入的区分度
        test_image2 = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)
        feature3 = service.feature_extractor.extract_from_bbox(test_image2, test_bbox)
        discrimination = np.dot(feature, feature3)
        print(f"  区分度: {discrimination:.4f}")
        
        # 评价
        if consistency > 0.95 and discrimination < 0.8:
            print("✅ 特征提取器工作正常")
            return True
        elif consistency > 0.9:
            print("⚠️ 特征提取器基本可用")
            return True
        else:
            print("❌ 特征提取器可能有问题")
            return False
            
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_global_tracker():
    """测试全局追踪器"""
    print("\n=== 测试全局追踪器 ===")
    
    from mall_flow.reid.service import ReIDService
    
    try:
        service = ReIDService()
        
        # 创建测试特征
        feature1 = np.random.randn(512).astype(np.float32)
        feature1 = feature1 / np.linalg.norm(feature1)
        
        feature2 = feature1 + np.random.randn(512) * 0.1  # 相似特征
        feature2 = feature2 / np.linalg.norm(feature2)
        
        feature3 = np.random.randn(512).astype(np.float32)  # 不同特征
        feature3 = feature3 / np.linalg.norm(feature3)
        
        # 模拟轨迹关联
        print("模拟轨迹关联:")
        
        # 第一个轨迹 (camera1)
        global_id1 = service.global_tracker.associate_track(
            camera_id="camera1",
            local_track_id=1,
            feature=feature1,
            position=(100, 100),
            timestamp=time.time(),
            faiss_index=service.faiss_index
        )
        print(f"  轨迹1: Local ID=1 -> Global ID={global_id1}")
        
        # 相似轨迹 (camera2) - 应该匹配到同一个global_id
        global_id2 = service.global_tracker.associate_track(
            camera_id="camera2", 
            local_track_id=10,
            feature=feature2,
            position=(200, 200),
            timestamp=time.time() + 0.5,
            faiss_index=service.faiss_index
        )
        print(f"  轨迹2(相似): Local ID=10 -> Global ID={global_id2}")
        
        # 不同轨迹 (camera1) - 应该得到新的global_id
        global_id3 = service.global_tracker.associate_track(
            camera_id="camera1",
            local_track_id=2,
            feature=feature3,
            position=(150, 150),
            timestamp=time.time() + 1.0,
            faiss_index=service.faiss_index
        )
        print(f"  轨迹3(不同): Local ID=2 -> Global ID={global_id3}")
        
        # 检查结果
        same_person_matched = (global_id1 == global_id2)
        different_person_separated = (global_id1 != global_id3)
        
        print(f"\n匹配结果:")
        print(f"  相同人物匹配: {'✅ 成功' if same_person_matched else '❌ 失败'}")
        print(f"  不同人物分离: {'✅ 成功' if different_person_separated else '❌ 失败'}")
        
        # 统计信息
        stats = service.global_tracker.get_stats()
        print(f"  全局轨迹统计: {stats}")
        
        success = same_person_matched and different_person_separated
        print(f"  总体评价: {'✅ 优秀' if success else '⚠️ 需要调优'}")
        
        return success
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主函数"""
    print("更新后的ReID服务测试")
    print("=" * 50)
    
    # 创建目录
    Path("debug").mkdir(exist_ok=True)
    
    # 测试服务创建
    service_ok = test_reid_service_creation()
    
    # 测试全局追踪器
    tracker_ok = test_global_tracker() if service_ok else False
    
    print("\n" + "=" * 50)
    print("测试总结:")
    print(f"- ReID服务创建: {'✅ 成功' if service_ok else '❌ 失败'}")
    print(f"- 全局追踪器: {'✅ 成功' if tracker_ok else '❌ 失败'}")
    
    if service_ok and tracker_ok:
        print("\n🎉 ReID服务更新成功！")
        print("建议:")
        print("1. 启动完整系统测试新的ReID功能")
        print("2. 检查前端是否显示全局ID")
        print("3. 根据实际数据调整阈值")
    elif service_ok:
        print("\n⚠️ ReID服务基本可用，但需要调优")
    else:
        print("\n❌ ReID服务需要修复")


if __name__ == "__main__":
    main()