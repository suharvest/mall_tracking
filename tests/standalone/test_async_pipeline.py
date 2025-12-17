#!/usr/bin/env python3
"""测试异步流水线基本功能"""

import asyncio
import sys
import time
import traceback
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from mall_flow.utils import setup_logging, get_logger


async def test_basic_imports():
    """测试基本导入"""
    logger = get_logger("test_imports")
    
    try:
        # 测试特征提取器
        from mall_flow.reid.extractor import FeatureExtractor
        extractor = FeatureExtractor("cpu")
        logger.info("✅ FeatureExtractor 导入成功")
        
        # 测试坐标投影器
        from mall_flow.calib.projector import CoordinateProjector
        projector = CoordinateProjector()
        logger.info("✅ CoordinateProjector 导入成功")
        
        # 测试简化融合器
        from mall_flow.fusion.simple_fusion import SimpleFusion
        fusion = SimpleFusion()
        logger.info("✅ SimpleFusion 导入成功")
        
        # 测试异步API
        from mall_flow.api.async_main import app, gateway
        logger.info("✅ AsyncAPI 导入成功")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ 导入失败: {e}")
        traceback.print_exc()
        return False


async def test_feature_extractor():
    """测试特征提取器"""
    logger = get_logger("test_extractor")
    
    try:
        from mall_flow.reid.extractor import FeatureExtractor
        import numpy as np
        
        # 创建测试图像
        test_image = np.random.randint(0, 255, (100, 50, 3), dtype=np.uint8)
        
        extractor = FeatureExtractor("cpu")
        feature = extractor.extract_feature(test_image)
        
        if feature is not None and feature.shape[0] == 256:
            logger.info(f"✅ 特征提取成功: shape={feature.shape}")
            return True
        else:
            logger.error(f"❌ 特征提取失败: shape={feature.shape if feature is not None else None}")
            return False
            
    except Exception as e:
        logger.error(f"❌ 特征提取器测试失败: {e}")
        traceback.print_exc()
        return False


async def test_coordinate_projector():
    """测试坐标投影器"""
    logger = get_logger("test_projector")
    
    try:
        from mall_flow.calib.projector import CoordinateProjector
        
        projector = CoordinateProjector()
        
        # 测试投影（即使没有标定文件也应该返回默认值）
        bbox = (100, 100, 200, 200)
        world_pos = projector.project_to_world(bbox, "test_camera")
        
        if world_pos is not None and len(world_pos) == 2:
            logger.info(f"✅ 坐标投影成功: {world_pos}")
            return True
        else:
            logger.error(f"❌ 坐标投影失败: {world_pos}")
            return False
            
    except Exception as e:
        logger.error(f"❌ 坐标投影器测试失败: {e}")
        traceback.print_exc()
        return False


async def test_simple_fusion():
    """测试简化融合器"""
    logger = get_logger("test_fusion")
    
    try:
        from mall_flow.fusion.simple_fusion import SimpleFusion
        import numpy as np
        
        fusion = SimpleFusion()
        
        # 创建测试观测
        observations = [
            {
                "camera_id": "cam1",
                "local_track_id": 1,
                "timestamp": time.time(),
                "feature": np.random.random(256).astype(np.float32),
                "world_position": (10.0, 20.0),
                "confidence": 0.8,
                "bbox": (100, 100, 200, 200)
            },
            {
                "camera_id": "cam2",
                "local_track_id": 2,
                "timestamp": time.time(),
                "feature": np.random.random(256).astype(np.float32),
                "world_position": (15.0, 25.0),
                "confidence": 0.7,
                "bbox": (150, 150, 250, 250)
            }
        ]
        
        # 处理观测
        global_tracks = fusion.process_observations(observations)
        
        if len(global_tracks) > 0:
            logger.info(f"✅ 融合处理成功: {len(global_tracks)} 个全局轨迹")
            for track in global_tracks:
                logger.info(f"   全局ID: {track['global_id']}, 位置: {track['world_position']}")
            return True
        else:
            logger.error("❌ 融合处理失败: 没有生成全局轨迹")
            return False
            
    except Exception as e:
        logger.error(f"❌ 简化融合器测试失败: {e}")
        traceback.print_exc()
        return False


async def test_queue_operations():
    """测试异步队列操作"""
    logger = get_logger("test_queues")
    
    try:
        # 创建测试队列
        test_queue = asyncio.Queue(maxsize=5)
        
        # 测试放入和取出
        await test_queue.put("test_data")
        data = await asyncio.wait_for(test_queue.get(), timeout=1.0)
        
        if data == "test_data":
            logger.info("✅ 队列操作成功")
            return True
        else:
            logger.error(f"❌ 队列操作失败: 期望'test_data'，得到'{data}'")
            return False
            
    except Exception as e:
        logger.error(f"❌ 队列操作测试失败: {e}")
        traceback.print_exc()
        return False


async def test_mock_pipeline():
    """测试模拟流水线"""
    logger = get_logger("test_pipeline")
    
    try:
        from run_pipeline import FramePacket, DetectionPacket, GlobalTrackUpdate
        import numpy as np
        
        # 创建测试数据包
        frame_packet = FramePacket(
            camera_id="test_cam",
            timestamp=time.time(),
            frame_number=1,
            frame=np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
            width=640,
            height=480,
            fps=10.0
        )
        
        detection_packet = DetectionPacket(
            camera_id="test_cam",
            timestamp=time.time(),
            frame_number=1,
            frame=frame_packet.frame,
            detections=[{"local_track_id": 1, "bbox": (100, 100, 200, 200), "confidence": 0.8}],
            width=640,
            height=480
        )
        
        global_update = GlobalTrackUpdate(
            timestamp=time.time(),
            global_tracks=[{"global_id": 1, "world_position": {"x": 10, "y": 20}}],
            removed_tracks=[],
            fusion_info={"test": True}
        )
        
        logger.info("✅ 数据包创建成功")
        logger.info(f"   帧数据包: {frame_packet.camera_id}, {frame_packet.width}x{frame_packet.height}")
        logger.info(f"   检测数据包: {len(detection_packet.detections)} 个检测")
        logger.info(f"   全局更新: {len(global_update.global_tracks)} 个轨迹")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ 模拟流水线测试失败: {e}")
        traceback.print_exc()
        return False


async def main():
    """主测试函数"""
    # 设置日志
    setup_logging("INFO")
    logger = get_logger("test_main")
    
    logger.info("🧪 开始异步流水线基础测试")
    logger.info("=" * 50)
    
    tests = [
        ("基本导入", test_basic_imports),
        ("特征提取器", test_feature_extractor),
        ("坐标投影器", test_coordinate_projector),
        ("简化融合器", test_simple_fusion),
        ("队列操作", test_queue_operations),
        ("模拟流水线", test_mock_pipeline),
    ]
    
    passed = 0
    failed = 0
    
    for test_name, test_func in tests:
        logger.info(f"\n🔍 测试: {test_name}")
        try:
            result = await test_func()
            if result:
                passed += 1
                logger.info(f"✅ {test_name} - 通过")
            else:
                failed += 1
                logger.error(f"❌ {test_name} - 失败")
        except Exception as e:
            failed += 1
            logger.error(f"💥 {test_name} - 异常: {e}")
    
    logger.info("\n" + "=" * 50)
    logger.info(f"🏁 测试完成: {passed} 通过, {failed} 失败")
    
    if failed == 0:
        logger.info("🎉 所有测试通过！异步流水线基础功能正常")
        return True
    else:
        logger.error("⚠️  有测试失败，需要修复")
        return False


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)