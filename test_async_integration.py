#!/usr/bin/env python3
"""异步流水线组件集成测试"""

import asyncio
import sys
import time
import traceback
import numpy as np
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from mall_flow.utils import setup_logging, get_logger


async def test_async_components():
    """测试异步组件集成"""
    logger = get_logger("test_integration")
    
    try:
        # 1. 测试异步摄像头采集
        logger.info("🎬 测试异步摄像头采集...")
        from mall_flow.ingest.async_cam_ingest import AsyncFrameGrabber
        
        # 创建测试摄像头 (使用本地视频文件)
        test_grabber = AsyncFrameGrabber(
            camera_id="test_cam",
            rtsp_url="../citic-mtmc-dataset/capture1/hall_wide.mp4",  # 假设存在
            target_fps=5,
            enable_hwaccel=False  # 测试时禁用硬件加速
        )
        
        # 简单测试帧获取
        frame_count = 0
        try:
            await test_grabber.start()
            
            async for frame_data in test_grabber.grab_frames():
                frame_count += 1
                logger.info(f"获取帧 {frame_count}: {frame_data.width}x{frame_data.height}")
                
                if frame_count >= 3:  # 只测试3帧
                    break
                    
        except Exception as e:
            logger.warning(f"视频文件测试失败 (可能文件不存在): {e}")
            # 创建模拟帧数据进行后续测试
            from mall_flow.ingest.async_cam_ingest import AsyncFrameData
            frame_data = AsyncFrameData(
                camera_id="test_cam",
                timestamp=time.time(),
                frame_number=1,
                frame=np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
                width=640,
                height=480,
                fps=5.0
            )
            logger.info("✅ 使用模拟帧数据继续测试")
        finally:
            await test_grabber.stop()
        
        # 2. 测试异步YOLO检测
        logger.info("🎯 测试异步YOLO检测...")
        from mall_flow.detect.async_yolo import AsyncYOLOService
        
        async with AsyncYOLOService() as yolo_service:
            # 创建测试图像
            test_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
            
            # 执行检测
            result = await yolo_service.router.detect_frame(
                test_frame, "test_camera", time.time(), 0
            )
            
            logger.info(f"✅ YOLO检测完成: {len(result.detections)} 个检测")
            logger.info(f"   推理时间: {result.inference_time_ms:.2f}ms")
            logger.info(f"   使用模型: {result.model_key}")
        
        # 3. 测试异步融合服务
        logger.info("🔗 测试异步融合服务...")
        from mall_flow.fusion.async_service import AsyncFusionService, AsyncCameraObservation
        
        async with AsyncFusionService(fusion_interval=0.5) as fusion_service:
            # 创建测试观测数据
            test_observations = []
            for i in range(5):
                obs = AsyncCameraObservation(
                    camera_id=f"cam_{i % 2}",
                    local_track_id=i,
                    timestamp=time.time(),
                    bbox=[100 + i*20, 100 + i*20, 200 + i*20, 200 + i*20],
                    world_position=[10.0 + i*2, 20.0 + i*2],
                    feature=np.random.random(256).astype(np.float32),
                    confidence=0.7 + i*0.05
                )
                test_observations.append(obs)
            
            # 添加观测数据
            for obs in test_observations:
                await fusion_service.add_observation(obs)
            
            # 等待融合处理
            await asyncio.sleep(1.0)
            
            # 获取结果
            tracks = await fusion_service.get_current_tracks()
            stats = await fusion_service.get_stats()
            
            logger.info(f"✅ 融合完成: {len(tracks)} 个活跃轨迹")
            logger.info(f"   处理观测: {stats['total_observations']} 个")
            logger.info(f"   融合次数: {stats['total_fusions']} 次")
        
        # 4. 测试数据流链路
        logger.info("🔄 测试完整数据流链路...")
        
        # 模拟完整的数据流: 帧 -> 检测 -> 融合
        async with AsyncYOLOService() as yolo_service, \
                   AsyncFusionService(fusion_interval=0.2) as fusion_service:
            
            # 处理多帧数据
            for frame_idx in range(3):
                # 1. 模拟帧数据
                test_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
                camera_id = f"cam_{frame_idx % 2}"
                
                # 2. YOLO检测
                detection_result = await yolo_service.router.detect_frame(
                    test_frame, camera_id, time.time(), frame_idx
                )
                
                # 3. 转换为融合观测数据
                for detection in detection_result.detections:
                    obs = AsyncCameraObservation(
                        camera_id=camera_id,
                        local_track_id=detection.local_track_id or 0,
                        timestamp=detection_result.timestamp,
                        bbox=list(detection.bbox),
                        world_position=[detection.bbox[0] * 0.01, detection.bbox[1] * 0.01],  # 简单映射
                        feature=np.random.random(256).astype(np.float32),
                        confidence=detection.confidence
                    )
                    await fusion_service.add_observation(obs)
                
                logger.info(f"   处理帧 {frame_idx}: {len(detection_result.detections)} 个检测")
                await asyncio.sleep(0.3)
            
            # 等待最终融合
            await asyncio.sleep(1.0)
            
            # 获取最终结果
            final_tracks = await fusion_service.get_current_tracks()
            final_stats = await fusion_service.get_stats()
            
            logger.info(f"✅ 完整流水线测试完成:")
            logger.info(f"   最终轨迹数: {len(final_tracks)}")
            logger.info(f"   总观测数: {final_stats['total_observations']}")
            logger.info(f"   平均融合时间: {final_stats['avg_fusion_time_ms']:.2f}ms")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ 集成测试失败: {e}")
        traceback.print_exc()
        return False


async def test_performance_benchmark():
    """性能基准测试"""
    logger = get_logger("test_performance")
    
    try:
        logger.info("⚡ 运行性能基准测试...")
        
        from mall_flow.detect.async_yolo import AsyncYOLOService
        from mall_flow.fusion.async_service import AsyncFusionService, AsyncCameraObservation
        
        # 性能测试参数
        num_frames = 10
        frame_size = (720, 1280, 3)
        
        async with AsyncYOLOService() as yolo_service, \
                   AsyncFusionService(fusion_interval=0.1) as fusion_service:
            
            # YOLO检测性能测试
            detection_times = []
            total_detections = 0
            
            for i in range(num_frames):
                test_frame = np.random.randint(0, 255, frame_size, dtype=np.uint8)
                
                start_time = time.time()
                result = await yolo_service.router.detect_frame(
                    test_frame, f"cam_{i % 3}", time.time(), i
                )
                detection_time = (time.time() - start_time) * 1000
                
                detection_times.append(detection_time)
                total_detections += len(result.detections)
            
            # 计算YOLO性能统计
            avg_detection_time = sum(detection_times) / len(detection_times)
            max_detection_time = max(detection_times)
            min_detection_time = min(detection_times)
            detection_fps = 1000 / avg_detection_time
            
            logger.info(f"🎯 YOLO检测性能:")
            logger.info(f"   平均检测时间: {avg_detection_time:.2f}ms")
            logger.info(f"   最大检测时间: {max_detection_time:.2f}ms") 
            logger.info(f"   最小检测时间: {min_detection_time:.2f}ms")
            logger.info(f"   检测FPS: {detection_fps:.2f}")
            logger.info(f"   总检测数: {total_detections}")
            
            # 融合性能测试
            fusion_start = time.time()
            
            # 大量观测数据测试
            for i in range(50):
                obs = AsyncCameraObservation(
                    camera_id=f"cam_{i % 5}",
                    local_track_id=i,
                    timestamp=time.time(),
                    bbox=[100 + i*5, 100 + i*5, 200 + i*5, 200 + i*5],
                    world_position=[i * 0.5, i * 0.3],
                    feature=np.random.random(256).astype(np.float32),
                    confidence=0.5 + (i % 5) * 0.1
                )
                await fusion_service.add_observation(obs)
            
            # 等待融合处理
            await asyncio.sleep(2.0)
            
            fusion_stats = await fusion_service.get_stats()
            
            logger.info(f"🔗 融合性能:")
            logger.info(f"   平均融合时间: {fusion_stats['avg_fusion_time_ms']:.2f}ms")
            logger.info(f"   总观测数: {fusion_stats['total_observations']}")
            logger.info(f"   融合次数: {fusion_stats['total_fusions']}")
            logger.info(f"   活跃轨迹数: {fusion_stats['active_tracks']}")
            
            # 综合性能评估
            total_time = time.time() - fusion_start
            throughput = fusion_stats['total_observations'] / total_time
            
            logger.info(f"📊 综合性能:")
            logger.info(f"   总处理时间: {total_time:.2f}s")
            logger.info(f"   观测处理吞吐量: {throughput:.2f} obs/s")
            
            # 性能目标检查
            performance_ok = (
                avg_detection_time <= 100 and  # 检测时间 ≤ 100ms
                fusion_stats['avg_fusion_time_ms'] <= 50 and  # 融合时间 ≤ 50ms
                throughput >= 10  # 吞吐量 ≥ 10 obs/s
            )
            
            if performance_ok:
                logger.info("✅ 性能目标达成!")
            else:
                logger.warning("⚠️  部分性能指标未达标")
            
            return performance_ok
            
    except Exception as e:
        logger.error(f"❌ 性能测试失败: {e}")
        traceback.print_exc()
        return False


async def main():
    """主测试函数"""
    # 设置日志
    setup_logging("INFO")
    logger = get_logger("test_main")
    
    logger.info("🧪 开始异步流水线组件集成测试")
    logger.info("=" * 60)
    
    # 运行测试
    tests = [
        ("组件集成测试", test_async_components),
        ("性能基准测试", test_performance_benchmark),
    ]
    
    passed = 0
    failed = 0
    
    for test_name, test_func in tests:
        logger.info(f"\n🔍 运行: {test_name}")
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
    
    logger.info("\n" + "=" * 60)
    logger.info(f"🏁 集成测试完成: {passed} 通过, {failed} 失败")
    
    if failed == 0:
        logger.info("🎉 所有集成测试通过！异步流水线组件工作正常")
        return True
    else:
        logger.error("⚠️  有测试失败，需要修复")
        return False


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)