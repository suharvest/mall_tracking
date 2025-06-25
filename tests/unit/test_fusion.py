#!/usr/bin/env python3
"""融合模块测试脚本"""

import os
import sys
import asyncio
import time
import numpy as np

# 动态获取项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from mall_flow.fusion.core import MultiCameraFusion
from mall_flow.fusion.types import CameraObservation


def create_test_observations():
    """创建测试观测数据"""
    observations = []
    
    # 模拟HallWide摄像头观测
    obs1 = CameraObservation(
        camera_id="HallWide",
        local_track_id=5,
        bbox=(100, 200, 150, 300),
        image_point=(125, 300),
        world_position=np.array([25.5, 10.2]),
        confidence=0.92,
        timestamp=time.time(),
        reid_feature=None,
        crop=None,
        velocity=np.array([0.5, -0.2]),
        occlusion_ratio=0.0,
        zone="hall_main"
    )
    
    # 模拟HallSeg摄像头观测 (同一人)
    obs2 = CameraObservation(
        camera_id="HallSeg", 
        local_track_id=8,
        bbox=(200, 300, 250, 400),
        image_point=(225, 400),
        world_position=np.array([25.3, 10.0]),  # 略有差异的位置
        confidence=0.88,
        timestamp=time.time(),
        reid_feature=None,
        crop=None,
        velocity=np.array([0.4, -0.1]),
        occlusion_ratio=0.1,
        zone="hall_main"
    )
    
    # 模拟PC摄像头观测 (不同人)
    obs3 = CameraObservation(
        camera_id="PC",
        local_track_id=12,
        bbox=(300, 400, 350, 500),
        image_point=(325, 500),
        world_position=np.array([15.0, 6.5]),
        confidence=0.85,
        timestamp=time.time(),
        reid_feature=None,
        crop=None,
        velocity=np.array([0.0, 0.8]),
        occlusion_ratio=0.0,
        zone="PC_corridor"
    )
    
    observations.extend([obs1, obs2, obs3])
    return observations


async def test_fusion_basic():
    """测试基础融合功能"""
    print("🧪 测试基础融合功能...")
    
    # 创建融合核心
    fusion = MultiCameraFusion()
    
    # 创建测试观测
    observations = create_test_observations()
    print(f"   创建了 {len(observations)} 个测试观测")
    
    # 执行融合
    start_time = time.time()
    fused_tracks = await fusion.process_observations(observations)
    fusion_time = time.time() - start_time
    
    print(f"   融合耗时: {fusion_time*1000:.1f}ms")
    print(f"   输出轨迹数: {len(fused_tracks)}")
    
    # 检查融合结果
    for track in fused_tracks:
        print(f"   轨迹 {track.global_id}:")
        print(f"     位置: {track.state['position']}")
        print(f"     置信度: {track.state['confidence']:.3f}")
        print(f"     观测数: {track.fusion_info['observation_count']}")
        print(f"     来源摄像头: {list(track.observations.keys())}")
    
    return len(fused_tracks) > 0


async def test_fusion_performance():
    """测试融合性能"""
    print("⚡ 测试融合性能...")
    
    fusion = MultiCameraFusion()
    
    # 创建大批量观测
    all_observations = []
    for i in range(10):  # 10批次
        batch_obs = create_test_observations()
        # 稍微变化位置模拟运动
        for obs in batch_obs:
            obs.world_position += np.random.normal(0, 0.1, 2)
            obs.timestamp += i * 0.1
        all_observations.extend(batch_obs)
    
    print(f"   总观测数: {len(all_observations)}")
    
    # 性能测试
    start_time = time.time()
    fused_tracks = await fusion.process_observations(all_observations)
    total_time = time.time() - start_time
    
    print(f"   总处理时间: {total_time*1000:.1f}ms")
    print(f"   平均每观测: {total_time*1000/len(all_observations):.2f}ms")
    print(f"   输出轨迹数: {len(fused_tracks)}")
    
    # 获取统计信息
    stats = fusion.get_fusion_stats()
    print(f"   融合统计: {stats}")
    
    return total_time < 1.0  # 1秒内完成


async def test_spatial_association():
    """测试空间关联"""
    print("🗺️  测试空间关联...")
    
    fusion = MultiCameraFusion()
    
    # 创建重叠区域内的观测
    obs1 = CameraObservation(
        camera_id="HallWide",
        local_track_id=1,
        bbox=(100, 200, 150, 300),
        image_point=(125, 300),
        world_position=np.array([25.0, 6.0]),  # 重叠区域内
        confidence=0.9,
        timestamp=time.time()
    )
    
    obs2 = CameraObservation(
        camera_id="HallSeg", 
        local_track_id=2,
        bbox=(200, 300, 250, 400),
        image_point=(225, 400),
        world_position=np.array([25.1, 6.1]),  # 很接近的位置
        confidence=0.85,
        timestamp=time.time()
    )
    
    observations = [obs1, obs2]
    
    # 执行融合
    fused_tracks = await fusion.process_observations(observations)
    
    print(f"   输入观测: {len(observations)} (应该关联为1个轨迹)")
    print(f"   输出轨迹: {len(fused_tracks)}")
    
    if fused_tracks:
        track = fused_tracks[0]
        print(f"   融合位置: {track.state['position']}")
        print(f"   空间一致性: {track.fusion_info['spatial_consistency']:.3f}")
        
    return len(fused_tracks) == 1  # 应该合并为一个轨迹


async def test_track_management():
    """测试轨迹管理"""
    print("📊 测试轨迹管理...")
    
    fusion = MultiCameraFusion()
    track_manager = fusion.track_manager
    
    # 创建几个轨迹
    track1 = track_manager.create_new_track()
    track2 = track_manager.create_new_track()
    track3 = track_manager.create_new_track()
    
    print(f"   创建轨迹: {track1.global_id}, {track2.global_id}, {track3.global_id}")
    
    # 检查活跃轨迹
    active_ids = track_manager.get_active_track_ids()
    print(f"   活跃轨迹ID: {active_ids}")
    
    # 清理过期轨迹
    track_manager.cleanup_expired_tracks()
    
    # 获取统计
    stats = track_manager.get_stats()
    print(f"   轨迹统计: {stats}")
    
    return len(active_ids) == 3


async def main():
    """主测试函数"""
    print("🚀 开始融合模块测试\n")
    
    tests = [
        ("基础融合功能", test_fusion_basic),
        ("空间关联", test_spatial_association),
        ("轨迹管理", test_track_management),
        ("融合性能", test_fusion_performance),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = await test_func()
            status = "✅ 通过" if result else "❌ 失败"
            print(f"{status}\n")
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ 错误: {e}\n")
            results.append((test_name, False))
    
    # 汇总结果
    print("📋 测试结果汇总:")
    passed = 0
    for test_name, result in results:
        status = "✅" if result else "❌"
        print(f"   {status} {test_name}")
        if result:
            passed += 1
    
    print(f"\n🎯 总体结果: {passed}/{len(results)} 测试通过")
    
    if passed == len(results):
        print("🎉 所有测试通过！融合模块工作正常。")
    else:
        print("⚠️  部分测试失败，请检查配置和依赖。")


if __name__ == "__main__":
    asyncio.run(main())