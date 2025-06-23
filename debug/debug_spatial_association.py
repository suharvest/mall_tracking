#!/usr/bin/env python3
"""调试空间关联问题"""

import asyncio
import time
import numpy as np
from mall_flow.fusion.core import MultiCameraFusion
from mall_flow.fusion.types import CameraObservation


async def debug_spatial_association():
    """调试空间关联问题"""
    print("🔍 调试空间关联...")
    
    # 创建融合核心
    fusion = MultiCameraFusion()
    
    # 检查重叠区域配置
    print("\n📍 重叠区域配置:")
    overlap_regions = fusion.floor_config.get('overlap_regions', {})
    for name, config in overlap_regions.items():
        print(f"   {name}: 摄像头 {config['cameras']}, 区域 {config['area']}")
    
    # 创建在重叠区域内的测试观测
    obs1 = CameraObservation(
        camera_id="HallWide",
        local_track_id=1,
        bbox=(100, 200, 150, 300),
        image_point=(125, 300),
        world_position=np.array([25.0, 6.0]),  # 在hall_overlap区域内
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
    
    print(f"\n📊 测试观测:")
    print(f"   观测1: {obs1.camera_id} 位置 {obs1.world_position}")
    print(f"   观测2: {obs2.camera_id} 位置 {obs2.world_position}")
    print(f"   距离: {np.linalg.norm(obs1.world_position - obs2.world_position):.3f}m")
    
    # 检查是否在重叠区域内
    for name, config in overlap_regions.items():
        area = config['area']
        cameras = config['cameras']
        
        if obs1.camera_id in cameras and obs2.camera_id in cameras:
            x1, y1 = area[0]
            x2, y2 = area[1]
            
            obs1_in = (x1 <= obs1.world_position[0] <= x2 and 
                      y1 <= obs1.world_position[1] <= y2)
            obs2_in = (x1 <= obs2.world_position[0] <= x2 and 
                      y1 <= obs2.world_position[1] <= y2)
            
            print(f"\n📍 重叠区域 {name} ({cameras}):")
            print(f"   区域范围: [{x1}, {y1}] 到 [{x2}, {y2}]")
            print(f"   观测1在区域内: {obs1_in}")
            print(f"   观测2在区域内: {obs2_in}")
    
    # 测试空间关联器
    spatial_associator = fusion.spatial_associator
    observations_dict = {
        "HallWide": [obs1],
        "HallSeg": [obs2]
    }
    
    print(f"\n🔗 空间关联测试:")
    associations = spatial_associator.associate(observations_dict)
    print(f"   关联结果数: {len(associations)}")
    
    for i, assoc in enumerate(associations):
        print(f"   关联 {i+1}:")
        print(f"     观测数: {len(assoc.observations)}")
        print(f"     摄像头: {[obs.camera_id for obs in assoc.observations]}")
        print(f"     置信度: {assoc.confidence:.3f}")
        print(f"     区域: {assoc.region}")
    
    # 执行完整融合
    observations = [obs1, obs2]
    fused_tracks = await fusion.process_observations(observations)
    
    print(f"\n🎯 融合结果:")
    print(f"   输入观测: {len(observations)}")
    print(f"   输出轨迹: {len(fused_tracks)}")
    
    for track in fused_tracks:
        print(f"   轨迹 {track.global_id}:")
        print(f"     位置: {track.state['position']}")
        print(f"     观测摄像头: {list(track.observations.keys())}")
        print(f"     融合信息: {track.fusion_info}")


if __name__ == "__main__":
    asyncio.run(debug_spatial_association())