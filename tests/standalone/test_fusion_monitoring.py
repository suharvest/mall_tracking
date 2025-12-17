#!/usr/bin/env python3
"""监控跨摄像头融合行为的测试脚本"""

import asyncio
import aiohttp
import numpy as np
import time
from collections import defaultdict
from datetime import datetime
import json
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from mall_flow.utils import get_logger, setup_logging


class FusionMonitor:
    """融合行为监控器"""
    
    def __init__(self, api_base_url="http://127.0.0.1:8000"):
        self.api_base_url = api_base_url
        self.logger = get_logger("fusion_monitor")
        
        # 监控数据存储
        self.track_history = defaultdict(list)  # global_id -> [position_records]
        self.potential_duplicates = []  # 潜在的重复轨迹
        self.fusion_attempts = []  # 融合尝试记录
        self.camera_observations = defaultdict(list)  # camera_id -> [observations]
        
        # 阈值参数（与融合核心一致）
        self.distance_threshold = 2.0  # 米
        self.feature_threshold = 0.75
        
        # 监控参数
        self.monitor_interval = 0.1  # 100ms
        self.history_window = 50  # 保留最近50个时间点
        
    async def fetch_global_tracks(self, session):
        """获取全局轨迹数据"""
        try:
            async with session.get(f"{self.api_base_url}/api/stats") as response:
                if response.status == 200:
                    data = await response.json()
                    return data.get("global_tracks", [])
        except Exception as e:
            self.logger.error(f"获取全局轨迹失败: {e}")
        return []
    
    async def fetch_camera_detections(self, session, camera_id):
        """获取单个摄像头的检测数据（包含ID映射）"""
        try:
            async with session.get(f"{self.api_base_url}/api/cameras/{camera_id}/detections") as response:
                if response.status == 200:
                    return await response.json()
        except Exception as e:
            self.logger.error(f"获取摄像头 {camera_id} 检测数据失败: {e}")
        return None
    
    def calculate_distance(self, pos1, pos2):
        """计算两个位置之间的欧氏距离"""
        if isinstance(pos1, dict):
            p1 = np.array([pos1["x"], pos1["y"]])
        else:
            p1 = np.array(pos1)
            
        if isinstance(pos2, dict):
            p2 = np.array([pos2["x"], pos2["y"]])
        else:
            p2 = np.array(pos2)
            
        return np.linalg.norm(p1 - p2)
    
    def find_close_tracks(self, tracks):
        """查找空间上接近但具有不同global_id的轨迹"""
        close_pairs = []
        
        for i, track1 in enumerate(tracks):
            for j, track2 in enumerate(tracks[i+1:], i+1):
                if track1["global_id"] != track2["global_id"]:
                    distance = self.calculate_distance(
                        track1["world_position"], 
                        track2["world_position"]
                    )
                    
                    if distance < self.distance_threshold:
                        close_pairs.append({
                            "track1": track1,
                            "track2": track2,
                            "distance": distance,
                            "timestamp": time.time()
                        })
        
        return close_pairs
    
    def analyze_camera_overlap(self, tracks):
        """分析摄像头重叠区域的轨迹"""
        # 按摄像头分组轨迹
        camera_tracks = defaultdict(list)
        for track in tracks:
            for camera in track.get("cameras", []):
                camera_tracks[camera].append(track)
        
        # 查找在多个摄像头中出现的位置
        overlap_analysis = []
        for camera1, tracks1 in camera_tracks.items():
            for camera2, tracks2 in camera_tracks.items():
                if camera1 < camera2:  # 避免重复比较
                    for t1 in tracks1:
                        for t2 in tracks2:
                            if t1["global_id"] != t2["global_id"]:
                                distance = self.calculate_distance(
                                    t1["world_position"], 
                                    t2["world_position"]
                                )
                                if distance < 1.0:  # 1米内
                                    overlap_analysis.append({
                                        "camera1": camera1,
                                        "camera2": camera2,
                                        "track1_id": t1["global_id"],
                                        "track2_id": t2["global_id"],
                                        "distance": distance,
                                        "pos1": t1["world_position"],
                                        "pos2": t2["world_position"]
                                    })
        
        return overlap_analysis
    
    async def monitor_fusion_behavior(self):
        """主监控循环"""
        async with aiohttp.ClientSession() as session:
            self.logger.info("🔍 开始监控融合行为...")
            
            # 获取摄像头列表
            cameras = []
            try:
                async with session.get(f"{self.api_base_url}/api/cameras") as response:
                    if response.status == 200:
                        cameras = list((await response.json()).keys())
                        self.logger.info(f"监控摄像头: {cameras}")
            except Exception as e:
                self.logger.error(f"获取摄像头列表失败: {e}")
                return
            
            iteration = 0
            while True:
                iteration += 1
                
                try:
                    # 1. 获取全局轨迹
                    global_tracks = await self.fetch_global_tracks(session)
                    
                    if global_tracks:
                        # 2. 查找空间接近的轨迹
                        close_tracks = self.find_close_tracks(global_tracks)
                        
                        if close_tracks:
                            self.logger.warning(f"\n⚠️  发现 {len(close_tracks)} 对空间接近但ID不同的轨迹:")
                            for pair in close_tracks:
                                t1 = pair["track1"]
                                t2 = pair["track2"]
                                self.logger.warning(
                                    f"  - ID {t1['global_id']} (摄像头: {t1['cameras']}) "
                                    f"与 ID {t2['global_id']} (摄像头: {t2['cameras']}) "
                                    f"距离: {pair['distance']:.2f}m"
                                )
                                self.logger.warning(
                                    f"    位置1: ({t1['world_position']['x']:.2f}, {t1['world_position']['y']:.2f})"
                                )
                                self.logger.warning(
                                    f"    位置2: ({t2['world_position']['x']:.2f}, {t2['world_position']['y']:.2f})"
                                )
                        
                        # 3. 分析摄像头重叠区域
                        overlap_issues = self.analyze_camera_overlap(global_tracks)
                        if overlap_issues:
                            self.logger.warning(f"\n📹 摄像头重叠区域分析:")
                            for issue in overlap_issues:
                                self.logger.warning(
                                    f"  - {issue['camera1']} 和 {issue['camera2']} 中: "
                                    f"ID {issue['track1_id']} 与 ID {issue['track2_id']} "
                                    f"距离仅 {issue['distance']:.2f}m"
                                )
                    
                    # 4. 获取每个摄像头的检测数据并分析ID映射
                    id_mapping_analysis = defaultdict(list)
                    for camera_id in cameras:
                        detections = await self.fetch_camera_detections(session, camera_id)
                        if detections and "global_tracks" in detections:
                            for track in detections["global_tracks"]:
                                local_id = track.get("local_track_id")
                                global_id = track.get("global_id")
                                if local_id is not None and global_id is not None:
                                    id_mapping_analysis[camera_id].append({
                                        "local_id": local_id,
                                        "global_id": global_id,
                                        "world_position": track.get("world_position")
                                    })
                    
                    # 5. 每10次迭代输出统计信息
                    if iteration % 10 == 0:
                        self.logger.info("\n📊 融合统计信息:")
                        self.logger.info(f"  - 活跃全局轨迹数: {len(global_tracks)}")
                        self.logger.info(f"  - 发现的接近轨迹对: {len(close_tracks)}")
                        
                        # 输出每个摄像头的ID映射情况
                        self.logger.info("\n🔗 ID映射情况:")
                        for camera_id, mappings in id_mapping_analysis.items():
                            if mappings:
                                unique_globals = set(m["global_id"] for m in mappings)
                                self.logger.info(
                                    f"  - {camera_id}: {len(mappings)} 个本地ID "
                                    f"映射到 {len(unique_globals)} 个全局ID"
                                )
                    
                    # 6. 检测潜在的融合失败案例
                    if len(close_tracks) > 0:
                        self.logger.info("\n🔍 潜在融合失败分析:")
                        for pair in close_tracks[:3]:  # 只分析前3对
                            t1 = pair["track1"]
                            t2 = pair["track2"]
                            
                            # 检查是否来自不同摄像头
                            cameras1 = set(t1.get("cameras", []))
                            cameras2 = set(t2.get("cameras", []))
                            
                            if not cameras1.intersection(cameras2):
                                self.logger.info(
                                    f"\n  ❌ 不同摄像头的轨迹未融合:"
                                    f"\n     - ID {t1['global_id']} 来自 {cameras1}"
                                    f"\n     - ID {t2['global_id']} 来自 {cameras2}"
                                    f"\n     - 距离: {pair['distance']:.2f}m"
                                    f"\n     - 可能原因: 特征相似度不够 或 时间差异"
                                )
                            else:
                                shared_cameras = cameras1.intersection(cameras2)
                                self.logger.info(
                                    f"\n  ⚠️  相同摄像头 {shared_cameras} 中存在多个ID:"
                                    f"\n     - ID {t1['global_id']} 和 ID {t2['global_id']}"
                                    f"\n     - 距离: {pair['distance']:.2f}m"
                                    f"\n     - 可能原因: ByteTrack ID切换 或 遮挡后重新检测"
                                )
                
                except Exception as e:
                    self.logger.error(f"监控循环异常: {e}", exc_info=True)
                
                # 等待下一次监控
                await asyncio.sleep(self.monitor_interval)
    
    async def run_diagnostics(self):
        """运行诊断测试"""
        self.logger.info("\n🔧 运行融合诊断测试...")
        
        async with aiohttp.ClientSession() as session:
            # 1. 检查系统健康状态
            try:
                async with session.get(f"{self.api_base_url}/healthz") as response:
                    if response.status == 200:
                        health = await response.json()
                        self.logger.info(f"✅ 系统健康状态: {health['status']}")
                        
                        # 检查融合服务状态
                        components = health.get("components", {})
                        fusion_status = components.get("fusion", {})
                        if fusion_status:
                            self.logger.info(f"   融合服务: {fusion_status}")
            except Exception as e:
                self.logger.error(f"❌ 健康检查失败: {e}")
            
            # 2. 获取融合配置
            self.logger.info("\n📋 融合配置参数:")
            self.logger.info(f"  - 最大距离阈值: {self.distance_threshold}m")
            self.logger.info(f"  - 特征相似度阈值: {self.feature_threshold}")
            
            # 3. 测试特定场景
            await self.test_specific_scenarios(session)
    
    async def test_specific_scenarios(self, session):
        """测试特定的融合场景"""
        self.logger.info("\n🧪 测试特定融合场景...")
        
        # 场景1: 监控走廊区域（通常有多摄像头重叠）
        self.logger.info("\n场景1: 走廊区域多摄像头融合")
        # 这里可以添加具体的测试逻辑
        
        # 场景2: 监控大厅入口（高流量区域）
        self.logger.info("\n场景2: 大厅入口融合行为")
        # 这里可以添加具体的测试逻辑


async def main():
    """主函数"""
    setup_logging("INFO")
    logger = get_logger("main")
    
    logger.info("🚀 启动融合监控工具")
    logger.info("请确保系统已通过 'uv run python run_pipeline.py' 启动")
    
    monitor = FusionMonitor()
    
    try:
        # 先运行诊断
        await monitor.run_diagnostics()
        
        # 等待用户确认
        input("\n按 Enter 开始实时监控...")
        
        # 开始监控
        await monitor.monitor_fusion_behavior()
        
    except KeyboardInterrupt:
        logger.info("\n🛑 监控已停止")
    except Exception as e:
        logger.error(f"监控异常: {e}", exc_info=True)


if __name__ == "__main__":
    asyncio.run(main())