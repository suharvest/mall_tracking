#!/usr/bin/env python3
"""跨摄像头融合功能测试脚本"""

import sys
import time
import requests
import json
from pathlib import Path
from collections import defaultdict, deque
from typing import Dict, List, Set, Tuple

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from mall_flow.utils import get_logger, setup_logging


class CrossCameraFusionTester:
    """跨摄像头融合测试器"""
    
    def __init__(self, api_url: str = "http://127.0.0.1:8000"):
        self.api_url = api_url
        self.logger = get_logger("cross_camera_fusion")
        
        # 重叠区域定义（从配置文件）
        self.overlap_regions = {
            "hall_overlap": {
                "cameras": ["HallWide", "HallSeg"],
                "area": [[24.0, 5.4], [27.3, 7.2]]
            },
            "corridor_overlap": {
                "cameras": ["PC", "HallSeg"], 
                "area": [[20.0, 5.4], [21.0, 7.2]]
            },
            "showroom_entrance": {
                "cameras": ["Showroom", "PC"],
                "area": [[10.0, 7.0], [11.0, 8.0]]
            }
        }
        
        # 跟踪数据
        self.track_transitions: List[Dict] = []
        self.multi_camera_tracks: Dict[int, Set[str]] = defaultdict(set)
        self.track_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=20))
        
        # 统计
        self.stats = {
            'total_transitions': 0,
            'successful_fusions': 0,
            'failed_associations': 0,
            'multi_camera_tracks_count': 0
        }
    
    def is_in_overlap_region(self, position: Dict[str, float], region_name: str) -> bool:
        """检查位置是否在重叠区域内"""
        if region_name not in self.overlap_regions:
            return False
        
        area = self.overlap_regions[region_name]["area"]
        x_min, y_min = area[0]
        x_max, y_max = area[1]
        
        x, y = position['x'], position['y']
        return x_min <= x <= x_max and y_min <= y <= y_max
    
    def find_potential_overlap_region(self, position: Dict[str, float], cameras: List[str]) -> str:
        """根据位置和摄像头找到可能的重叠区域"""
        for region_name, region_info in self.overlap_regions.items():
            if (self.is_in_overlap_region(position, region_name) and 
                any(cam in region_info["cameras"] for cam in cameras)):
                return region_name
        return None
    
    def analyze_track_fusion(self, global_tracks: List[Dict]) -> Dict:
        """分析轨迹融合情况"""
        current_time = time.time()
        analysis = {
            'cross_camera_tracks': [],
            'new_transitions': [],
            'fusion_quality': {},
            'region_activity': defaultdict(int)
        }
        
        for track in global_tracks:
            global_id = track['global_id']
            cameras = track['cameras']
            position = track['world_position']
            
            # 记录轨迹历史
            self.track_history[global_id].append({
                'timestamp': current_time,
                'position': position,
                'cameras': cameras.copy()
            })
            
            # 更新多摄像头轨迹记录
            for cam in cameras:
                self.multi_camera_tracks[global_id].add(cam)
            
            # 检查是否是跨摄像头轨迹
            if len(cameras) > 1:
                analysis['cross_camera_tracks'].append({
                    'global_id': global_id,
                    'cameras': cameras,
                    'position': position,
                    'total_cameras_seen': len(self.multi_camera_tracks[global_id])
                })
                
                # 检查是否在重叠区域
                overlap_region = self.find_potential_overlap_region(position, cameras)
                if overlap_region:
                    analysis['region_activity'][overlap_region] += 1
                    
                    # 分析融合质量
                    expected_cameras = set(self.overlap_regions[overlap_region]["cameras"])
                    current_cameras = set(cameras)
                    
                    if expected_cameras.issubset(current_cameras):
                        analysis['fusion_quality'][global_id] = {
                            'status': 'optimal',
                            'region': overlap_region,
                            'expected_cameras': list(expected_cameras),
                            'actual_cameras': cameras
                        }
                    else:
                        analysis['fusion_quality'][global_id] = {
                            'status': 'partial',
                            'region': overlap_region,
                            'expected_cameras': list(expected_cameras),
                            'actual_cameras': cameras,
                            'missing_cameras': list(expected_cameras - current_cameras)
                        }
            
            # 检查摄像头转换
            if len(self.track_history[global_id]) >= 2:
                prev_record = list(self.track_history[global_id])[-2]
                curr_record = list(self.track_history[global_id])[-1]
                
                prev_cameras = set(prev_record['cameras'])
                curr_cameras = set(curr_record['cameras'])
                
                # 检测摄像头变化
                if prev_cameras != curr_cameras:
                    added_cameras = curr_cameras - prev_cameras
                    removed_cameras = prev_cameras - curr_cameras
                    
                    if added_cameras or removed_cameras:
                        transition = {
                            'global_id': global_id,
                            'timestamp': current_time,
                            'from_cameras': list(prev_cameras),
                            'to_cameras': list(curr_cameras),
                            'added_cameras': list(added_cameras),
                            'removed_cameras': list(removed_cameras),
                            'from_position': prev_record['position'],
                            'to_position': curr_record['position']
                        }
                        
                        analysis['new_transitions'].append(transition)
                        self.track_transitions.append(transition)
                        self.stats['total_transitions'] += 1
                        
                        # 判断是否成功融合
                        if added_cameras and not removed_cameras:
                            # 新增摄像头，可能是进入重叠区域
                            self.stats['successful_fusions'] += 1
                        elif removed_cameras and curr_cameras:
                            # 减少摄像头，可能是离开重叠区域
                            self.stats['successful_fusions'] += 1
        
        # 更新多摄像头轨迹统计
        self.stats['multi_camera_tracks_count'] = len([
            gid for gid, cams in self.multi_camera_tracks.items() 
            if len(cams) > 1
        ])
        
        return analysis
    
    def get_api_data(self) -> Dict:
        """获取API数据"""
        try:
            response = requests.get(f"{self.api_url}/api/global-tracks", timeout=2)
            if response.status_code == 200:
                return response.json()
            else:
                return {}
        except Exception as e:
            self.logger.debug(f"获取API数据失败: {e}")
            return {}
    
    def test_fusion_scenarios(self, duration: int = 60):
        """测试融合场景"""
        self.logger.info(f"开始跨摄像头融合测试，持续{duration}秒")
        
        start_time = time.time()
        check_interval = 1.0  # 每秒检查一次
        
        while time.time() - start_time < duration:
            try:
                api_data = self.get_api_data()
                
                if 'global_tracks' in api_data:
                    global_tracks = api_data['global_tracks']
                    
                    if global_tracks:
                        analysis = self.analyze_track_fusion(global_tracks)
                        
                        # 报告跨摄像头活动
                        if analysis['cross_camera_tracks']:
                            for track in analysis['cross_camera_tracks']:
                                self.logger.info(
                                    f"🔗 跨摄像头轨迹 ID {track['global_id']}: "
                                    f"摄像头 {track['cameras']} "
                                    f"位置 ({track['position']['x']:.1f}, {track['position']['y']:.1f}) "
                                    f"历史摄像头数: {track['total_cameras_seen']}"
                                )
                        
                        # 报告摄像头转换
                        if analysis['new_transitions']:
                            for transition in analysis['new_transitions']:
                                self.logger.info(
                                    f"📹 ID {transition['global_id']} 摄像头转换: "
                                    f"{transition['from_cameras']} → {transition['to_cameras']}"
                                )
                                
                                if transition['added_cameras']:
                                    self.logger.info(f"  ➕ 新增: {transition['added_cameras']}")
                                if transition['removed_cameras']:
                                    self.logger.info(f"  ➖ 移除: {transition['removed_cameras']}")
                        
                        # 报告融合质量
                        for global_id, quality in analysis['fusion_quality'].items():
                            if quality['status'] == 'optimal':
                                self.logger.info(
                                    f"✅ ID {global_id} 在 {quality['region']} 区域融合良好"
                                )
                            elif quality['status'] == 'partial':
                                self.logger.warning(
                                    f"⚠️  ID {global_id} 在 {quality['region']} 区域部分融合，"
                                    f"缺失摄像头: {quality['missing_cameras']}"
                                )
                
                time.sleep(check_interval)
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                self.logger.error(f"测试异常: {e}")
                time.sleep(1)
        
        # 生成测试报告
        self.generate_fusion_report()
    
    def generate_fusion_report(self):
        """生成融合测试报告"""
        self.logger.info("=" * 60)
        self.logger.info("📊 跨摄像头融合测试报告")
        self.logger.info("=" * 60)
        
        # 基本统计
        self.logger.info(f"总摄像头转换次数: {self.stats['total_transitions']}")
        self.logger.info(f"成功融合次数: {self.stats['successful_fusions']}")
        self.logger.info(f"多摄像头轨迹数: {self.stats['multi_camera_tracks_count']}")
        
        if self.stats['total_transitions'] > 0:
            success_rate = (self.stats['successful_fusions'] / self.stats['total_transitions']) * 100
            self.logger.info(f"融合成功率: {success_rate:.1f}%")
        
        # 分析转换模式
        if self.track_transitions:
            self.logger.info("\n摄像头转换分析:")
            
            # 按转换类型分类
            enter_transitions = [t for t in self.track_transitions if t['added_cameras'] and not t['removed_cameras']]
            exit_transitions = [t for t in self.track_transitions if t['removed_cameras'] and not t['added_cameras']]
            switch_transitions = [t for t in self.track_transitions if t['added_cameras'] and t['removed_cameras']]
            
            self.logger.info(f"  进入重叠区域: {len(enter_transitions)} 次")
            self.logger.info(f"  离开重叠区域: {len(exit_transitions)} 次")
            self.logger.info(f"  摄像头切换: {len(switch_transitions)} 次")
            
            # 最常见的转换
            transition_patterns = defaultdict(int)
            for t in self.track_transitions:
                pattern = f"{','.join(sorted(t['from_cameras']))} → {','.join(sorted(t['to_cameras']))}"
                transition_patterns[pattern] += 1
            
            self.logger.info("\n最常见的转换模式:")
            for pattern, count in sorted(transition_patterns.items(), key=lambda x: x[1], reverse=True)[:5]:
                self.logger.info(f"  {pattern}: {count} 次")
        
        # 多摄像头轨迹分析
        multi_cam_analysis = {}
        for global_id, cameras in self.multi_camera_tracks.items():
            if len(cameras) > 1:
                multi_cam_analysis[global_id] = len(cameras)
        
        if multi_cam_analysis:
            self.logger.info(f"\n多摄像头轨迹详情:")
            for global_id, cam_count in sorted(multi_cam_analysis.items(), key=lambda x: x[1], reverse=True):
                cameras = list(self.multi_camera_tracks[global_id])
                self.logger.info(f"  ID {global_id}: {cam_count} 个摄像头 {cameras}")
        
        # 评估和建议
        self.logger.info("\n💡 融合性能评估:")
        
        if self.stats['multi_camera_tracks_count'] == 0:
            self.logger.warning("  ❌ 没有检测到跨摄像头融合，可能存在问题")
            self.logger.info("  建议: 检查重叠区域配置和特征匹配参数")
        elif self.stats['total_transitions'] < 2:
            self.logger.warning("  ⚠️  摄像头转换较少，可能融合不够活跃")
            self.logger.info("  建议: 检查人员是否在重叠区域移动")
        else:
            if self.stats['successful_fusions'] / max(1, self.stats['total_transitions']) > 0.8:
                self.logger.info("  ✅ 融合性能良好，大部分转换成功")
            elif self.stats['successful_fusions'] / max(1, self.stats['total_transitions']) > 0.5:
                self.logger.info("  ⚠️  融合性能一般，有改进空间")
                self.logger.info("  建议: 调整特征阈值或空间距离参数")
            else:
                self.logger.warning("  ❌ 融合性能较差，需要优化")
                self.logger.info("  建议: 检查ReID特征质量和关联算法")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="跨摄像头融合测试")
    parser.add_argument('--duration', '-d', type=int, default=60,
                       help='测试持续时间(秒) (默认: 60)')
    parser.add_argument('--api-url', default='http://127.0.0.1:8000',
                       help='API服务地址')
    
    args = parser.parse_args()
    
    # 设置日志
    setup_logging("INFO")
    
    # 创建测试器
    tester = CrossCameraFusionTester(api_url=args.api_url)
    
    print(f"🔗 启动跨摄像头融合测试")
    print(f"📊 测试时长: {args.duration}秒")
    print(f"🌐 API地址: {args.api_url}")
    print()
    print("重叠区域:")
    for region_name, region_info in tester.overlap_regions.items():
        print(f"  {region_name}: {region_info['cameras']}")
    print()
    print("按 Ctrl+C 提前停止测试")
    print()
    
    try:
        tester.test_fusion_scenarios(duration=args.duration)
    except KeyboardInterrupt:
        print("\n👋 测试已停止")
        tester.generate_fusion_report()


if __name__ == "__main__":
    main()