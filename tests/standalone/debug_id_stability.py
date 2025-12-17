#!/usr/bin/env python3
"""ID稳定性诊断脚本"""

import sys
import time
import asyncio
import requests
import json
from pathlib import Path
from collections import defaultdict, deque
from typing import Dict, List, Set

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from mall_flow.utils import get_logger, setup_logging


class IDStabilityMonitor:
    """ID稳定性监控器"""
    
    def __init__(self, api_url: str = "http://127.0.0.1:8000"):
        self.api_url = api_url
        self.logger = get_logger("id_stability")
        
        # 跟踪数据
        self.track_history: Dict[str, Dict[int, deque]] = defaultdict(lambda: defaultdict(lambda: deque(maxlen=50)))
        self.id_changes: List[Dict] = []
        self.last_global_tracks: Dict[int, Dict] = {}
        
        # 统计
        self.stats = {
            'total_tracks_seen': 0,
            'id_changes_count': 0,
            'stable_tracks': 0,
            'short_lived_tracks': 0
        }
    
    def analyze_tracks(self, global_tracks: List[Dict]) -> Dict:
        """分析轨迹稳定性"""
        current_time = time.time()
        analysis = {
            'id_changes': [],
            'new_tracks': [],
            'disappeared_tracks': [],
            'stable_tracks': []
        }
        
        current_ids = {track['global_id'] for track in global_tracks}
        previous_ids = set(self.last_global_tracks.keys())
        
        # 检查新出现的轨迹
        new_ids = current_ids - previous_ids
        for track in global_tracks:
            if track['global_id'] in new_ids:
                analysis['new_tracks'].append({
                    'global_id': track['global_id'],
                    'position': track['world_position'],
                    'cameras': track['cameras'],
                    'timestamp': current_time
                })
        
        # 检查消失的轨迹
        disappeared_ids = previous_ids - current_ids
        for global_id in disappeared_ids:
            if global_id in self.last_global_tracks:
                last_track = self.last_global_tracks[global_id]
                analysis['disappeared_tracks'].append({
                    'global_id': global_id,
                    'last_position': last_track['world_position'],
                    'cameras': last_track['cameras'],
                    'timestamp': current_time
                })
        
        # 检查位置跳跃（可能的ID切换）
        for track in global_tracks:
            global_id = track['global_id']
            if global_id in self.last_global_tracks:
                last_pos = self.last_global_tracks[global_id]['world_position']
                curr_pos = track['world_position']
                
                # 计算位置变化
                dx = curr_pos['x'] - last_pos['x']
                dy = curr_pos['y'] - last_pos['y']
                distance = (dx**2 + dy**2)**0.5
                
                # 如果位置跳跃超过3米，可能是ID切换
                if distance > 3.0:
                    analysis['id_changes'].append({
                        'global_id': global_id,
                        'distance_jump': distance,
                        'from_position': last_pos,
                        'to_position': curr_pos,
                        'cameras': track['cameras'],
                        'timestamp': current_time
                    })
                    self.id_changes.append(analysis['id_changes'][-1])
                    self.stats['id_changes_count'] += 1
                else:
                    # 稳定轨迹
                    analysis['stable_tracks'].append({
                        'global_id': global_id,
                        'distance_moved': distance,
                        'cameras': track['cameras']
                    })
        
        # 更新历史
        self.last_global_tracks = {track['global_id']: track for track in global_tracks}
        
        return analysis
    
    def get_api_data(self) -> Dict:
        """获取API数据"""
        try:
            # 获取全局轨迹
            response = requests.get(f"{self.api_url}/api/global-tracks", timeout=2)
            if response.status_code == 200:
                return response.json()
            else:
                return {}
        except Exception as e:
            self.logger.debug(f"获取API数据失败: {e}")
            return {}
    
    def monitor_loop(self, duration: int = 60):
        """监控循环"""
        self.logger.info(f"开始ID稳定性监控，持续{duration}秒")
        
        start_time = time.time()
        check_interval = 0.5  # 每0.5秒检查一次
        
        while time.time() - start_time < duration:
            try:
                # 获取数据
                api_data = self.get_api_data()
                
                if 'global_tracks' in api_data:
                    global_tracks = api_data['global_tracks']
                    
                    if global_tracks:
                        # 分析稳定性
                        analysis = self.analyze_tracks(global_tracks)
                        
                        # 报告问题
                        if analysis['id_changes']:
                            for change in analysis['id_changes']:
                                self.logger.warning(
                                    f"⚠️  ID {change['global_id']} 位置跳跃: "
                                    f"{change['distance_jump']:.1f}m "
                                    f"从 {change['from_position']} 到 {change['to_position']}"
                                )
                        
                        if analysis['new_tracks']:
                            for track in analysis['new_tracks']:
                                self.logger.info(
                                    f"🆕 新轨迹 ID {track['global_id']} "
                                    f"位置 {track['position']} "
                                    f"摄像头 {track['cameras']}"
                                )
                        
                        if analysis['disappeared_tracks']:
                            for track in analysis['disappeared_tracks']:
                                self.logger.info(
                                    f"👻 轨迹消失 ID {track['global_id']} "
                                    f"最后位置 {track['last_position']}"
                                )
                
                time.sleep(check_interval)
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                self.logger.error(f"监控异常: {e}")
                time.sleep(1)
        
        # 生成报告
        self.generate_report()
    
    def generate_report(self):
        """生成稳定性报告"""
        self.logger.info("=" * 50)
        self.logger.info("📊 ID稳定性监控报告")
        self.logger.info("=" * 50)
        
        # 统计信息
        total_changes = len(self.id_changes)
        self.logger.info(f"总ID变化次数: {total_changes}")
        
        if total_changes == 0:
            self.logger.info("✅ 没有检测到ID跳跃，系统稳定！")
        else:
            self.logger.info(f"⚠️  检测到 {total_changes} 次ID跳跃")
            
            # 分析跳跃模式
            jump_distances = [change['distance_jump'] for change in self.id_changes]
            avg_jump = sum(jump_distances) / len(jump_distances)
            max_jump = max(jump_distances)
            
            self.logger.info(f"平均跳跃距离: {avg_jump:.1f}m")
            self.logger.info(f"最大跳跃距离: {max_jump:.1f}m")
            
            # 显示最严重的几个跳跃
            sorted_changes = sorted(self.id_changes, key=lambda x: x['distance_jump'], reverse=True)
            self.logger.info("最严重的ID跳跃:")
            for i, change in enumerate(sorted_changes[:3]):
                self.logger.info(
                    f"  {i+1}. ID {change['global_id']}: {change['distance_jump']:.1f}m "
                    f"摄像头 {change['cameras']}"
                )
        
        # 建议
        self.logger.info("💡 建议:")
        if total_changes > 5:
            self.logger.info("  • ID切换较频繁，建议降低关联阈值")
            self.logger.info("  • 检查ReID特征提取的稳定性")
            self.logger.info("  • 考虑增加空间关联权重")
        elif total_changes > 0:
            self.logger.info("  • 少量ID切换正常，继续观察")
        else:
            self.logger.info("  • 系统运行稳定，ID关联良好")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="ID稳定性监控")
    parser.add_argument('--duration', '-d', type=int, default=30,
                       help='监控持续时间(秒) (默认: 30)')
    parser.add_argument('--api-url', default='http://127.0.0.1:8000',
                       help='API服务地址 (默认: http://127.0.0.1:8000)')
    
    args = parser.parse_args()
    
    # 设置日志
    setup_logging("INFO")
    
    # 创建监控器
    monitor = IDStabilityMonitor(api_url=args.api_url)
    
    print(f"🔍 启动ID稳定性监控")
    print(f"📊 监控时长: {args.duration}秒")
    print(f"🌐 API地址: {args.api_url}")
    print()
    print("按 Ctrl+C 提前停止监控")
    print()
    
    try:
        # 启动监控
        monitor.monitor_loop(duration=args.duration)
    except KeyboardInterrupt:
        print("\n👋 监控已停止")
        monitor.generate_report()


if __name__ == "__main__":
    main()