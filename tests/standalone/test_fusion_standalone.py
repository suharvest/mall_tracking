#!/usr/bin/env python3
"""独立测试融合模块"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import os
import sys

# 动态获取项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)
from mall_flow.fusion.service import FusionService
import time

def main():
    print("启动独立的融合服务测试...")
    
    # 创建融合服务
    service = FusionService()
    
    # 启动服务
    service.start()
    
    print("融合服务已启动，等待10秒...")
    
    # 等待并检查统计
    for i in range(10):
        time.sleep(1)
        stats = service.get_stats()
        print(f"[{i+1}s] 统计: 观测={stats['total_observations']}, 融合={stats['total_fusions']}, 活跃轨迹={stats['active_tracks']}")
    
    # 停止服务
    service.stop()
    print("测试完成")

if __name__ == "__main__":
    main()