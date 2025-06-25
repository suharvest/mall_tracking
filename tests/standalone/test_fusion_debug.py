#!/usr/bin/env python3
"""调试融合模块"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 设置日志
import os
import sys

# 动态获取项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)
from mall_flow.utils import setup_logging
setup_logging()

print("开始测试融合模块...")

try:
    from mall_flow.fusion.service import FusionService
    print("FusionService导入成功")
    
    # 创建服务
    service = FusionService()
    print("FusionService创建成功")
    
    # 启动服务
    service.start()
    print("FusionService启动成功")
    
    import time
    time.sleep(5)
    
    stats = service.get_stats()
    print(f"统计信息: {stats}")
    
    service.stop()
    print("测试完成")
    
except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()