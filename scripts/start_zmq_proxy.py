#!/usr/bin/env python3
"""启动ZMQ代理服务的脚本"""

import sys
import asyncio
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from mall_flow.comm.zmq_proxy import ZMQProxyService
from mall_flow.utils import setup_logging, config_manager


def main():
    """主函数"""
    # 设置日志
    env_config = config_manager.env_config
    setup_logging(env_config.get("log_level", "INFO"))
    
    print("=" * 60)
    print("启动Mall Flow ZMQ代理服务")
    print("=" * 60)
    print("这个代理服务解决了ZMQ通信中的端口绑定冲突问题")
    print("发布者连接到前端端点，订阅者连接到后端端点")
    print("=" * 60)
    
    # 启动代理服务
    service = ZMQProxyService()
    service.start_service()


if __name__ == "__main__":
    main()