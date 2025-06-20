#!/usr/bin/env python3
"""简化的ZMQ代理转发器"""

import zmq
import time
from mall_flow.utils import get_logger

def main():
    logger = get_logger("zmq_proxy")
    
    context = zmq.Context()
    
    # 前端：BIND，接收发布者的消息
    frontend = context.socket(zmq.XSUB)
    frontend.bind("ipc:///tmp/mall.zmq")
    logger.info("前端绑定到: ipc:///tmp/mall.zmq")
    
    # 后端：BIND，订阅者连接到这里
    backend = context.socket(zmq.XPUB) 
    backend.bind("ipc:///tmp/mall_sub.zmq")
    logger.info("后端绑定到: ipc:///tmp/mall_sub.zmq")
    
    logger.info("ZMQ代理启动，开始转发消息...")
    
    try:
        # 启动代理
        zmq.proxy(frontend, backend)
    except KeyboardInterrupt:
        logger.info("收到停止信号，关闭代理")
    finally:
        frontend.close()
        backend.close()
        context.term()

if __name__ == "__main__":
    main()