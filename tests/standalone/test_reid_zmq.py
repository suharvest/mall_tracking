#!/usr/bin/env python3
"""测试Reid的ZMQ连接"""

import os
import sys

# 动态获取项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

import zmq
import time
from mall_flow.utils.zmq_utils import create_sub_socket

def test_reid_zmq_connection():
    print("测试Reid ZMQ连接...")
    
    context = zmq.Context()
    
    # 使用和Reid相同的连接方式
    subscriber = create_sub_socket(context, ["tracks.", "frames."])
    
    # 设置接收超时
    subscriber.setsockopt(zmq.RCVTIMEO, 5000)  # 5秒超时
    
    print("等待接收消息...")
    
    try:
        for i in range(3):
            print(f"尝试接收第 {i+1} 条消息...")
            try:
                message_parts = subscriber.recv_multipart()
                print(f"✅ 接收到消息: {len(message_parts)} 部分")
                
                if len(message_parts) >= 2:
                    topic = message_parts[-2].decode('utf-8')
                    print(f"   主题: {topic}")
                
            except zmq.Again:
                print(f"   ⏰ 第 {i+1} 次接收超时")
            except Exception as e:
                print(f"   ❌ 接收错误: {e}")
                
    finally:
        subscriber.close()
        context.term()
        print("ZMQ连接已关闭")

if __name__ == "__main__":
    test_reid_zmq_connection()