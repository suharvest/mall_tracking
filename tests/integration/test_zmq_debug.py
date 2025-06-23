#!/usr/bin/env python3
"""ZMQ调试测试脚本"""

import zmq
import time
import sys

def test_backend_subscription():
    """测试从backend订阅消息"""
    print("测试从backend订阅...")
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.connect('ipc:///tmp/mall_backend.zmq')
    sub.setsockopt(zmq.SUBSCRIBE, b'frames.')
    
    print("等待消息...")
    
    for i in range(5):  # 尝试5次
        if sub.poll(timeout=2000):  # 2秒超时
            try:
                msg = sub.recv_multipart(zmq.NOBLOCK)
                topic = msg[0].decode()
                data_len = len(msg[1])
                print(f"收到消息 {i+1}: topic={topic}, data_len={data_len}")
            except zmq.Again:
                print(f"尝试 {i+1}: 无消息")
        else:
            print(f"尝试 {i+1}: 超时")
    
    sub.close()
    ctx.term()

if __name__ == "__main__":
    test_backend_subscription()