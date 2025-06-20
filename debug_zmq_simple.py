#\!/usr/bin/env python3
"""简单ZMQ调试脚本"""

import zmq
import time

def main():
    print("🔍 测试ZMQ socket连接...")
    
    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    
    try:
        subscriber.connect("ipc:///tmp/mall.zmq")
        subscriber.setsockopt(zmq.SUBSCRIBE, b"")  # 订阅所有消息
        subscriber.setsockopt(zmq.RCVTIMEO, 3000)  # 3秒超时
        
        print("📡 监听所有ZMQ消息...")
        
        for i in range(5):
            try:
                parts = subscriber.recv_multipart(zmq.NOBLOCK)
                topic = parts[0].decode() if parts[0] else "empty"
                data_size = len(parts[1]) if len(parts) > 1 else 0
                
                print(f"📥 消息 {i+1}: Topic={topic}, Size={data_size}B")
                
            except zmq.Again:
                print(f"⏳ 第{i+1}次尝试，无消息...")
                time.sleep(1)
                
    except Exception as e:
        print(f"❌ 错误: {e}")
        
    finally:
        subscriber.close()
        context.term()

if __name__ == "__main__":
    main()
EOF < /dev/null