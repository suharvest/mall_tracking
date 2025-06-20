#!/usr/bin/env python3
"""Debug ZMQ proxy communication"""

import time
import zmq
import msgpack
from collections import defaultdict

def main():
    context = zmq.Context()
    
    # Connect to backend (subscriber side) 
    subscriber = context.socket(zmq.SUB)
    subscriber.connect("ipc:///tmp/mall_backend.zmq")
    subscriber.setsockopt(zmq.SUBSCRIBE, b"frames.")
    
    print("🔍 开始监听ZMQ后端frames消息...")
    print("=" * 60)
    
    message_count = 0
    topic_stats = defaultdict(int)
    
    while True:
        try:
            if subscriber.poll(timeout=1000):
                parts = subscriber.recv_multipart(zmq.NOBLOCK)
                if len(parts) < 2:
                    print("⚠️ 消息部分不完整")
                    continue
                    
                topic, data = parts[0], parts[1]
                topic_str = topic.decode()
                
                message_count += 1
                topic_stats[topic_str] += 1
                
                print(f"📨 Topic: {topic_str}")
                print(f"📏 数据大小: {len(data)} bytes")
                
                # 尝试解包msgpack
                try:
                    message_data = msgpack.unpackb(data, strict_map_key=False)
                    print(f"✅ msgpack解包成功")
                    print(f"🔑 数据键: {list(message_data.keys())}")
                    if "timestamp" in message_data:
                        print(f"⏰ 时间戳: {message_data['timestamp']}")
                    if "jpeg_data" in message_data:
                        print(f"🖼️ JPEG数据: {len(message_data['jpeg_data'])} bytes")
                except Exception as e:
                    print(f"❌ msgpack解包失败: {e}")
                    print(f"🔍 原始数据前100字节: {data[:100]}")
                
                print("-" * 40)
                
                # 每10条消息显示统计
                if message_count % 10 == 0:
                    print(f"📊 统计 (处理了 {message_count} 条消息):")
                    for topic, count in topic_stats.items():
                        print(f"  {topic}: {count}")
                    print("=" * 60)
                    
        except KeyboardInterrupt:
            print("\n🛑 停止监听")
            break
        except Exception as e:
            print(f"❌ 监听异常: {e}")
            time.sleep(0.1)
    
    subscriber.close()
    context.term()
    print("✅ 监听器已关闭")

if __name__ == "__main__":
    main()