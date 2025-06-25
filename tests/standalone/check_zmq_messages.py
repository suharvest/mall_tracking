#!/usr/bin/env python3
"""检查ZMQ消息流"""

import zmq
import time
import msgpack
from collections import defaultdict

def main():
    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    subscriber.connect("ipc:///tmp/mall_backend.zmq")
    subscriber.setsockopt(zmq.SUBSCRIBE, b"")  # 订阅所有消息
    
    # 消息计数器
    message_counts = defaultdict(int)
    start_time = time.time()
    
    print("开始监听ZMQ消息...")
    
    try:
        while time.time() - start_time < 10:  # 监听10秒
            if subscriber.poll(timeout=100):
                message = subscriber.recv_multipart()
                if len(message) >= 2:
                    topic = message[-2].decode('utf-8')
                    message_counts[topic] += 1
                    
                    # 特别关注projection和fusion消息
                    if "projection" in topic or "fusion" in topic:
                        try:
                            data = msgpack.unpackb(message[-1], raw=False, strict_map_key=False)
                            data_keys = list(data.keys()) if isinstance(data, dict) else []
                            print(f"[{time.strftime('%H:%M:%S')}] {topic}: keys={data_keys}")
                        except:
                            print(f"[{time.strftime('%H:%M:%S')}] {topic}: (无法解析)")
    
    except KeyboardInterrupt:
        pass
    
    finally:
        print("\n消息统计:")
        print("-" * 50)
        for topic, count in sorted(message_counts.items()):
            print(f"{topic}: {count} 条消息")
        
        subscriber.close()
        context.term()

if __name__ == "__main__":
    main()