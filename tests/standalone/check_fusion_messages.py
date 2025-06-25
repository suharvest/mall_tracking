#!/usr/bin/env python3
"""专门检查fusion消息"""

import zmq
import msgpack
import time

def main():
    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    subscriber.connect("ipc:///tmp/mall_backend.zmq")
    subscriber.setsockopt(zmq.SUBSCRIBE, b"fusion.")
    
    print("监听fusion.*消息...")
    print("等待30秒...")
    
    count = 0
    start_time = time.time()
    
    while time.time() - start_time < 30:
        if subscriber.poll(timeout=1000):
            try:
                message_parts = subscriber.recv_multipart()
                
                if len(message_parts) >= 2:
                    topic = message_parts[-2].decode('utf-8')
                    data = msgpack.unpackb(message_parts[-1], raw=False, strict_map_key=False)
                    
                    print(f"\n[{count+1}] 收到fusion消息: {topic}")
                    print(f"  时间戳: {data.get('timestamp', 'N/A')}")
                    print(f"  全局轨迹数: {len(data.get('global_tracks', []))}")
                    
                    # 显示第一个轨迹的信息
                    tracks = data.get('global_tracks', [])
                    if tracks:
                        track = tracks[0]
                        print(f"  第一个轨迹:")
                        print(f"    - global_id: {track.get('global_id')}")
                        print(f"    - state: {track.get('state', {})}")
                        print(f"    - trajectory: {list(track.get('trajectory', {}).keys())}")
                    
                    count += 1
                    
            except Exception as e:
                print(f"处理消息时出错: {e}")
    
    print(f"\n总共接收 {count} 条fusion消息")
    
    subscriber.close()
    context.term()

if __name__ == "__main__":
    main()