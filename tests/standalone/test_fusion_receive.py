#!/usr/bin/env python3
"""测试融合模块是否正确接收projection消息"""

import zmq
import msgpack
import time

def main():
    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    subscriber.connect("ipc:///tmp/mall_backend.zmq")
    subscriber.setsockopt(zmq.SUBSCRIBE, b"projection.")
    
    print("订阅projection.*消息，检查数据格式...")
    count = 0
    start_time = time.time()
    
    while count < 10 and time.time() - start_time < 10:
        if subscriber.poll(timeout=1000):
            try:
                # 接收所有部分
                message_parts = subscriber.recv_multipart()
                print(f"收到 {len(message_parts)} 部分的消息")
                
                # ZMQ代理可能添加额外的帧，取最后两个
                if len(message_parts) >= 2:
                    topic = message_parts[-2].decode('utf-8')
                    data = msgpack.unpackb(message_parts[-1], raw=False, strict_map_key=False)
                else:
                    print(f"消息部分不足: {len(message_parts)}")
                    continue
                
                print(f"\n[{count+1}] 收到消息: {topic}")
                print(f"  数据字段: {list(data.keys())}")
                
                # 检查projections字段
                projections = data.get('projections', [])
                print(f"  投影数量: {len(projections)}")
                
                if projections:
                    # 显示第一个投影的详细信息
                    proj = projections[0]
                    print(f"  第一个投影:")
                    print(f"    - global_id: {proj.get('global_id')}")
                    print(f"    - local_track_id: {proj.get('local_track_id')}")
                    print(f"    - world_position: {proj.get('world_position')}")
                    print(f"    - bbox: {proj.get('bbox')}")
                    print(f"    - confidence: {proj.get('confidence')}")
                
                count += 1
            except Exception as e:
                print(f"处理消息时出错: {e}")
    
    subscriber.close()
    context.term()
    
    print(f"\n总共接收 {count} 条projection消息")

if __name__ == "__main__":
    main()