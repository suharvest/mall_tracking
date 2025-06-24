#!/usr/bin/env python3
"""ZMQ消息调试工具"""

import zmq
import msgpack
import time
import signal
import sys

running = True

def signal_handler(sig, frame):
    global running
    print("\n收到中断信号，正在退出...")
    running = False
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

def main():
    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    subscriber.connect("ipc:///tmp/mall_backend.zmq")
    
    # 订阅所有消息
    subscriber.setsockopt_string(zmq.SUBSCRIBE, "")
    
    print("🔌 已连接到ZMQ后端，监听所有消息...")
    print("按 Ctrl+C 退出\n")
    
    topic_stats = {}
    start_time = time.time()
    msg_count = 0
    
    while running:
        try:
            # 设置接收超时
            subscriber.setsockopt(zmq.RCVTIMEO, 1000)
            
            message = subscriber.recv_multipart()
            msg_count += 1
            
            if len(message) >= 2:
                topic = message[-2].decode('utf-8')
                data_size = len(message[-1])
                
                # 更新统计
                if topic not in topic_stats:
                    topic_stats[topic] = {"count": 0, "size": 0}
                topic_stats[topic]["count"] += 1
                topic_stats[topic]["size"] += data_size
                
                # 显示消息信息
                print(f"📩 [{msg_count}] 主题: {topic}, 大小: {data_size} bytes")
                
                # 对特定主题显示详细信息
                if topic.startswith("reid.") or topic.startswith("projection.") or topic.startswith("fusion."):
                    try:
                        data = msgpack.loads(message[-1], raw=False)
                        if topic.startswith("reid."):
                            tracks = data.get("tracks", [])
                            print(f"   └─ Reid数据: {len(tracks)} 个轨迹")
                        elif topic.startswith("projection."):
                            detections = data.get("detections", [])
                            print(f"   └─ Projection数据: {len(detections)} 个检测")
                        elif topic.startswith("fusion."):
                            global_tracks = data.get("global_tracks", [])
                            print(f"   └─ Fusion数据: {len(global_tracks)} 个全局轨迹")
                    except:
                        pass
                
                # 每30秒显示一次统计
                if msg_count % 100 == 0:
                    elapsed = time.time() - start_time
                    print(f"\n📊 统计信息 (运行时间: {elapsed:.1f}秒):")
                    for topic, stats in sorted(topic_stats.items(), key=lambda x: x[1]["count"], reverse=True)[:10]:
                        print(f"  - {topic}: {stats['count']} 条消息, {stats['size']/1024/1024:.1f} MB")
                    print("")
                    
        except zmq.Again:
            # 超时，继续等待
            continue
        except Exception as e:
            print(f"❌ 错误: {e}")
            continue
    
    subscriber.close()
    context.term()

if __name__ == "__main__":
    main()