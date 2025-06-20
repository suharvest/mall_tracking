#!/usr/bin/env python3
"""调试ZMQ消息传递的工具"""

import zmq
import msgpack
import time
import signal
import sys

def signal_handler(sig, frame):
    print('\n收到停止信号，正在退出...')
    sys.exit(0)

def monitor_zmq():
    """监听ZMQ消息"""
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    
    # 连接到ZMQ
    zmq_uri = "ipc:///tmp/mall.zmq"
    socket.connect(zmq_uri)
    
    # 订阅所有消息
    socket.setsockopt(zmq.SUBSCRIBE, b"")
    
    print(f"正在监听ZMQ消息: {zmq_uri}")
    print("订阅所有话题...")
    print("-" * 60)
    
    message_counts = {}
    last_stats_time = time.time()
    
    try:
        while True:
            if socket.poll(timeout=1000):  # 1秒超时
                try:
                    parts = socket.recv_multipart(zmq.NOBLOCK)
                    if len(parts) >= 2:
                        topic = parts[0].decode()
                        data = parts[1]
                        
                        # 统计消息数量
                        message_counts[topic] = message_counts.get(topic, 0) + 1
                        
                        # 尝试解包数据
                        try:
                            message_data = msgpack.unpackb(data, raw=False, strict_map_key=False)
                            data_summary = str(type(message_data))
                            if isinstance(message_data, dict):
                                keys = list(message_data.keys())[:5]  # 只显示前5个key
                                data_summary = f"dict with keys: {keys}"
                        except Exception as e:
                            data_summary = f"msgpack unpack failed: {e}"
                        
                        print(f"[{time.strftime('%H:%M:%S')}] {topic} - {len(data)} bytes - {data_summary}")
                        
                        # 如果是检测消息，显示详细信息
                        if topic.startswith("detections.") and isinstance(message_data, dict):
                            detections = message_data.get("detections", [])
                            print(f"  └─ 检测到 {len(detections)} 个目标")
                            for det in detections[:3]:  # 只显示前3个
                                bbox = det.get("bbox", [])
                                conf = det.get("confidence", 0)
                                print(f"     - bbox: {bbox}, conf: {conf:.3f}")
                        
                except zmq.Again:
                    continue
                except Exception as e:
                    print(f"处理消息异常: {e}")
            
            # 定期显示统计
            current_time = time.time()
            if current_time - last_stats_time > 10:  # 每10秒显示一次统计
                print(f"\n📊 消息统计 (最近10秒):")
                for topic, count in sorted(message_counts.items()):
                    print(f"  {topic}: {count} 条消息")
                print("-" * 60)
                message_counts.clear()
                last_stats_time = current_time
                
    except KeyboardInterrupt:
        print("\n收到中断信号")
    finally:
        socket.close()
        context.term()
        print("ZMQ监听已停止")

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)
    monitor_zmq()