#!/usr/bin/env python3
"""测试ZMQ消息流"""

import zmq
import time
import msgpack
from typing import Dict, Any

def test_zmq_messages():
    """测试ZMQ消息流"""
    context = zmq.Context()
    
    # 订阅所有消息
    subscriber = context.socket(zmq.SUB)
    subscriber.connect("ipc:///tmp/mall.zmq")
    subscriber.setsockopt(zmq.SUBSCRIBE, b"")  # 订阅所有消息
    
    print("🔍 监听ZMQ消息流...")
    print("Topics: frame.*, detections.*, tracks.*")
    print("-" * 50)
    
    message_counts = {
        "frame": 0,
        "detections": 0, 
        "tracks": 0,
        "other": 0
    }
    
    start_time = time.time()
    
    try:
        while True:
            if subscriber.poll(timeout=1000):  # 1秒超时
                try:
                    topic, data = subscriber.recv_multipart(zmq.NOBLOCK)
                    topic_str = topic.decode('utf-8')
                    
                    # 分类计数
                    if topic_str.startswith("frame."):
                        message_counts["frame"] += 1
                        print(f"📹 Frame: {topic_str} ({len(data)} bytes)")
                    elif topic_str.startswith("detections."):
                        message_counts["detections"] += 1
                        # 尝试解码检测数据
                        try:
                            detection_data = msgpack.unpackb(data, raw=False)
                            det_count = len(detection_data.get('detections', []))
                            print(f"🎯 Detection: {topic_str} - {det_count} detections")
                        except:
                            print(f"🎯 Detection: {topic_str} ({len(data)} bytes)")
                    elif topic_str.startswith("tracks."):
                        message_counts["tracks"] += 1
                        print(f"📍 Track: {topic_str} ({len(data)} bytes)")
                    else:
                        message_counts["other"] += 1
                        print(f"❓ Other: {topic_str} ({len(data)} bytes)")
                        
                except zmq.Again:
                    break
            else:
                # 每秒显示统计
                elapsed = time.time() - start_time
                if elapsed >= 1.0:
                    print(f"\n📊 统计 ({elapsed:.1f}s): Frame={message_counts['frame']}, "
                          f"Detections={message_counts['detections']}, "
                          f"Tracks={message_counts['tracks']}, Other={message_counts['other']}")
                    start_time = time.time()
                    
    except KeyboardInterrupt:
        print("\n\n🛑 测试停止")
        
    finally:
        subscriber.close()
        context.term()
        
    # 最终统计
    total = sum(message_counts.values())
    print(f"\n📈 最终统计:")
    print(f"   Frame messages: {message_counts['frame']}")
    print(f"   Detection messages: {message_counts['detections']}")
    print(f"   Track messages: {message_counts['tracks']}")
    print(f"   Other messages: {message_counts['other']}")
    print(f"   Total: {total}")
    
    # 诊断
    if message_counts['frame'] > 0 and message_counts['detections'] == 0:
        print("\n⚠️  诊断: YOLO检测模块可能没有发布检测结果")
    elif message_counts['detections'] > 0 and message_counts['tracks'] == 0:
        print("\n⚠️  诊断: ByteTrack跟踪模块可能没有接收到检测数据")
    elif total == 0:
        print("\n⚠️  诊断: 没有收到任何ZMQ消息，检查模块是否运行")

if __name__ == "__main__":
    test_zmq_messages()