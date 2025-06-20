#!/usr/bin/env python3
"""测试ZMQ通信的脚本"""

import time
import zmq
import msgpack
import threading
from typing import List

def test_detection_subscriber():
    """测试检测结果订阅"""
    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    
    try:
        # 连接到主ZMQ端口
        subscriber.connect("ipc:///tmp/mall.zmq")
        subscriber.setsockopt(zmq.SUBSCRIBE, b"detections.")
        
        print("检测订阅器已启动，等待检测结果...")
        
        while True:
            if subscriber.poll(timeout=5000):  # 5秒超时
                topic, data = subscriber.recv_multipart(zmq.NOBLOCK)
                
                try:
                    detection_data = msgpack.unpackb(data)
                    camera_id = detection_data.get("camera_id", "unknown")
                    num_detections = len(detection_data.get("detections", []))
                    
                    print(f"接收到检测结果: topic={topic.decode()}, camera_id={camera_id}, detections={num_detections}")
                    
                    if num_detections > 0:
                        for i, det in enumerate(detection_data["detections"][:3]):  # 只显示前3个
                            bbox = det.get("bbox", [])
                            conf = det.get("confidence", 0)
                            print(f"  检测 {i+1}: bbox={bbox}, confidence={conf:.3f}")
                            
                except Exception as e:
                    print(f"解析检测数据失败: {e}")
            else:
                print("5秒内没有收到检测结果...")
                
    except KeyboardInterrupt:
        print("\n停止检测订阅器")
    finally:
        subscriber.close()
        context.term()

def test_frame_publisher():
    """测试帧发布器（模拟数据）"""
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    
    try:
        # 连接到主ZMQ端口
        publisher.connect("ipc:///tmp/mall.zmq")
        
        print("帧发布器已启动，开始发布测试帧...")
        
        frame_number = 0
        while True:
            frame_number += 1
            
            # 创建模拟帧数据
            frame_data = {
                "camera_id": "HallWide",
                "timestamp": time.time(),
                "frame_number": frame_number,
                "jpeg_data": b"fake_jpeg_data_for_testing" * 100,  # 模拟较大的JPEG数据
                "width": 1280,
                "height": 720
            }
            
            packed_data = msgpack.packb(frame_data)
            topic = f"frame.HallWide".encode()
            
            publisher.send_multipart([topic, packed_data], zmq.NOBLOCK)
            print(f"发布测试帧: frame_{frame_number}")
            
            time.sleep(1.0)  # 1秒发布一次
            
    except KeyboardInterrupt:
        print("\n停止帧发布器")
    except Exception as e:
        print(f"发布错误: {e}")
    finally:
        publisher.close()
        context.term()

def test_all_subscribers():
    """测试所有topic的订阅"""
    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    
    try:
        # 连接到主ZMQ端口
        subscriber.connect("ipc:///tmp/mall.zmq")
        subscriber.setsockopt(zmq.SUBSCRIBE, b"")  # 订阅所有消息
        
        print("全量订阅器已启动，监听所有ZMQ消息...")
        
        while True:
            if subscriber.poll(timeout=5000):  # 5秒超时
                parts = subscriber.recv_multipart(zmq.NOBLOCK)
                
                if len(parts) >= 2:
                    topic = parts[0].decode()
                    data_size = len(parts[1])
                    
                    print(f"收到消息: topic={topic}, data_size={data_size} bytes")
                    
                    # 尝试解析消息内容
                    try:
                        data = msgpack.unpackb(parts[1])
                        if isinstance(data, dict):
                            if "camera_id" in data:
                                print(f"  camera_id: {data['camera_id']}")
                            if "detections" in data:
                                print(f"  detections: {len(data['detections'])}")
                            if "frame_number" in data:
                                print(f"  frame_number: {data['frame_number']}")
                    except:
                        print("  无法解析消息内容")
                else:
                    print(f"收到不完整消息: {len(parts)} 部分")
            else:
                print("5秒内没有收到任何消息...")
                
    except KeyboardInterrupt:
        print("\n停止全量订阅器")
    finally:
        subscriber.close()
        context.term()

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("使用方法:")
        print("  python test_zmq_communication.py detect    # 测试检测结果订阅")
        print("  python test_zmq_communication.py frame     # 测试帧发布")
        print("  python test_zmq_communication.py all       # 测试所有消息订阅")
        sys.exit(1)
    
    mode = sys.argv[1]
    
    if mode == "detect":
        test_detection_subscriber()
    elif mode == "frame":
        test_frame_publisher()
    elif mode == "all":
        test_all_subscribers()
    else:
        print(f"未知模式: {mode}")
        sys.exit(1)