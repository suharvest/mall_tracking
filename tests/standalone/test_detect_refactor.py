#!/usr/bin/env python3
"""
测试重构后的detect模块功能
验证tracks消息是否包含jpeg_bytes字段
"""

import time
import zmq
import msgpack
import threading
import signal
import sys
from datetime import datetime
import subprocess
import os

# 全局控制变量
running = True
tracks_received = 0
frames_with_jpeg = 0
frames_without_jpeg = 0
sample_messages = []


def signal_handler(sig, frame):
    """处理Ctrl+C信号"""
    global running
    print("\n\n收到退出信号，正在停止...")
    running = False
    sys.exit(0)


def subscribe_tracks():
    """订阅并监听tracks.*消息"""
    global running, tracks_received, frames_with_jpeg, frames_without_jpeg, sample_messages
    
    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    subscriber.connect("ipc:///tmp/mall_backend.zmq")
    subscriber.setsockopt_string(zmq.SUBSCRIBE, "tracks.")
    
    print("📡 已连接到ZMQ backend，监听 tracks.* 消息...")
    
    # 设置超时避免阻塞
    subscriber.setsockopt(zmq.RCVTIMEO, 1000)  # 1秒超时
    
    while running:
        try:
            message = subscriber.recv_multipart()
            
            if len(message) >= 2:
                topic = message[-2].decode('utf-8')
                data = msgpack.unpackb(message[-1], raw=False)
                
                tracks_received += 1
                
                # 检查数据结构
                if isinstance(data, dict):
                    camera_id = data.get('camera_id', 'unknown')
                    timestamp = data.get('timestamp', 0)
                    tracks = data.get('tracks', [])
                    jpeg_bytes = data.get('jpeg_bytes')
                    
                    # 统计jpeg_bytes字段
                    if jpeg_bytes is not None:
                        frames_with_jpeg += 1
                        jpeg_size = len(jpeg_bytes) if isinstance(jpeg_bytes, bytes) else 0
                    else:
                        frames_without_jpeg += 1
                        jpeg_size = 0
                    
                    # 保存前5个消息作为样本
                    if len(sample_messages) < 5:
                        sample_info = {
                            'topic': topic,
                            'camera_id': camera_id,
                            'timestamp': timestamp,
                            'track_count': len(tracks),
                            'has_jpeg': jpeg_bytes is not None,
                            'jpeg_size': jpeg_size,
                            'tracks': []
                        }
                        
                        # 添加track详情
                        for track in tracks[:3]:  # 最多显示3个track
                            track_info = {
                                'track_id': track.get('track_id'),
                                'bbox': track.get('bbox'),
                                'confidence': track.get('confidence')
                            }
                            sample_info['tracks'].append(track_info)
                        
                        sample_messages.append(sample_info)
                    
                    # 实时输出进度
                    print(f"\r📊 已接收: {tracks_received} | "
                          f"✅ 包含JPEG: {frames_with_jpeg} | "
                          f"❌ 无JPEG: {frames_without_jpeg} | "
                          f"摄像头: {camera_id} | "
                          f"轨迹数: {len(tracks)} | "
                          f"JPEG大小: {jpeg_size/1024:.1f}KB", end='')
                
        except zmq.Again:
            # 超时，继续循环
            continue
        except Exception as e:
            print(f"\n❌ 处理消息错误: {e}")
            continue
    
    subscriber.close()
    context.term()


def run_test():
    """运行测试"""
    global running
    
    print("🚀 开始测试重构后的detect模块...\n")
    
    # 检查ZMQ代理是否运行
    print("1️⃣ 检查ZMQ代理状态...")
    proxy_running = os.system("pgrep -f 'zmq_proxy' > /dev/null") == 0
    if not proxy_running:
        print("❌ ZMQ代理未运行！请先启动: python -m mall_flow.comm.zmq_proxy")
        return
    print("✅ ZMQ代理正在运行\n")
    
    # 检查数据采集是否运行
    print("2️⃣ 检查数据采集模块...")
    ingest_running = os.system("pgrep -f 'cam_ingest' > /dev/null") == 0
    if not ingest_running:
        print("❌ 数据采集未运行！请先启动: python -m mall_flow.ingest.cam_ingest")
        return
    print("✅ 数据采集正在运行\n")
    
    # 启动detect模块
    print("3️⃣ 启动detect模块...")
    detect_process = subprocess.Popen(
        ["python", "-m", "mall_flow.detect.yolo"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    time.sleep(3)  # 等待初始化
    
    if detect_process.poll() is not None:
        print("❌ detect模块启动失败！")
        stdout, stderr = detect_process.communicate()
        print(f"错误信息: {stderr.decode()}")
        return
    print("✅ detect模块已启动\n")
    
    # 启动消息监听线程
    print("4️⃣ 开始监听tracks消息...\n")
    listener_thread = threading.Thread(target=subscribe_tracks, daemon=True)
    listener_thread.start()
    
    # 运行测试10秒
    test_duration = 10
    print(f"⏱️  测试将运行 {test_duration} 秒...\n")
    
    start_time = time.time()
    while time.time() - start_time < test_duration and running:
        time.sleep(0.1)
    
    # 停止测试  
    print("\n\n5️⃣ 正在停止测试...")
    running = False
    
    # 终止detect进程
    detect_process.terminate()
    detect_process.wait()
    
    # 等待线程结束
    listener_thread.join(timeout=2)
    
    # 输出测试结果
    print("\n" + "="*60)
    print("📊 测试结果总结")
    print("="*60)
    print(f"总接收消息数: {tracks_received}")
    print(f"包含JPEG的消息: {frames_with_jpeg} ({frames_with_jpeg/max(tracks_received,1)*100:.1f}%)")
    print(f"不包含JPEG的消息: {frames_without_jpeg} ({frames_without_jpeg/max(tracks_received,1)*100:.1f}%)")
    
    if frames_with_jpeg > 0:
        print("\n✅ 测试通过！detect模块正确包含了jpeg_bytes字段")
    else:
        print("\n❌ 测试失败！未检测到包含jpeg_bytes的消息")
    
    # 显示样本消息
    if sample_messages:
        print("\n📋 样本消息详情:")
        print("-"*60)
        for i, msg in enumerate(sample_messages):
            print(f"\n消息 #{i+1}:")
            print(f"  主题: {msg['topic']}")
            print(f"  摄像头: {msg['camera_id']}")
            print(f"  时间戳: {msg['timestamp']}")
            print(f"  轨迹数: {msg['track_count']}")
            print(f"  包含JPEG: {'是' if msg['has_jpeg'] else '否'}")
            if msg['has_jpeg']:
                print(f"  JPEG大小: {msg['jpeg_size']/1024:.1f}KB")
            
            if msg['tracks']:
                print(f"  轨迹详情:")
                for track in msg['tracks']:
                    print(f"    - ID: {track['track_id']}, "
                          f"置信度: {track['confidence']:.2f}, "
                          f"边界框: {track['bbox']}")


if __name__ == "__main__":
    # 设置信号处理
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        run_test()
    except Exception as e:
        print(f"\n❌ 测试出错: {e}")
        sys.exit(1)