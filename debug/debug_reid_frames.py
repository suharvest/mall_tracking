#!/usr/bin/env python3
"""专门调试Reid模块的frames接收"""

import time
import zmq
import msgpack
from collections import defaultdict, deque
from mall_flow.utils.zmq_utils import create_sub_socket
from mall_flow.utils import get_logger

def simulate_reid_frames_processing():
    """模拟Reid模块的frames处理"""
    
    logger = get_logger("debug_reid_frames")
    
    # 模拟Reid的frame_cache
    frame_cache = defaultdict(lambda: deque(maxlen=10))
    cache_timestamps = {}
    
    context = zmq.Context()
    subscriber = create_sub_socket(context, ["tracks.", "frames."])
    
    logger.info("开始监听frames和tracks消息...")
    
    frame_count = 0
    track_count = 0
    
    try:
        for i in range(20):  # 处理20条消息
            try:
                subscriber.setsockopt(zmq.RCVTIMEO, 2000)
                message_parts = subscriber.recv_multipart()
                
                if len(message_parts) < 2:
                    continue
                
                topic, msg = message_parts[-2:]
                topic_str = topic.decode('utf-8')
                camera_id = topic_str.split('.')[-1]
                data = msgpack.loads(msg, raw=False)
                
                if topic_str.startswith("frames."):
                    # 模拟Reid的帧缓存逻辑
                    frame_cache[camera_id].append(data)
                    cache_timestamps[camera_id] = time.time()
                    frame_count += 1
                    
                    print(f"📸 帧缓存: {camera_id}, 缓存大小: {len(frame_cache[camera_id])}")
                    print(f"   时间戳: {data.get('timestamp')}")
                    print(f"   帧数据键: {list(data.keys())}")
                    
                elif topic_str.startswith("tracks."):
                    track_count += 1
                    timestamp = data.get("timestamp", time.time())
                    tracks = data.get("tracks", [])
                    
                    print(f"🎯 轨迹处理: {camera_id}, 轨迹数: {len(tracks)}")
                    print(f"   时间戳: {timestamp}")
                    
                    # 模拟查找匹配帧
                    cache = frame_cache[camera_id]
                    if cache:
                        best_match = None
                        min_diff = 0.5
                        
                        for frame_data in reversed(cache):
                            diff = abs(frame_data['timestamp'] - timestamp)
                            if diff < min_diff:
                                min_diff = diff
                                best_match = frame_data
                        
                        if best_match:
                            print(f"   ✅ 找到匹配帧，时间差: {min_diff:.3f}秒")
                            
                            # 模拟特征提取和Reid处理
                            if tracks:
                                for track in tracks[:1]:  # 只处理第一个轨迹
                                    bbox = track.get("bbox")
                                    local_id = track.get("local_track_id")
                                    confidence = track.get("confidence")
                                    
                                    print(f"   🔍 处理轨迹: ID={local_id}, 置信度={confidence:.3f}")
                                    print(f"     包围盒: {bbox}")
                                    
                                    # 检查数据完整性
                                    if bbox and len(bbox) == 4:
                                        print(f"     ✅ 数据完整，可以进行特征提取")
                                    else:
                                        print(f"     ❌ 包围盒数据不完整")
                        else:
                            print(f"   ❌ 未找到匹配帧，缓存大小: {len(cache)}")
                    else:
                        print(f"   ❌ 摄像头 {camera_id} 没有帧缓存")
                        
            except zmq.Again:
                print("⏰ 接收超时，继续等待...")
                continue
            except Exception as e:
                print(f"❌ 处理错误: {e}")
                continue
    
    finally:
        subscriber.close()
        context.term()
    
    print(f"\n📊 统计:")
    print(f"总帧数: {frame_count}")
    print(f"总轨迹消息: {track_count}")
    print(f"缓存摄像头数: {len(frame_cache)}")
    for cam_id, cache in frame_cache.items():
        print(f"  {cam_id}: {len(cache)} 帧")

if __name__ == "__main__":
    simulate_reid_frames_processing()