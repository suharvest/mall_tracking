#!/usr/bin/env python3
"""快速检查Reid模块是否接收到消息"""

import time
import zmq
import msgpack
import os
import sys

# 动态获取项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)
from mall_flow.utils.zmq_utils import create_sub_socket

def check_reid_messages():
    context = zmq.Context()
    subscriber = create_sub_socket(context, ["tracks.", "frames.", "reid."])
    subscriber.setsockopt(zmq.RCVTIMEO, 3000)  # 3秒超时
    
    print("检查Reid应该接收的消息...")
    
    frames_count = 0
    tracks_count = 0
    reid_count = 0
    
    try:
        for i in range(10):  # 检查10条消息
            try:
                message_parts = subscriber.recv_multipart()
                if len(message_parts) < 2:
                    continue
                
                topic, msg = message_parts[-2:]
                topic_str = topic.decode('utf-8')
                data = msgpack.loads(msg, raw=False)
                
                if topic_str.startswith("frames."):
                    frames_count += 1
                    print(f"✅ 帧消息: {topic_str}")
                elif topic_str.startswith("tracks."):
                    tracks_count += 1
                    tracks = data.get("tracks", [])
                    print(f"✅ 轨迹消息: {topic_str}, 轨迹数: {len(tracks)}")
                    if tracks:
                        print(f"   首个轨迹: ID={tracks[0].get('local_track_id')}, 置信度={tracks[0].get('confidence')}")
                elif topic_str.startswith("reid."):
                    reid_count += 1
                    global_tracks = data.get("global_tracks", [])
                    print(f"🎯 Reid输出: {topic_str}, 全局轨迹数: {len(global_tracks)}")
                    if global_tracks:
                        track = global_tracks[0]
                        print(f"   全局轨迹: 本地ID={track.get('local_track_id')} -> 全局ID={track.get('global_id')}")
                        
            except zmq.Again:
                print("⏰ 接收超时")
                break
            except Exception as e:
                print(f"❌ 错误: {e}")
                
    finally:
        subscriber.close()
        context.term()
    
    print(f"\n📊 结果: 帧消息 {frames_count} 条, 轨迹消息 {tracks_count} 条, Reid输出 {reid_count} 条")
    
    if frames_count > 0 and tracks_count > 0:
        print("✅ Reid输入数据正常")
    else:
        print("❌ Reid输入数据缺失")
    
    if reid_count > 0:
        print("✅ Reid输出正常 - 前端应该能看到包围盒")
    else:
        print("❌ Reid没有输出 - 前端看不到包围盒")

if __name__ == "__main__":
    check_reid_messages()