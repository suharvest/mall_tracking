#!/usr/bin/env python3
"""测试API是否能够接收到Reid消息"""

import time
import zmq
import msgpack
import os
import sys

# 动态获取项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)
from mall_flow.utils.zmq_utils import create_sub_socket

def test_api_reid_messages():
    """模拟API监听Reid消息"""
    
    context = zmq.Context()
    # 使用和API相同的订阅方式
    subscriber = create_sub_socket(context, ["frames.", "tracks.", "reid.", "projection.", "fusion.global_tracks"])
    subscriber.setsockopt(zmq.RCVTIMEO, 5000)  # 5秒超时
    
    print("测试API订阅Reid消息...")
    
    frames_count = 0
    tracks_count = 0
    reid_count = 0
    projection_count = 0
    fusion_count = 0
    
    try:
        for i in range(20):  # 检查20条消息
            try:
                message_parts = subscriber.recv_multipart()
                if len(message_parts) < 2:
                    continue
                
                topic, msg = message_parts[-2:]
                topic_str = topic.decode('utf-8')
                data = msgpack.loads(msg, raw=False)
                
                if topic_str.startswith("frames."):
                    frames_count += 1
                elif topic_str.startswith("tracks."):
                    tracks_count += 1
                    tracks = data.get("tracks", [])
                    print(f"📊 轨迹: {topic_str}, 数量: {len(tracks)}")
                elif topic_str.startswith("reid."):
                    reid_count += 1
                    global_tracks = data.get("global_tracks", [])
                    print(f"🎯 Reid输出: {topic_str}, 全局轨迹数: {len(global_tracks)}")
                    if global_tracks:
                        track = global_tracks[0]
                        global_id = track.get("global_id")
                        local_id = track.get("local_track_id")
                        print(f"   轨迹详情: 本地ID={local_id} -> 全局ID={global_id}")
                elif topic_str.startswith("projection."):
                    projection_count += 1
                    print(f"📍 投影: {topic_str}")
                elif topic_str.startswith("fusion."):
                    fusion_count += 1
                    print(f"🔗 融合: {topic_str}")
                        
            except zmq.Again:
                print("⏰ 接收超时")
                break
            except Exception as e:
                print(f"❌ 错误: {e}")
                
    finally:
        subscriber.close()
        context.term()
    
    print(f"\n📊 API订阅测试结果:")
    print(f"  帧消息: {frames_count}")
    print(f"  轨迹消息: {tracks_count}")
    print(f"  Reid输出: {reid_count}")
    print(f"  投影消息: {projection_count}")
    print(f"  融合消息: {fusion_count}")
    
    if reid_count > 0:
        print("✅ API应该能够接收到Reid消息并广播给前端")
    else:
        print("❌ API没有接收到Reid消息，前端不会显示包围盒")

if __name__ == "__main__":
    test_api_reid_messages()