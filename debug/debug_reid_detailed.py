#!/usr/bin/env python3
"""详细调试Reid模块的数据接收和处理"""

import time
import zmq
import msgpack
from collections import defaultdict
from mall_flow.utils.zmq_utils import create_sub_socket
from mall_flow.utils import get_logger

logger = get_logger("debug_reid")

def debug_reid_data_flow():
    """调试Reid模块的数据流"""
    
    context = zmq.Context()
    
    # 监听Reid模块应该接收的所有主题
    topics = ["frames.", "tracks.", "reid."]
    
    for topic_prefix in topics:
        print(f"\n=== 测试 {topic_prefix} 消息 ===")
        
        sub = create_sub_socket(context, [topic_prefix], conflate=True)
        sub.setsockopt(zmq.RCVTIMEO, 3000)
        
        message_count = 0
        try:
            for i in range(3):  # 接收3条消息进行分析
                message_parts = sub.recv_multipart()
                topic = message_parts[-2].decode('utf-8')
                data = msgpack.loads(message_parts[-1], raw=False)
                message_count += 1
                
                if topic_prefix == "frames.":
                    print(f"  帧消息 {message_count}: {topic}")
                    print(f"    数据键: {list(data.keys())}")
                    print(f"    时间戳: {data.get('timestamp', 'N/A')}")
                    
                elif topic_prefix == "tracks.":
                    tracks = data.get("tracks", [])
                    print(f"  轨迹消息 {message_count}: {topic}")
                    print(f"    轨迹数量: {len(tracks)}")
                    print(f"    时间戳: {data.get('timestamp', 'N/A')}")
                    if tracks:
                        track = tracks[0]
                        print(f"    示例轨迹ID: {track.get('local_track_id')}")
                        print(f"    示例置信度: {track.get('confidence')}")
                        
                elif topic_prefix == "reid.":
                    reid_tracks = data.get("tracks", [])
                    print(f"  Reid消息 {message_count}: {topic}")
                    print(f"    Reid轨迹数量: {len(reid_tracks)}")
                    if reid_tracks:
                        track = reid_tracks[0]
                        print(f"    全局ID: {track.get('global_id')}")
                        print(f"    本地ID: {track.get('local_track_id')}")
                        
        except zmq.Again:
            print(f"  ❌ 超时：{topic_prefix} 没有消息")
        except Exception as e:
            print(f"  ❌ 错误: {e}")
        finally:
            sub.close()
            
        if message_count > 0:
            print(f"  ✅ 成功接收 {message_count} 条 {topic_prefix} 消息")
    
    # 测试时间戳匹配问题
    print(f"\n=== 测试时间戳匹配 ===")
    frame_sub = create_sub_socket(context, ["frames."], conflate=True)
    track_sub = create_sub_socket(context, ["tracks."], conflate=True)
    
    frame_sub.setsockopt(zmq.RCVTIMEO, 2000)
    track_sub.setsockopt(zmq.RCVTIMEO, 2000)
    
    try:
        # 获取一个帧消息
        frame_parts = frame_sub.recv_multipart()
        frame_data = msgpack.loads(frame_parts[-1], raw=False)
        frame_ts = frame_data.get('timestamp')
        frame_camera = frame_parts[-2].decode('utf-8').split('.')[-1]
        
        # 获取一个轨迹消息
        track_parts = track_sub.recv_multipart()
        track_data = msgpack.loads(track_parts[-1], raw=False)
        track_ts = track_data.get('timestamp')
        track_camera = track_parts[-2].decode('utf-8').split('.')[-1]
        
        print(f"帧消息: {frame_camera}, 时间戳: {frame_ts}")
        print(f"轨迹消息: {track_camera}, 时间戳: {track_ts}")
        
        if frame_camera == track_camera:
            time_diff = abs(frame_ts - track_ts)
            print(f"同摄像头时间差: {time_diff:.3f}秒")
            if time_diff > 0.5:
                print("⚠️ 时间差超过0.5秒，可能导致Reid匹配失败")
            else:
                print("✅ 时间差在合理范围内")
        else:
            print("ℹ️ 不同摄像头，无法直接比较时间戳")
            
    except zmq.Again:
        print("❌ 无法获取足够的消息进行时间戳比较")
    except Exception as e:
        print(f"❌ 时间戳比较错误: {e}")
    finally:
        frame_sub.close()
        track_sub.close()
    
    context.term()
    print("\n调试完成")

if __name__ == "__main__":
    debug_reid_data_flow()