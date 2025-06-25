#!/usr/bin/env python3
"""测试WebSocket连接并监控消息"""

import asyncio
import json
import websockets
import signal
import sys

# 统计信息
stats = {
    "local_tracks_update": 0,
    "world_trajectory_update": 0,
    "analytics_update": 0,
    "other": 0,
    "total": 0
}

running = True

def signal_handler(sig, frame):
    global running
    print("\n收到中断信号，正在退出...")
    running = False
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

async def monitor_websocket():
    uri = "ws://localhost:8000/ws"
    
    try:
        async with websockets.connect(uri) as websocket:
            print(f"✅ 已连接到 {uri}")
            print("正在监听消息...\n")
            
            while running:
                try:
                    message = await asyncio.wait_for(websocket.recv(), timeout=1.0)
                    data = json.loads(message)
                    
                    msg_type = data.get("type", "unknown")
                    timestamp = data.get("timestamp", 0)
                    
                    stats["total"] += 1
                    
                    if msg_type == "local_tracks_update":
                        stats["local_tracks_update"] += 1
                        # 显示摄像头和轨迹数量
                        tracks_data = data.get("data", {})
                        camera_id = tracks_data.get("camera_id", "unknown")
                        tracks = tracks_data.get("tracks", [])
                        print(f"📹 local_tracks_update - 摄像头: {camera_id}, 轨迹数: {len(tracks)}")
                        
                    elif msg_type == "world_trajectory_update":
                        stats["world_trajectory_update"] += 1
                        # 显示轨迹数量
                        traj_data = data.get("data", {})
                        trajectories = traj_data.get("trajectories", {})
                        print(f"🗺️  world_trajectory_update - 轨迹数: {len(trajectories)}")
                        
                    elif msg_type == "analytics_update":
                        stats["analytics_update"] += 1
                        print(f"📊 analytics_update")
                        
                    else:
                        stats["other"] += 1
                        print(f"❓ 未知消息类型: {msg_type}")
                    
                    # 每10条消息显示一次统计
                    if stats["total"] % 10 == 0:
                        print(f"\n📈 统计信息:")
                        print(f"  - 总消息数: {stats['total']}")
                        print(f"  - local_tracks_update: {stats['local_tracks_update']}")
                        print(f"  - world_trajectory_update: {stats['world_trajectory_update']}")
                        print(f"  - analytics_update: {stats['analytics_update']}")
                        print(f"  - 其他: {stats['other']}\n")
                        
                except asyncio.TimeoutError:
                    # 超时是正常的，继续等待
                    continue
                except json.JSONDecodeError as e:
                    print(f"❌ JSON解析错误: {e}")
                    continue
                    
    except websockets.exceptions.ConnectionClosed:
        print("❌ WebSocket连接已关闭")
    except Exception as e:
        print(f"❌ 错误: {e}")

async def main():
    print("🚀 WebSocket消息监控器")
    print("按 Ctrl+C 退出\n")
    
    await monitor_websocket()

if __name__ == "__main__":
    asyncio.run(main())