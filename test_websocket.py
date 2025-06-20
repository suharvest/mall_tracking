#!/usr/bin/env python3
"""测试WebSocket连接和数据"""

import asyncio
import websockets
import json
import time

async def test_websocket():
    uri = "ws://127.0.0.1:8000/ws"
    
    try:
        print(f"🔌 连接到: {uri}")
        async with websockets.connect(uri) as websocket:
            print("✅ WebSocket连接成功")
            
            # 发送心跳
            await websocket.send(json.dumps({"type": "ping"}))
            print("📤 发送心跳")
            
            # 监听消息
            print("👂 监听消息...")
            timeout_count = 0
            
            while timeout_count < 10:  # 最多等待10个超时周期
                try:
                    message = await asyncio.wait_for(websocket.recv(), timeout=2.0)
                    data = json.loads(message)
                    print(f"📨 收到消息: {data['type']}")
                    
                    if data['type'] == 'trajectory_update':
                        positions = data.get('data', {}).get('positions', [])
                        print(f"🗺️ 轨迹更新: {len(positions)} 个位置点")
                        for pos in positions[:3]:  # 只显示前3个
                            print(f"   - ID: {pos.get('global_id')}, 位置: ({pos.get('x', 0):.1f}, {pos.get('y', 0):.1f})")
                    
                    timeout_count = 0  # 重置超时计数
                    
                except asyncio.TimeoutError:
                    timeout_count += 1
                    print(f"⏰ 等待数据... ({timeout_count}/10)")
                    
    except Exception as e:
        print(f"❌ WebSocket连接失败: {e}")

if __name__ == "__main__":
    asyncio.run(test_websocket())