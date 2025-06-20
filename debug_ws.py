#!/usr/bin/env python3
"""快速调试WebSocket连接"""

import asyncio
import websockets
import json

async def test_connection():
    try:
        async with websockets.connect("ws://127.0.0.1:8000/ws") as websocket:
            print("✅ WebSocket连接成功")
            
            # 发送心跳
            await websocket.send(json.dumps({"type": "ping"}))
            
            # 监听3秒钟
            try:
                message = await asyncio.wait_for(websocket.recv(), timeout=3.0)
                data = json.loads(message)
                print(f"📨 收到消息类型: {data.get('type')}")
                
                if data.get('type') == 'trajectory_update':
                    positions = data.get('data', {}).get('positions', [])
                    print(f"🗺️ 轨迹数据: {len(positions)} 个位置")
                    if positions:
                        print(f"   示例位置: {positions[0]}")
                        
            except asyncio.TimeoutError:
                print("⏰ 3秒内没有收到轨迹消息")
                
    except Exception as e:
        print(f"❌ 连接失败: {e}")

if __name__ == "__main__":
    asyncio.run(test_connection())