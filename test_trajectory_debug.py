#!/usr/bin/env python3
"""轨迹数据调试脚本 - 发送测试轨迹数据到前端"""

import asyncio
import websockets
import json
import time
import math

async def send_test_trajectory():
    """发送测试轨迹数据到WebSocket"""
    uri = "ws://127.0.0.1:8000/ws"
    
    try:
        async with websockets.connect(uri) as websocket:
            print("🔌 WebSocket连接成功")
            
            # 生成测试轨迹数据
            for i in range(10):
                # 模拟两个人的轨迹
                test_data = {
                    "type": "world_trajectory_update",
                    "data": {
                        "trajectories": {
                            "1": {
                                "points": [
                                    {"x": 100 + i * 10, "y": 100 + i * 5, "timestamp": time.time()},
                                    {"x": 110 + i * 10, "y": 105 + i * 5, "timestamp": time.time()},
                                    {"x": 120 + i * 10, "y": 110 + i * 5, "timestamp": time.time()},
                                ],
                                "color": "#FF6B6B",
                                "active": True
                            },
                            "2": {
                                "points": [
                                    {"x": 300 - i * 8, "y": 200 + math.sin(i * 0.5) * 20, "timestamp": time.time()},
                                    {"x": 292 - i * 8, "y": 205 + math.sin(i * 0.5) * 20, "timestamp": time.time()},
                                    {"x": 284 - i * 8, "y": 210 + math.sin(i * 0.5) * 20, "timestamp": time.time()},
                                ],
                                "color": "#4ECDC4", 
                                "active": True
                            }
                        },
                        "timestamp": time.time()
                    }
                }
                
                await websocket.send(json.dumps(test_data))
                print(f"📤 发送测试轨迹数据 {i+1}/10")
                await asyncio.sleep(1)
                
    except Exception as e:
        print(f"❌ WebSocket连接失败: {e}")

def main():
    """主函数"""
    print("🧪 启动轨迹数据调试工具")
    print("请确保Mall Flow系统正在运行在 http://127.0.0.1:8000")
    print("=" * 50)
    
    asyncio.run(send_test_trajectory())
    
    print("✅ 测试数据发送完成")
    print("请在浏览器中检查是否显示轨迹线")

if __name__ == "__main__":
    main()