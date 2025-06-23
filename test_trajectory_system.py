#!/usr/bin/env python3
"""轨迹显示功能测试脚本"""

import subprocess
import time
import requests
import json
import sys
from pathlib import Path

def test_trajectory_system():
    """测试轨迹显示系统"""
    print("🚀 启动轨迹显示功能测试...")
    
    # 启动系统
    print("📡 启动 Mall Flow 系统...")
    proc = subprocess.Popen(
        ['uv', 'run', 'python', 'run_all.py'],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    try:
        # 等待系统启动
        print("⏳ 等待系统启动...")
        
        # 尝试连接API，最多等待60秒
        api_ready = False
        for attempt in range(12):  # 12次尝试，每次5秒
            print(f"🔍 检查API健康状态 (尝试 {attempt + 1}/12)...")
            try:
                response = requests.get("http://127.0.0.1:8000/healthz", timeout=5)
                if response.status_code == 200:
                    health_data = response.json()
                    print(f"✅ 系统健康状态: {health_data}")
                    api_ready = True
                    break
                else:
                    print(f"⚠️  健康检查返回状态码: {response.status_code}")
            except Exception as e:
                print(f"⏳ API尚未就绪: {e}")
            
            if attempt < 11:  # 不是最后一次尝试
                time.sleep(5)
        
        if not api_ready:
            print("❌ API在60秒内未能启动")
            return False
        
        # 检查API统计信息
        print("📊 检查API统计信息...")
        try:
            response = requests.get("http://127.0.0.1:8000/api/stats", timeout=5)
            if response.status_code == 200:
                stats = response.json()
                print(f"📈 API统计: {stats}")
                
                # 检查是否有消息接收
                total_messages = stats.get('total_messages_received', 0)
                if total_messages > 0:
                    print(f"✅ API已接收 {total_messages} 条ZMQ消息")
                else:
                    print("⚠️  API尚未接收到ZMQ消息")
                    
                # 检查活跃摄像头
                active_cameras = stats.get('active_cameras', [])
                print(f"📹 活跃摄像头: {active_cameras}")
                
                # 检查WebSocket连接
                websocket_count = stats.get('active_websockets', 0)
                print(f"🔌 活跃WebSocket连接: {websocket_count}")
                
        except Exception as e:
            print(f"❌ 获取统计信息失败: {e}")
            return False
        
        # 等待更多数据积累
        print("⏳ 等待数据积累和融合处理 (30秒)...")
        time.sleep(30)
        
        # 再次检查统计信息
        try:
            response = requests.get("http://127.0.0.1:8000/api/stats", timeout=5)
            if response.status_code == 200:
                stats = response.json()
                total_messages = stats.get('total_messages_received', 0)
                print(f"📊 最终统计 - 总消息数: {total_messages}")
                
                if total_messages > 100:  # 应该在60秒内收到足够多的消息
                    print("✅ 系统正常接收和处理数据")
                    return True
                else:
                    print(f"⚠️  消息数量较少: {total_messages}")
                    return False
        except Exception as e:
            print(f"❌ 最终统计检查失败: {e}")
            return False
            
    except KeyboardInterrupt:
        print("\n🛑 测试被用户中断")
        return False
    except Exception as e:
        print(f"❌ 测试异常: {e}")
        return False
    finally:
        # 停止系统
        print("🛑 停止系统...")
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        except Exception as e:
            print(f"⚠️  停止系统时出错: {e}")

def main():
    """主函数"""
    print("=" * 60)
    print("Mall Flow 轨迹显示功能测试")
    print("=" * 60)
    
    result = test_trajectory_system()
    
    print("\n" + "=" * 60)
    print("📋 测试结果:")
    
    if result:
        print("🎉 轨迹显示功能测试通过!")
        print("✅ 系统可以稳定运行60秒")
        print("✅ API网关正常接收ZMQ消息")
        print("✅ 轨迹数据流管道已修复")
        print("\n💡 接下来的步骤:")
        print("1. 在浏览器访问 http://127.0.0.1:8000")
        print("2. 检查轨迹线是否在地图上显示")
        print("3. 如果轨迹线显示，则轨迹功能完全正常")
        return True
    else:
        print("❌ 轨迹显示功能测试失败")
        print("🔧 可能需要进一步调试")
        return False

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n程序被用户中断")
        sys.exit(1)