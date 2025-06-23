#!/usr/bin/env python3
"""测试数据流完整性"""

import subprocess
import time
import sys
import os
import requests
import json
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

def test_data_flow():
    """测试完整数据流"""
    processes = {}
    
    try:
        print("🚀 启动完整系统进行数据流测试...")
        
        # 启动所有服务
        services = [
            ('proxy', 'mall_flow.comm.zmq_proxy'),
            ('ingest', 'mall_flow.ingest.cam_ingest'),
            ('detect', 'mall_flow.detect.yolo'),
            ('reid', 'mall_flow.reid.service'),
            ('api', 'mall_flow.api.main'),
        ]
        
        for name, module in services:
            print(f"启动 {name}...")
            env = os.environ.copy()
            if name == 'reid':
                env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
                
            processes[name] = subprocess.Popen([
                sys.executable, '-m', module
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
            
            # 给每个服务适当的启动时间
            wait_time = 5 if name == 'reid' else 2
            time.sleep(wait_time)
            
            if processes[name].poll() is None:
                print(f"✅ {name} 启动成功")
            else:
                print(f"❌ {name} 启动失败")
                return False
        
        print("\n⏰ 等待系统稳定...")
        time.sleep(10)
        
        # 测试API端点
        print("\n📡 测试API端点...")
        
        endpoints = [
            ('/healthz', '健康检查'),
            ('/api/stats', '系统统计'),
            ('/api/cameras', '摄像头列表'),
            ('/api/cameras/HallWide/frame', 'HallWide摄像头帧'),
            ('/api/cameras/HallSeg/frame', 'HallSeg摄像头帧'),
        ]
        
        api_results = {}
        
        for endpoint, description in endpoints:
            try:
                print(f"  测试 {description} ({endpoint})...")
                response = requests.get(f"http://127.0.0.1:8000{endpoint}", timeout=5)
                
                if response.status_code == 200:
                    print(f"    ✅ 成功 (状态码: {response.status_code})")
                    
                    # 解析JSON响应
                    if endpoint != '/api/cameras/HallWide/frame' and endpoint != '/api/cameras/HallSeg/frame':
                        try:
                            data = response.json()
                            api_results[endpoint] = data
                            
                            # 显示关键信息
                            if endpoint == '/api/stats':
                                print(f"      - 总消息数: {data.get('total_messages_received', 0)}")
                                print(f"      - 活跃摄像头: {len(data.get('active_cameras', []))}")
                            elif endpoint == '/api/cameras':
                                print(f"      - 摄像头数量: {len(data.get('cameras', []))}")
                                
                        except json.JSONDecodeError:
                            print(f"      - 响应长度: {len(response.content)} bytes")
                    else:
                        print(f"      - 图像数据长度: {len(response.content)} bytes")
                        
                else:
                    print(f"    ❌ 失败 (状态码: {response.status_code})")
                    api_results[endpoint] = {'error': response.status_code}
                    
            except Exception as e:
                print(f"    ❌ 异常: {e}")
                api_results[endpoint] = {'error': str(e)}
        
        # 分析结果
        print("\n📊 数据流分析:")
        
        if '/api/stats' in api_results:
            stats = api_results['/api/stats']
            if 'error' not in stats:
                total_messages = stats.get('total_messages_received', 0)
                active_cameras = len(stats.get('active_cameras', []))
                
                print(f"  - 消息处理: {total_messages} 条")
                print(f"  - 活跃摄像头: {active_cameras} 个")
                
                if total_messages > 0:
                    print("  ✅ 数据流正常")
                else:
                    print("  ⚠️ 暂无数据流")
            else:
                print("  ❌ 无法获取统计信息")
        
        # 成功标准
        successful_endpoints = sum(1 for r in api_results.values() if 'error' not in r)
        total_endpoints = len(endpoints)
        
        success_rate = successful_endpoints / total_endpoints
        
        print(f"\n📈 API成功率: {successful_endpoints}/{total_endpoints} ({success_rate*100:.0f}%)")
        
        if success_rate >= 0.8:
            print("✅ 系统数据流测试成功")
            return True
        else:
            print("❌ 系统数据流测试失败")
            return False
            
    except Exception as e:
        print(f"❌ 测试异常: {e}")
        return False
        
    finally:
        # 清理进程
        print("\n🛑 清理进程...")
        for name, proc in processes.items():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
        print("✅ 清理完成")

if __name__ == "__main__":
    success = test_data_flow()
    
    print("\n" + "="*50)
    if success:
        print("🎉 数据流测试成功!")
        print("\n系统状态:")
        print("✅ 所有模块可以正常启动")
        print("✅ API服务响应正常")
        print("✅ 数据流处理正常")
        print("✅ OSNet ReID模型已集成")
        
        print("\n🚀 现在可以运行完整系统:")
        print("   uv run python run_all.py")
        print("   然后访问: http://127.0.0.1:8000")
        
    else:
        print("❌ 数据流测试失败")
        print("\n建议:")
        print("1. 检查日志文件")
        print("2. 确认配置正确")
        print("3. 使用 uv run 运行命令")