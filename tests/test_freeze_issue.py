#!/usr/bin/env python3
"""测试前端冻结问题的脚本"""

import time
import requests
import subprocess
import signal
import sys
import os

def test_frontend_freeze():
    """测试前端在20秒内冻结的问题"""
    
    print("🔍 诊断前端冻结问题...")
    print("=" * 60)
    
    # 1. 启动系统
    print("\n1. 启动系统...")
    process = subprocess.Popen(
        [sys.executable, "run_all.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1
    )
    
    # 等待系统启动
    print("   等待系统启动...")
    time.sleep(10)
    
    # 2. 检查API状态
    print("\n2. 检查API状态...")
    try:
        response = requests.get("http://127.0.0.1:8000/healthz", timeout=5)
        print(f"   健康检查: {response.status_code}")
        print(f"   响应: {response.json()}")
    except Exception as e:
        print(f"   ❌ API检查失败: {e}")
    
    # 3. 监控API请求频率
    print("\n3. 监控API请求频率 (20秒)...")
    start_time = time.time()
    request_counts = {
        "/api/stats": 0,
        "/api/cameras/*/frame": 0,
        "other": 0
    }
    
    # 监控20秒
    while time.time() - start_time < 20:
        # 检查进程是否还在运行
        if process.poll() is not None:
            print(f"\n❌ 进程意外退出! 返回码: {process.returncode}")
            # 读取输出
            stdout, stderr = process.communicate()
            print("\n标准输出:")
            print(stdout[-1000:] if len(stdout) > 1000 else stdout)
            print("\n标准错误:")
            print(stderr[-1000:] if len(stderr) > 1000 else stderr)
            break
        
        # 检查日志输出
        try:
            line = process.stdout.readline()
            if line:
                # 统计API请求
                if "/api/stats" in line:
                    request_counts["/api/stats"] += 1
                elif "/api/cameras/" in line and "/frame" in line:
                    request_counts["/api/cameras/*/frame"] += 1
                elif "GET /api/" in line:
                    request_counts["other"] += 1
                    
                # 检查错误
                if "error" in line.lower() or "exception" in line.lower():
                    print(f"\n⚠️  错误: {line.strip()}")
        except:
            pass
        
        time.sleep(0.1)
    
    # 4. 显示统计
    elapsed = time.time() - start_time
    print(f"\n4. 统计结果 (运行 {elapsed:.1f} 秒):")
    print(f"   /api/stats 请求: {request_counts['/api/stats']} ({request_counts['/api/stats']/elapsed:.1f} 次/秒)")
    print(f"   摄像头帧请求: {request_counts['/api/cameras/*/frame']} ({request_counts['/api/cameras/*/frame']/elapsed:.1f} 次/秒)")
    print(f"   其他API请求: {request_counts['other']}")
    
    # 5. 检查内存使用
    print("\n5. 检查系统资源...")
    try:
        import psutil
        process_info = psutil.Process(process.pid)
        print(f"   CPU使用率: {process_info.cpu_percent()}%")
        print(f"   内存使用: {process_info.memory_info().rss / 1024 / 1024:.1f} MB")
    except:
        print("   无法获取进程信息")
    
    # 6. 终止进程
    print("\n6. 停止系统...")
    process.terminate()
    process.wait()
    
    print("\n诊断完成!")
    print("=" * 60)
    
    # 分析结果
    if request_counts['/api/stats'] / elapsed > 10:
        print("\n⚠️  问题: /api/stats 请求频率过高!")
        print("   建议: 检查前端JavaScript中的updateSystemStats()函数")
    
    if request_counts['/api/cameras/*/frame'] / elapsed > 50:
        print("\n⚠️  问题: 摄像头帧请求频率过高!")
        print("   建议: 降低视频更新频率或限制并发请求")

if __name__ == "__main__":
    test_frontend_freeze()