#!/usr/bin/env python3
"""快速系统启动测试"""

import subprocess
import time
import signal
import sys
import os
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

def test_system_startup():
    """测试系统启动"""
    processes = {}
    
    try:
        print("🚀 开始系统启动测试...")
        
        # 1. 启动ZMQ代理
        print("1. 启动ZMQ代理...")
        processes['proxy'] = subprocess.Popen([
            sys.executable, '-m', 'mall_flow.comm.zmq_proxy'
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        time.sleep(2)
        
        if processes['proxy'].poll() is None:
            print("✅ ZMQ代理启动成功")
        else:
            print("❌ ZMQ代理启动失败")
            return False
        
        # 2. 启动数据采集
        print("2. 启动数据采集...")
        processes['ingest'] = subprocess.Popen([
            sys.executable, '-m', 'mall_flow.ingest.cam_ingest'
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        time.sleep(3)
        
        if processes['ingest'].poll() is None:
            print("✅ 数据采集启动成功")
        else:
            print("❌ 数据采集启动失败")
            stdout, stderr = processes['ingest'].communicate()
            print(f"错误: {stderr.decode()[:200]}")
        
        # 3. 启动检测模块
        print("3. 启动检测模块...")
        processes['detect'] = subprocess.Popen([
            sys.executable, '-m', 'mall_flow.detect.yolo'
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        time.sleep(3)
        
        if processes['detect'].poll() is None:
            print("✅ 检测模块启动成功")
        else:
            print("❌ 检测模块启动失败")
            stdout, stderr = processes['detect'].communicate()
            print(f"错误: {stderr.decode()[:200]}")
        
        # 4. 启动ReID服务
        print("4. 启动ReID服务...")
        env = os.environ.copy()
        env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        processes['reid'] = subprocess.Popen([
            sys.executable, '-m', 'mall_flow.reid.service'
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        time.sleep(5)  # ReID需要更长时间加载模型
        
        if processes['reid'].poll() is None:
            print("✅ ReID服务启动成功")
        else:
            print("❌ ReID服务启动失败")
            stdout, stderr = processes['reid'].communicate()
            print(f"错误: {stderr.decode()[:300]}")
        
        # 5. 启动API服务
        print("5. 启动API服务...")
        processes['api'] = subprocess.Popen([
            sys.executable, '-m', 'mall_flow.api.main'
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        time.sleep(3)
        
        if processes['api'].poll() is None:
            print("✅ API服务启动成功")
        else:
            print("❌ API服务启动失败")
            stdout, stderr = processes['api'].communicate()
            print(f"错误: {stderr.decode()[:200]}")
        
        # 统计启动结果
        running_count = sum(1 for p in processes.values() if p.poll() is None)
        total_count = len(processes)
        
        print(f"\n📊 启动结果: {running_count}/{total_count} 个服务正在运行")
        
        if running_count >= 3:  # 至少3个核心服务运行
            print("✅ 系统基本启动成功")
            
            # 测试API访问
            print("6. 测试API访问...")
            time.sleep(2)
            try:
                import requests
                response = requests.get("http://127.0.0.1:8000/healthz", timeout=5)
                if response.status_code == 200:
                    print("✅ API访问成功")
                else:
                    print(f"⚠️ API响应异常: {response.status_code}")
            except Exception as e:
                print(f"⚠️ API访问失败: {e}")
            
            success = True
        else:
            print("❌ 系统启动失败")
            success = False
        
        print("\n⏰ 让系统运行10秒以观察数据流...")
        time.sleep(10)
        
        return success
        
    except KeyboardInterrupt:
        print("\n⏹️ 用户中断测试")
        return False
    except Exception as e:
        print(f"❌ 测试异常: {e}")
        return False
    finally:
        # 清理所有进程
        print("\n🛑 清理进程...")
        for name, proc in processes.items():
            if proc.poll() is None:
                print(f"  停止 {name}...")
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        
        print("✅ 清理完成")

if __name__ == "__main__":
    success = test_system_startup()
    
    print("\n" + "="*50)
    if success:
        print("🎉 系统启动测试成功!")
        print("\n下一步建议:")
        print("1. 运行: uv run python run_all.py")
        print("2. 访问: http://127.0.0.1:8000")
        print("3. 观察前端数据更新")
    else:
        print("❌ 系统启动测试失败")
        print("\n建议检查:")
        print("1. 使用 uv run 执行命令")
        print("2. 检查日志文件")
        print("3. 确认配置文件正确")