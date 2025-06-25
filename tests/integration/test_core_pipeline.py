#!/usr/bin/env python3
"""
简化版Mall Flow测试脚本 - 验证核心流程
"""

import asyncio
import time
import signal
import sys
import subprocess
import threading
from pathlib import Path
from typing import List, Dict, Any
import logging

# 动态获取项目根目录
project_root = str(Path(__file__).parent.parent.parent)
sys.path.insert(0, project_root)

from mall_flow.utils import setup_logging, get_logger, config_manager


class CoreTestManager:
    """核心测试管理器"""
    
    def __init__(self):
        self.logger = get_logger("core_test")
        self.processes: Dict[str, subprocess.Popen] = {}
        
    def start_module(self, module_name: str, command: List[str]) -> bool:
        """启动单个模块"""
        try:
            self.logger.info(f"启动模块: {module_name}")
            
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True
            )
            
            self.processes[module_name] = process
            
            # 启动日志监控线程
            log_thread = threading.Thread(
                target=self._monitor_logs,
                args=(module_name, process),
                daemon=True
            )
            log_thread.start()
            
            # 等待模块启动
            time.sleep(3.0)
            
            if process.poll() is None:
                self.logger.info(f"✅ 模块 {module_name} 启动成功")
                return True
            else:
                self.logger.error(f"❌ 模块 {module_name} 启动失败")
                return False
                
        except Exception as e:
            self.logger.error(f"启动模块 {module_name} 异常: {e}")
            return False
    
    def _monitor_logs(self, module_name: str, process: subprocess.Popen) -> None:
        """监控模块日志输出"""
        while process.poll() is None:
            try:
                if process.stdout:
                    line = process.stdout.readline()
                    if line:
                        # 过滤重要日志
                        line = line.strip()
                        if any(keyword in line.lower() for keyword in [
                            'error', 'failed', '失败', '错误', 'exception', 
                            'started', '启动', 'complete', '完成', 'warning'
                        ]):
                            self.logger.info(f"[{module_name}] {line}")
                            
            except Exception as e:
                self.logger.error(f"读取 {module_name} 日志失败: {e}")
                break
    
    def stop_all(self) -> None:
        """停止所有模块"""
        self.logger.info("停止所有模块")
        
        for module_name, process in self.processes.items():
            try:
                self.logger.info(f"停止模块: {module_name}")
                process.terminate()
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.logger.warning(f"强制终止模块: {module_name}")
                process.kill()
            except Exception as e:
                self.logger.error(f"停止模块 {module_name} 失败: {e}")
        
        self.processes.clear()
    
    def check_health(self) -> Dict[str, bool]:
        """检查所有模块健康状态"""
        health = {}
        for module_name, process in self.processes.items():
            health[module_name] = process.poll() is None
        return health


def test_api_health():
    """测试API健康状态"""
    try:
        import urllib.request
        import json
        
        env_config = config_manager.env_config
        api_port = env_config["api_port"]
        
        url = f"http://localhost:{api_port}/healthz"
        
        # 创建请求，设置超时
        req = urllib.request.Request(url)
        
        with urllib.request.urlopen(req, timeout=5) as response:
            if response.status == 200:
                data = json.loads(response.read().decode())
                print(f"✅ API健康检查: {data}")
                return True
            else:
                print(f"❌ API健康检查失败: HTTP {response.status}")
                return False
    
    except Exception as e:
        print(f"❌ API健康检查异常: {e}")
        return False


async def main():
    """主测试函数"""
    # 设置日志
    setup_logging("INFO")
    logger = get_logger("core_test")
    
    print("🚀 开始Mall Flow核心流程测试")
    print("=" * 50)
    
    # 创建管理器
    manager = CoreTestManager()
    
    # 设置信号处理
    def signal_handler(signum, frame):
        print("\n收到停止信号，正在清理...")
        manager.stop_all()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        # 1. 验证视频文件
        print("\n📋 步骤1: 验证视频文件")
        camera_config = config_manager.camera_config
        cameras = camera_config.get("cameras", {})
        
        for camera_id, config in cameras.items():
            video_path = config["url"]
            if Path(video_path).exists():
                print(f"✅ {camera_id}: {video_path}")
            else:
                print(f"❌ {camera_id}: 文件不存在 - {video_path}")
                return 1
        
        # 2. 启动核心模块
        print("\n🔧 步骤2: 启动核心模块")
        
        # 核心处理流程
        core_modules = [
            ("ingest", [sys.executable, "-m", "mall_flow.ingest.cam_ingest"]),
            ("detect", [sys.executable, "-m", "mall_flow.detect.yolo"]), 
            # Track功能已合并到detect模块，不再需要单独启动
            ("api", [sys.executable, "-m", "mall_flow.api.main"]),
        ]
        
        # 逐个启动模块
        for module_name, command in core_modules:
            if not manager.start_module(module_name, command):
                print(f"❌ 启动模块 {module_name} 失败")
                return 1
        
        # 3. 等待系统稳定
        print("\n⏱️  步骤3: 等待系统稳定")
        print("等待10秒让系统稳定...")
        await asyncio.sleep(10)
        
        # 4. 健康检查
        print("\n🏥 步骤4: 健康检查")
        
        # 检查进程状态
        health = manager.check_health()
        all_healthy = all(health.values())
        
        for module, status in health.items():
            status_icon = "✅" if status else "❌"
            print(f"{status_icon} {module}: {'运行中' if status else '已停止'}")
        
        if not all_healthy:
            print("❌ 部分模块运行异常")
            return 1
        
        # 检查API
        api_ok = test_api_health()
        if not api_ok:
            print("❌ API服务异常")
            return 1
        
        # 5. 运行测试
        print("\n🧪 步骤5: 运行功能测试")
        
        test_duration = 30  # 测试30秒
        print(f"运行测试 {test_duration} 秒，观察系统工作状态...")
        
        for i in range(test_duration):
            await asyncio.sleep(1)
            
            # 每10秒检查一次
            if i > 0 and i % 10 == 0:
                health = manager.check_health()
                failed_modules = [name for name, status in health.items() if not status]
                
                if failed_modules:
                    print(f"❌ 模块故障: {failed_modules}")
                    return 1
                else:
                    print(f"✅ 健康检查通过 ({i}/{test_duration}s)")
        
        # 6. 最终状态检查
        print("\n📊 步骤6: 最终状态检查")
        
        # 再次检查API
        final_api_check = test_api_health()
        
        # 检查所有进程
        final_health = manager.check_health()
        
        print("\n" + "=" * 50)
        print("🎉 测试完成！")
        print("=" * 50)
        
        print("\n📈 最终状态:")
        for module, status in final_health.items():
            status_icon = "✅" if status else "❌" 
            print(f"  {status_icon} {module}")
        
        if final_api_check:
            print("  ✅ API服务")
        else:
            print("  ❌ API服务")
        
        all_ok = all(final_health.values()) and final_api_check
        
        if all_ok:
            print("\n🎊 所有测试通过！系统运行正常！")
            return 0
        else:
            print("\n💥 部分测试失败，请检查日志")
            return 1
        
    except Exception as e:
        logger.error(f"测试异常: {e}")
        print(f"\n💥 测试异常: {e}")
        return 1
    
    finally:
        print("\n🧹 清理资源...")
        manager.stop_all()
        print("清理完成")


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    print(f"\n退出代码: {exit_code}")
    sys.exit(exit_code)
