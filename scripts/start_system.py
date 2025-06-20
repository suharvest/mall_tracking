#!/usr/bin/env python3
"""
Mall Flow 系统启动脚本 - 一键启动所有模块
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

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from mall_flow.utils import setup_logging, get_logger


class SystemManager:
    """系统管理器"""
    
    def __init__(self):
        setup_logging()
        self.logger = get_logger("system_manager")
        self.processes: Dict[str, subprocess.Popen] = {}
        self.running = True
        
    def start_module(self, module_name: str, command: List[str]) -> bool:
        """启动单个模块"""
        try:
            self.logger.info(f"🚀 启动模块: {module_name}")
            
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
            time.sleep(3)
            
            # 检查进程是否还在运行
            if process.poll() is None:
                self.logger.info(f"✅ 模块 {module_name} 启动成功")
                return True
            else:
                self.logger.error(f"❌ 模块 {module_name} 启动失败")
                return False
                
        except Exception as e:
            self.logger.error(f"❌ 启动模块 {module_name} 时出错: {e}")
            return False
    
    def _monitor_logs(self, module_name: str, process: subprocess.Popen):
        """监控模块日志输出"""
        while self.running and process.poll() is None:
            try:
                line = process.stdout.readline()
                if line:
                    # 简化日志输出，只显示重要信息
                    if any(keyword in line for keyword in ['ERROR', 'WARNING', '启动', '统计', '健康检查']):
                        self.logger.info(f"[{module_name}] {line.strip()}")
            except:
                break
    
    def stop_all(self):
        """停止所有模块"""
        self.logger.info("🛑 停止所有模块...")
        self.running = False
        
        for module_name, process in self.processes.items():
            try:
                self.logger.info(f"停止模块: {module_name}")
                process.terminate()
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
            except Exception as e:
                self.logger.error(f"停止模块 {module_name} 时出错: {e}")
        
        self.processes.clear()
        self.logger.info("✅ 所有模块已停止")
    
    def check_health(self) -> bool:
        """检查系统健康状态"""
        import requests
        try:
            response = requests.get("http://localhost:8000/health", timeout=5)
            if response.status_code == 200:
                self.logger.info("✅ 系统健康检查通过")
                return True
        except:
            pass
        return False
    
    def run(self):
        """运行系统"""
        try:
            self.logger.info("🎬 开始启动 Mall Flow 系统")
            self.logger.info("=" * 60)
            
            # 启动模块序列 (使用uv运行以确保虚拟环境)
            modules = [
                ("ingest", ["uv", "run", "python", "-m", "mall_flow.ingest.cam_ingest"]),
                ("detect", ["uv", "run", "python", "-m", "mall_flow.detect.yolo"]),
                ("track", ["uv", "run", "python", "-m", "mall_flow.track.bytetrack"]),
                ("api", ["uv", "run", "python", "-m", "mall_flow.api.main"]),
            ]
            
            # 按顺序启动模块
            for module_name, command in modules:
                if not self.start_module(module_name, command):
                    self.logger.error(f"❌ 模块 {module_name} 启动失败，停止启动流程")
                    self.stop_all()
                    return False
            
            self.logger.info("")
            self.logger.info("🎉 所有模块启动完成！")
            self.logger.info("")
            self.logger.info("📱 访问网页界面: http://localhost:8000")
            self.logger.info("📊 API文档: http://localhost:8000/docs")
            self.logger.info("")
            self.logger.info("按 Ctrl+C 停止系统")
            self.logger.info("=" * 60)
            
            # 等待健康检查
            time.sleep(5)
            if self.check_health():
                self.logger.info("🏥 系统运行正常")
            
            # 保持运行
            while self.running:
                time.sleep(1)
                
        except KeyboardInterrupt:
            self.logger.info("🛑 收到停止信号")
        except Exception as e:
            self.logger.error(f"❌ 系统运行出错: {e}")
        finally:
            self.stop_all()


def signal_handler(signum, frame):
    """信号处理器"""
    print("\n🛑 收到停止信号，正在关闭系统...")
    sys.exit(0)


if __name__ == "__main__":
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # 启动系统
    manager = SystemManager()
    manager.run()