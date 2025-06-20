#!/usr/bin/env python3
"""系统看门狗 - 监控各模块健康状态并自动重启失败的模块"""

import asyncio
import time
import signal
import sys
import subprocess
import requests
import psutil
from typing import Dict, List, Optional
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from mall_flow.utils import setup_logging, get_logger


class ModuleWatchdog:
    """模块看门狗"""
    
    def __init__(self):
        setup_logging()
        self.logger = get_logger("watchdog")
        self.processes: Dict[str, subprocess.Popen] = {}
        self.running = True
        self.check_interval = 30  # 30秒检查一次
        
        # 模块配置
        self.modules = {
            "ingest": {
                "command": ["python", "-m", "mall_flow.ingest.cam_ingest"],
                "health_check": self._check_ingest_health,
                "critical": True
            },
            "detect": {
                "command": ["python", "-m", "mall_flow.detect.yolo"],
                "health_check": self._check_detect_health,
                "critical": True
            },
            "track": {
                "command": ["python", "-m", "mall_flow.track.bytetrack"],
                "health_check": self._check_track_health,
                "critical": False
            },
            "api": {
                "command": ["python", "-m", "mall_flow.api.main"],
                "health_check": self._check_api_health,
                "critical": True
            }
        }
    
    def _check_ingest_health(self) -> bool:
        """检查数据采集模块健康状态"""
        try:
            # 检查进程是否存在
            proc = self.processes.get("ingest")
            if not proc or proc.poll() is not None:
                return False
            
            # 检查CPU使用率 (采集模块应该有一定CPU使用)
            process = psutil.Process(proc.pid)
            cpu_percent = process.cpu_percent()
            
            # 采集模块CPU使用率应该在1-50%之间
            if cpu_percent < 0.5 or cpu_percent > 80:
                self.logger.warning(f"采集模块CPU使用率异常: {cpu_percent}%")
                return False
                
            return True
        except Exception as e:
            self.logger.error(f"检查采集模块健康状态失败: {e}")
            return False
    
    def _check_detect_health(self) -> bool:
        """检查检测模块健康状态"""
        try:
            proc = self.processes.get("detect")
            if not proc or proc.poll() is not None:
                return False
            
            # 检查内存使用率 (YOLO模型会占用一定内存)
            process = psutil.Process(proc.pid)
            memory_mb = process.memory_info().rss / 1024 / 1024
            
            # 检测模块内存应该大于100MB
            if memory_mb < 100:
                self.logger.warning(f"检测模块内存使用异常: {memory_mb:.1f}MB")
                return False
                
            return True
        except Exception as e:
            self.logger.error(f"检查检测模块健康状态失败: {e}")
            return False
    
    def _check_track_health(self) -> bool:
        """检查跟踪模块健康状态"""
        try:
            proc = self.processes.get("track")
            if not proc or proc.poll() is not None:
                return False
            return True
        except Exception as e:
            self.logger.error(f"检查跟踪模块健康状态失败: {e}")
            return False
    
    def _check_api_health(self) -> bool:
        """检查API模块健康状态"""
        try:
            proc = self.processes.get("api")
            if not proc or proc.poll() is not None:
                return False
            
            # 检查API端点响应
            response = requests.get("http://localhost:8000/api/status", timeout=5)
            if response.status_code != 200:
                self.logger.warning(f"API健康检查失败: {response.status_code}")
                return False
                
            return True
        except requests.RequestException as e:
            self.logger.warning(f"API健康检查网络错误: {e}")
            return False
        except Exception as e:
            self.logger.error(f"检查API模块健康状态失败: {e}")
            return False
    
    def start_module(self, name: str) -> bool:
        """启动模块"""
        try:
            module_config = self.modules[name]
            
            # 终止已存在的进程
            if name in self.processes:
                self.stop_module(name)
            
            self.logger.info(f"🚀 启动模块: {name}")
            
            # 启动新进程
            process = subprocess.Popen(
                module_config["command"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )
            
            self.processes[name] = process
            self.logger.info(f"✅ 模块 {name} 已启动 (PID: {process.pid})")
            
            # 等待启动
            time.sleep(3)
            
            # 检查是否成功启动
            if process.poll() is None:
                return True
            else:
                self.logger.error(f"❌ 模块 {name} 启动后立即退出")
                return False
                
        except Exception as e:
            self.logger.error(f"❌ 启动模块 {name} 失败: {e}")
            return False
    
    def stop_module(self, name: str):
        """停止模块"""
        if name in self.processes:
            try:
                process = self.processes[name]
                self.logger.info(f"🛑 停止模块: {name}")
                
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                
                del self.processes[name]
                self.logger.info(f"✅ 模块 {name} 已停止")
                
            except Exception as e:
                self.logger.error(f"停止模块 {name} 失败: {e}")
    
    def check_all_modules(self):
        """检查所有模块健康状态"""
        unhealthy_modules = []
        
        for name, config in self.modules.items():
            try:
                is_healthy = config["health_check"]()
                
                if not is_healthy:
                    unhealthy_modules.append(name)
                    self.logger.warning(f"⚠️ 模块 {name} 健康检查失败")
                else:
                    self.logger.debug(f"✅ 模块 {name} 健康状态良好")
                    
            except Exception as e:
                self.logger.error(f"检查模块 {name} 时出错: {e}")
                unhealthy_modules.append(name)
        
        return unhealthy_modules
    
    def restart_module(self, name: str):
        """重启模块"""
        self.logger.warning(f"🔄 重启模块: {name}")
        
        # 停止模块
        self.stop_module(name)
        time.sleep(2)
        
        # 重新启动
        success = self.start_module(name)
        
        if success:
            self.logger.info(f"✅ 模块 {name} 重启成功")
        else:
            self.logger.error(f"❌ 模块 {name} 重启失败")
            
            # 如果是关键模块重启失败，发出警告
            if self.modules[name]["critical"]:
                self.logger.critical(f"🚨 关键模块 {name} 重启失败，系统可能无法正常工作")
    
    async def monitor_loop(self):
        """监控循环"""
        self.logger.info("🔍 看门狗监控开始")
        
        while self.running:
            try:
                # 检查所有模块
                unhealthy_modules = self.check_all_modules()
                
                # 重启不健康的模块
                for module_name in unhealthy_modules:
                    self.restart_module(module_name)
                
                # 等待下次检查
                await asyncio.sleep(self.check_interval)
                
            except Exception as e:
                self.logger.error(f"监控循环出错: {e}")
                await asyncio.sleep(5)
    
    def start_all_modules(self):
        """启动所有模块"""
        self.logger.info("🎬 启动所有模块")
        
        # 按依赖顺序启动
        startup_order = ["ingest", "detect", "track", "api"]
        
        for name in startup_order:
            success = self.start_module(name)
            if not success and self.modules[name]["critical"]:
                self.logger.critical(f"🚨 关键模块 {name} 启动失败，退出")
                return False
            
            # 模块间启动延迟
            time.sleep(3)
        
        return True
    
    def stop_all_modules(self):
        """停止所有模块"""
        self.logger.info("🛑 停止所有模块")
        
        for name in list(self.processes.keys()):
            self.stop_module(name)
    
    async def run(self):
        """运行看门狗"""
        try:
            # 启动所有模块
            if not self.start_all_modules():
                return
            
            self.logger.info("🎉 所有模块启动完成，开始监控")
            
            # 开始监控
            await self.monitor_loop()
            
        except KeyboardInterrupt:
            self.logger.info("🛑 收到停止信号")
        except Exception as e:
            self.logger.error(f"看门狗运行出错: {e}")
        finally:
            self.running = False
            self.stop_all_modules()


def signal_handler(signum, frame):
    """信号处理器"""
    print("\n🛑 收到停止信号，正在关闭看门狗...")
    sys.exit(0)


async def main():
    """主函数"""
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # 启动看门狗
    watchdog = ModuleWatchdog()
    await watchdog.run()


if __name__ == "__main__":
    asyncio.run(main())