#!/usr/bin/env python3
"""系统看门狗 - 监控各模块健康状态并自动重启失败的模块"""

import asyncio
import time
import signal
import sys
import subprocess
import requests
import psutil
import os
import threading
import argparse
from typing import Dict, List, Optional, Any
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from mall_flow.utils import setup_logging, get_logger


class ModuleWatchdog:
    """模块看门狗"""
    
    def __init__(self, log_children: bool = True):
        setup_logging()
        self.logger = get_logger("watchdog")
        self.processes: Dict[str, subprocess.Popen] = {}
        self.running = True
        self.check_interval = 30  # 30秒检查一次
        self.log_children = log_children
        if not self.log_children:
            self.logger.info("子模块的实时日志输出已被禁用。")
        
        # 模块配置
        self.modules_config: Dict[str, Dict[str, Any]] = {
            "zmq_proxy": {
                "module_path": "mall_flow.comm.zmq_proxy",
                "extra_env": None,
                "health_check": self._check_zmq_proxy_health,
                "critical": True,
                "start_order": 0,
            },
            "ingest": {
                "module_path": "mall_flow.ingest.cam_ingest",
                "extra_env": None,
                "health_check": self._check_ingest_health,
                "critical": True,
                "start_order": 1,
            },
            "detect": {
                "module_path": "mall_flow.detect.yolo",
                "extra_env": None,
                "health_check": self._check_detect_health,
                "critical": True,
                "start_order": 1,
            },
            "reid": {
                "module_path": "mall_flow.reid.service",
                "extra_env": {"KMP_DUPLICATE_LIB_OK": "TRUE"},
                "health_check": self._check_reid_health,
                "critical": True,
                "start_order": 2,
            },
            "project": {
                "module_path": "mall_flow.calib.project",
                "extra_env": None,
                "health_check": self._check_project_health,
                "critical": True,
                "start_order": 3,
            },
            "fusion": {
                "module_path": "mall_flow.fusion.service",
                "extra_env": None,
                "health_check": self._check_generic_health("fusion"),
                "critical": True,
                "start_order": 4,
            },
            "api": {
                "command": [
                    sys.executable, "-m", "uvicorn",
                    "mall_flow.api.main:app",
                    "--host", "127.0.0.1",
                    "--port", "8000"
                ],
                "health_check": self._check_api_health,
                "critical": True,
                "start_order": 5,
            }
        }
    
    def _check_process_health(self, name: str) -> bool:
        """基本健康检查：检查进程是否存在"""
        proc = self.processes.get(name)
        if not proc or proc.poll() is not None:
            self.logger.warning(f"模块 {name} 进程不存在或已退出。")
            return False
        return True

    def _check_zmq_proxy_health(self) -> bool:
        """检查ZMQ代理健康状态"""
        if not self._check_process_health("zmq_proxy"):
            return False
        try:
            # 在macOS等系统上，检查进程是否持有文件句柄可能不可靠。
            # 因此，我们简化为只检查进程是否存活以及IPC文件是否存在。
            frontend_socket_path = Path("/tmp/mall_frontend.zmq")
            backend_socket_path = Path("/tmp/mall_backend.zmq")
            
            if not frontend_socket_path.exists() or not backend_socket_path.exists():
                self.logger.warning(f"ZMQ代理IPC socket文件不存在。 Front: {frontend_socket_path.exists()}, Back: {backend_socket_path.exists()}")
                return False

            return True
        except Exception as e:
            self.logger.error(f"检查ZMQ代理健康时出错: {e}")
            return False

    def _check_ingest_health(self) -> bool:
        """检查数据采集模块健康状态"""
        if not self._check_process_health("ingest"):
            return False
        try:
            process = psutil.Process(self.processes["ingest"].pid)
            cpu_percent = process.cpu_percent(interval=0.1)
            # 采集模块CPU使用率应该在0.5-80%之间
            if not (0.5 < cpu_percent < 80):
                self.logger.warning(f"采集模块CPU使用率异常: {cpu_percent}%")
                # return False # 暂时不因为CPU波动判断为不健康
            return True
        except psutil.NoSuchProcess:
            return False
        except Exception as e:
            self.logger.error(f"检查采集模块健康状态失败: {e}")
            return False

    def _check_detect_health(self) -> bool:
        """检查检测模块健康状态"""
        if not self._check_process_health("detect"):
            return False
        try:
            process = psutil.Process(self.processes["detect"].pid)
            memory_mb = process.memory_info().rss / 1024 / 1024
            # YOLOv8n模型大约需要400-600MB
            if memory_mb < 200:
                self.logger.warning(f"检测模块内存使用异常: {memory_mb:.1f}MB")
                return False
            return True
        except psutil.NoSuchProcess:
            return False
        except Exception as e:
            self.logger.error(f"检查检测模块健康状态失败: {e}")
            return False

    def _check_reid_health(self) -> bool:
        """检查ReID模块健康状态"""
        if not self._check_process_health("reid"):
            return False
        try:
            process = psutil.Process(self.processes["reid"].pid)
            memory_mb = process.memory_info().rss / 1024 / 1024
            if memory_mb < 200: # ReID模型同样需要一定显存/内存
                self.logger.warning(f"ReID模块内存使用异常: {memory_mb:.1f}MB")
                return False
            return True
        except psutil.NoSuchProcess:
            return False
        except Exception as e:
            self.logger.error(f"检查ReID模块健康时出错: {e}")
            return False

    def _check_project_health(self) -> bool:
        """检查投影模块健康状态"""
        return self._check_process_health("project")

    def _check_api_health(self) -> bool:
        """检查API模块健康状态"""
        if not self._check_process_health("api"):
            return False
        try:
            # 检查API端点响应
            response = requests.get("http://127.0.0.1:8000/", timeout=5)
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

    def _check_generic_health(self, name: str) -> bool:
        """通用健康检查，仅检查进程是否存活"""
        return self._check_process_health(name)

    def _monitor_output(self, name: str, process: subprocess.Popen):
        """监控并记录模块的输出"""
        def log_stream(stream, level):
            for line in iter(stream.readline, ''):
                if self.running:
                    level(f"[{name}] {line.strip()}")
            stream.close()

        stdout_thread = threading.Thread(target=log_stream, args=(process.stdout, self.logger.info), daemon=True)
        stderr_thread = threading.Thread(target=log_stream, args=(process.stderr, self.logger.warning), daemon=True)
        stdout_thread.start()
        stderr_thread.start()
        stdout_thread.join()
        stderr_thread.join()

    def start_module(self, name: str) -> bool:
        """启动模块"""
        if name in self.processes and self.processes[name].poll() is None:
            self.logger.info(f"模块 {name} 已在运行。")
            return True

        try:
            config = self.modules_config[name]
            
            if "module_path" in config:
                cmd = [sys.executable, "-m", config["module_path"]]
            else:
                cmd = config["command"]
            
            env = os.environ.copy()
            if config.get("extra_env"):
                env.update(config["extra_env"])
            
            self.logger.info(f"🚀 启动模块: {name} (命令: {' '.join(cmd)})")
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=env
            )
            self.processes[name] = process
            if self.log_children:
                threading.Thread(target=self._monitor_output, args=(name, process), daemon=True).start()
            self.logger.info(f"✅ 模块 {name} 已启动 (PID: {process.pid})")
            
            time.sleep(3)  # 等待模块初始化
            
            if process.poll() is None:
                return True
            else:
                self.logger.error(f"❌ 模块 {name} 启动后立即退出，返回码: {process.returncode}")
                return False
                
        except Exception as e:
            self.logger.error(f"❌ 启动模块 {name} 失败: {e}")
            return False

    def stop_module(self, name: str):
        """停止模块"""
        process = self.processes.pop(name, None)
        if process and process.poll() is None:
            self.logger.info(f"🛑 正在停止模块: {name} (PID: {process.pid})")
            try:
                process.terminate()
                process.wait(timeout=5)
                self.logger.info(f"✅ 模块 {name} 已停止。")
            except subprocess.TimeoutExpired:
                self.logger.warning(f"模块 {name} 未在5秒内响应，强制终止。")
                process.kill()
                process.wait()
            except Exception as e:
                self.logger.error(f"停止模块 {name} 时出错: {e}")

    def restart_module(self, name: str):
        """重启模块"""
        self.logger.warning(f"🔄 正在重启模块: {name}")
        self.stop_module(name)
        time.sleep(2)
        
        success = self.start_module(name)
        if success:
            self.logger.info(f"✅ 模块 {name} 重启成功")
        else:
            self.logger.error(f"❌ 模块 {name} 重启失败")
            if self.modules_config[name]["critical"]:
                self.logger.critical(f"🚨 关键模块 {name} 重启失败，系统可能无法正常工作！")

    async def monitor_loop(self):
        """监控循环"""
        self.logger.info("🔍 看门狗监控已开始...")
        while self.running:
            try:
                unhealthy_modules = []
                for name, config in self.modules_config.items():
                    if not config["health_check"]():
                        self.logger.warning(f"⚠️ 模块 {name} 健康检查失败。")
                        unhealthy_modules.append(name)
                    else:
                        self.logger.debug(f"✅ 模块 {name} 健康状态良好。")
                
                for module_name in unhealthy_modules:
                    self.restart_module(module_name)
                
                await asyncio.sleep(self.check_interval)
            except asyncio.CancelledError:
                self.logger.info("监控循环已取消。")
                break
            except Exception as e:
                self.logger.error(f"监控循环中发生错误: {e}", exc_info=True)
                await asyncio.sleep(5)

    def start_all_modules(self) -> bool:
        """按顺序和并行组启动所有模块"""
        self.logger.info("🎬 开始启动所有受监控的模块...")
        
        grouped_startup: Dict[int, List[str]] = {}
        for name, config in self.modules_config.items():
            order = config['start_order']
            if order not in grouped_startup:
                grouped_startup[order] = []
            grouped_startup[order].append(name)

        for order in sorted(grouped_startup.keys()):
            modules_to_start = grouped_startup[order]
            self.logger.info(f"--- 启动组 {order}: {', '.join(modules_to_start)} ---")
            
            threads = []
            results: Dict[str, bool] = {}

            def start_task(module_name):
                results[module_name] = self.start_module(module_name)

            for module_name in modules_to_start:
                thread = threading.Thread(target=start_task, args=(module_name,))
                threads.append(thread)
                thread.start()
            
            for thread in threads:
                thread.join()

            for name, success in results.items():
                if not success and self.modules_config[name]['critical']:
                    self.logger.critical(f"🚨 关键模块 {name} 启动失败，系统无法继续启动。")
                    return False
            
            if order < max(grouped_startup.keys()):
                 time.sleep(3) # 在启动组之间稍作等待
        
        return True

    def stop_all_modules(self):
        """停止所有模块"""
        self.logger.info("🛑 正在停止所有模块...")
        # 逆序停止
        for name in reversed(list(self.processes.keys())):
            self.stop_module(name)
        self.logger.info("✅ 所有模块已停止。")

    async def run(self):
        """运行看门狗"""
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, self.signal_handler, sig, None)
        
        try:
            if not self.start_all_modules():
                self.logger.critical("系统启动失败，即将退出。")
                return

            self.logger.info("🎉 所有模块启动完成，进入持续监控模式。")
            await self.monitor_loop()
            
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self.logger.error(f"看门狗主程序发生严重错误: {e}", exc_info=True)
        finally:
            self.running = False
            self.stop_all_modules()
            self.logger.info("看门狗已关闭。")

    def signal_handler(self, signum, frame):
        """处理SIGINT和SIGTERM信号"""
        self.logger.warning(f"收到信号 {signal.Signals(signum).name}，开始优雅关闭...")
        self.running = False
        
        # 停止监控循环
        for task in asyncio.all_tasks():
            if task is not asyncio.current_task():
                task.cancel()
        
        # 停止所有子进程
        self.stop_all_modules()
        # 允许当前事件循环完成
        loop = asyncio.get_running_loop()
        loop.call_soon_threadsafe(loop.stop)

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="系统看门狗 - 监控并维护 Mall Flow 系统模块。")
    parser.add_argument(
        "--no-logs",
        action="store_true",
        help="禁用子模块的实时日志输出到看门狗控制台。"
    )
    args = parser.parse_args()

    watchdog = ModuleWatchdog(log_children=not args.no_logs)
    try:
        asyncio.run(watchdog.run())
    except KeyboardInterrupt:
        pass # 信号处理器会处理

if __name__ == "__main__":
    main()