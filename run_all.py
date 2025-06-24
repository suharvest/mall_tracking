#!/usr/bin/env python3
"""一体化启动脚本 - 启动所有模块并显示可视化界面"""

import threading
import time
import signal
import sys
import subprocess
import os
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from mall_flow.utils import setup_logging, get_logger

# 定义所有需要启动的模块
# 格式: (名称, 模块路径, 额外的环境变量)
# **注意**: zmq_proxy 必须是第一个!
ALL_MODULES: List[Tuple[str, str, Optional[Dict[str, str]]]] = [
    ("zmq_proxy", "mall_flow.comm.zmq_proxy", None),
    ("ingest", "mall_flow.ingest.cam_ingest", None),
    ("detect", "mall_flow.detect.yolo", None),
    ("reid", "mall_flow.reid.service", {"KMP_DUPLICATE_LIB_OK": "TRUE"}),
    ("projection", "mall_flow.calib.project", None),
    ("fusion", "mall_flow.fusion.service", None),
]


class AllInOneManager:
    """一体化管理器"""

    def __init__(self, log_modules: Optional[List[str]] = None):
        setup_logging()
        self.logger = get_logger("run_all")
        self.processes: Dict[str, subprocess.Popen] = {}
        self.running = True
        self.log_modules = log_modules

    def start_module(self, name: str, module_path: str, extra_env: Optional[Dict[str, str]] = None) -> subprocess.Popen:
        """启动一个模块并返回其进程对象"""
        self.logger.info(f"🚀 启动模块: {name}")
        try:
            cmd = [sys.executable, "-m", module_path]
            
            # 为子进程设置环境变量
            env = os.environ.copy()
            if extra_env:
                env.update(extra_env)

            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=env
            )
            self.logger.info(f"✅ 模块 {name} 已启动 (PID: {process.pid})")
            
            # 为每个进程的输出创建一个监控线程
            threading.Thread(target=self._monitor_output, args=(name, process), daemon=True).start()
            

            # 增加一个快速检查，确保进程在启动后没有立刻崩溃
            time.sleep(0.5)
            if process.poll() is not None:
                self.logger.error(f"❌ 模块 {name} 在启动后立即退出！返回码: {process.returncode}")
                # 尝试读取并打印残余的错误信息
                stdout, stderr = process.communicate()
                if stderr:
                    self.logger.error(f"  - Stderr: {stderr.strip()}")
                if stdout:
                    self.logger.error(f"  - Stdout: {stdout.strip()}")
                raise RuntimeError(f"模块 {name} 启动失败")

            return process
        except Exception as e:
            self.logger.error(f"❌ 启动模块 {name} 失败: {e}")
            raise

    def _monitor_output(self, name: str, process: subprocess.Popen):
        """监控并记录模块的输出"""
        
        def log_pipe(pipe, log_func):
            for line in iter(pipe.readline, ''):
                if self.running and (self.log_modules is None or name in self.log_modules):
                    log_func(f"[{name}] {line.strip()}")

        # 监控 stdout
        stdout_thread = threading.Thread(target=log_pipe, args=(process.stdout, self.logger.info), daemon=True)
        stdout_thread.start()
        
        # 监控 stderr
        stderr_thread = threading.Thread(target=log_pipe, args=(process.stderr, self.logger.warning), daemon=True)
        stderr_thread.start()

    def start_web_server(self):
        """在后台启动Uvicorn Web服务器"""
        self.logger.info("🌐 启动Web服务器...")
        try:
            # 使用与api/main.py中相同的uvicorn配置
            cmd = [
                sys.executable, "-m", "uvicorn",
                "mall_flow.api.main:app",
                "--host", "127.0.0.1",
                "--port", "8000"
            ]
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1
            )
            self.processes["api_server"] = process
            threading.Thread(target=self._monitor_output, args=("api_server", process), daemon=True).start()
            self.logger.info(f"✅ Web服务器已启动 (PID: {process.pid})")
        except Exception as e:
            self.logger.error(f"❌ Web服务器启动失败: {e}")

    def stop_all(self):
        """停止所有通过此脚本启动的模块"""
        if not self.running:
            return
        self.running = False
        self.logger.info("🛑 停止所有模块...")
        
        # 逆序停止，先停依赖方
        for name in reversed(list(self.processes.keys())):
            process = self.processes[name]
            self.logger.info(f"  - 正在停止 {name} (PID: {process.pid})...")
            try:
                # 首先尝试友好地终止
                process.terminate()
                process.wait(timeout=3)
                self.logger.info(f"  - {name} 已停止。")
            except subprocess.TimeoutExpired:
                # 如果失败，则强制终止
                self.logger.warning(f"  - {name} 未在3秒内响应，强制终止。")
                process.kill()
                process.wait()
            except Exception as e:
                self.logger.error(f"停止模块 {name} 时出错: {e}")
        
        self.processes.clear()
        self.logger.info("✅ 所有模块已停止。")

    def run(self):
        """按正确顺序运行所有模块"""
        # 注册信号处理器以实现优雅关闭
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)

        try:
            self.logger.info("🎬 开始启动 Mall Flow 完整系统")
            self.logger.info("=" * 60)

            # 1. 首先启动ZMQ代理，并等待它稳定
            proxy_name, proxy_module, _ = ALL_MODULES[0]
            if proxy_name != "zmq_proxy":
                self.logger.error("错误：模块列表的第一个必须是 'zmq_proxy'！")
                sys.exit(1)
            
            self.processes[proxy_name] = self.start_module(proxy_name, proxy_module)
            time.sleep(2)  # 等待代理绑定端口

            # 2. 并行启动所有其他数据处理模块
            module_threads = []
            for name, module_path, extra_env in ALL_MODULES[1:]:
                thread = threading.Thread(
                    target=lambda n=name, m=module_path, e=extra_env: self.processes.update({n: self.start_module(n, m, e)}),
                    daemon=True
                )
                module_threads.append(thread)
                thread.start()
                time.sleep(1) # 错开启动，避免瞬间资源竞争

            for thread in module_threads:
                thread.join()

            # 3. 最后启动API服务器
            time.sleep(2) # 等待数据模块连接到代理
            self.start_web_server()
            
            self.logger.info("")
            self.logger.info("🎉 系统启动完成！")
            self.logger.info("   - 监控日志请查看终端输出。")
            self.logger.info("   - 访问Web界面: http://127.0.0.1:8000")
            self.logger.info("   - 按 Ctrl+C 停止所有服务。")
            self.logger.info("=" * 60)
            
            # 保持主线程运行，并监控进程状态
            while self.running:
                for name, process in list(self.processes.items()):
                    if process.poll() is not None:
                        self.logger.error(f"❌ 模块 {name} (PID: {process.pid}) 意外退出！返回码: {process.returncode}")
                        self.stop_all()
                        sys.exit(1)
                time.sleep(1)
                
        except Exception as e:
            self.logger.error(f"❌ 系统启动或运行时发生严重错误: {e}")
        finally:
            self.stop_all()

    def signal_handler(self, signum, frame):
        """处理SIGINT和SIGTERM信号"""
        self.logger.warning(f"收到信号 {signal.Signals(signum).name}，开始优雅关闭...")
        self.stop_all()
        sys.exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mall Flow - All-in-one startup script.")
    parser.add_argument(
        "--logs",
        type=str,
        default=None,
        help="Comma-separated list of modules to show logs for (e.g., 'fusion,detect'). Shows all by default.",
    )
    args = parser.parse_args()

    log_modules_list = args.logs.split(',') if args.logs else None

    manager = AllInOneManager(log_modules=log_modules_list)
    manager.run()