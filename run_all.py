#!/usr/bin/env python3
"""一体化启动脚本 - 启动所有模块并显示可视化界面"""

import asyncio
import threading
import time
import signal
import sys
import subprocess
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from mall_flow.utils import setup_logging, get_logger


class AllInOneManager:
    """一体化管理器"""
    
    def __init__(self):
        setup_logging()
        self.logger = get_logger("all_in_one")
        self.processes = {}
        self.running = True
        
    def start_module_in_background(self, name: str, module_path: str, delay: float = 0):
        """在后台启动模块"""
        if delay > 0:
            time.sleep(delay)
            
        try:
            self.logger.info(f"🚀 启动模块: {name}")
            
            # 构建命令
            cmd = [sys.executable, "-m", module_path]
            
            # 启动进程
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            self.processes[name] = process
            self.logger.info(f"✅ 模块 {name} 已启动 (PID: {process.pid})")
            
            # 监控输出
            def monitor_output():
                while self.running and process.poll() is None:
                    try:
                        line = process.stdout.readline()
                        if line and "统计" in line:
                            self.logger.info(f"[{name}] {line.strip()}")
                    except:
                        break
            
            # 启动监控线程
            threading.Thread(target=monitor_output, daemon=True).start()
            
        except Exception as e:
            self.logger.error(f"❌ 启动模块 {name} 失败: {e}")
    
    def start_web_server(self):
        """启动Web服务器"""
        try:
            import uvicorn
            from mall_flow.api.main import app
            
            self.logger.info("🌐 启动Web服务器...")
            
            # 在新线程中运行web服务器
            def run_server():
                uvicorn.run(
                    app,
                    host="127.0.0.1",
                    port=8000,
                    log_level="warning"  # 减少日志输出
                )
            
            web_thread = threading.Thread(target=run_server, daemon=True)
            web_thread.start()
            
            time.sleep(2)  # 等待服务器启动
            self.logger.info("✅ Web服务器已启动: http://127.0.0.1:8000")
            
        except Exception as e:
            self.logger.error(f"❌ Web服务器启动失败: {e}")
    
    def stop_all(self):
        """停止所有模块"""
        self.logger.info("🛑 停止所有模块...")
        self.running = False
        
        for name, process in self.processes.items():
            try:
                self.logger.info(f"停止模块: {name}")
                process.terminate()
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
            except Exception as e:
                self.logger.error(f"停止模块 {name} 失败: {e}")
        
        self.processes.clear()
        self.logger.info("✅ 所有模块已停止")
    
    def run(self):
        """运行所有模块"""
        try:
            self.logger.info("🎬 开始启动Mall Flow完整系统")
            self.logger.info("=" * 60)
            
            # 按序启动模块
            modules = [
                ("ingest", "mall_flow.ingest.cam_ingest", 0),
                ("detect", "mall_flow.detect.yolo", 3),
                ("track", "mall_flow.track.bytetrack", 6),
                ("reid", "mall_flow.reid.service", 9),
                ("coord", "mall_flow.calib.project", 12),
            ]
            
            # 启动数据模块
            for name, module_path, delay in modules:
                thread = threading.Thread(
                    target=self.start_module_in_background,
                    args=(name, module_path, delay),
                    daemon=True
                )
                thread.start()
            
            # 等待模块启动
            time.sleep(10)
            
            # 启动Web服务器
            self.start_web_server()
            
            self.logger.info("")
            self.logger.info("🎉 系统启动完成！")
            self.logger.info("📱 访问网页界面: http://127.0.0.1:8000")
            self.logger.info("🔄 刷新页面查看实时数据")
            self.logger.info("🛑 按 Ctrl+C 停止系统")
            self.logger.info("=" * 60)
            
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
    manager = AllInOneManager()
    manager.run()