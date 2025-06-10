"""Mall Flow Tracking System 主入口"""

import asyncio
import argparse
import sys
import signal
from typing import List, Optional
import subprocess
import time
from pathlib import Path

from .utils import get_logger, setup_logging, config_manager


class SystemManager:
    """系统管理器"""
    
    def __init__(self):
        self.logger = get_logger("system_manager")
        self.processes: List[subprocess.Popen] = []
        self.running = False
    
    def signal_handler(self, signum, frame):
        """信号处理器"""
        self.logger.info(f"收到信号 {signum}，正在关闭系统...")
        self.stop_all()
        sys.exit(0)
    
    def start_module(self, module_name: str, module_path: str) -> Optional[subprocess.Popen]:
        """启动单个模块"""
        try:
            self.logger.info(f"启动模块: {module_name}")
            
            cmd = [sys.executable, "-m", module_path]
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            self.processes.append(process)
            self.logger.info(f"模块 {module_name} 已启动，PID: {process.pid}")
            return process
            
        except Exception as e:
            self.logger.error(f"启动模块 {module_name} 失败: {e}")
            return None
    
    def start_all(self):
        """启动所有模块"""
        self.logger.info("启动 Mall Flow Tracking System")
        
        # 注册信号处理器
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
        
        # 按依赖顺序启动模块
        modules = [
            ("Frame Ingestion", "mall_flow.ingest.cam_ingest"),
            ("YOLO Detection", "mall_flow.detect.yolo"),
            ("ByteTrack Tracking", "mall_flow.track.bytetrack"),
            ("ReID Service", "mall_flow.reid.service"),
            ("Coordinate Transform", "mall_flow.calib.project"),
            ("Analytics Engine", "mall_flow.analytics.core"),
            ("API Gateway", "mall_flow.api.main")
        ]
        
        self.running = True
        
        for name, module_path in modules:
            if not self.running:
                break
                
            process = self.start_module(name, module_path)
            if not process:
                self.logger.error(f"无法启动 {name}，停止启动流程")
                self.stop_all()
                return False
            
            # 等待模块启动
            time.sleep(2.0)
        
        self.logger.info("所有模块已启动")
        return True
    
    def stop_all(self):
        """停止所有模块"""
        self.running = False
        self.logger.info("停止所有模块")
        
        # 反向停止模块
        for process in reversed(self.processes):
            try:
                if process.poll() is None:  # 进程还在运行
                    self.logger.info(f"停止进程 PID: {process.pid}")
                    process.terminate()
                    
                    # 等待进程结束
                    try:
                        process.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        self.logger.warning(f"强制杀死进程 PID: {process.pid}")
                        process.kill()
                        process.wait()
                        
            except Exception as e:
                self.logger.error(f"停止进程失败: {e}")
        
        self.processes.clear()
        self.logger.info("所有模块已停止")
    
    def monitor_processes(self):
        """监控进程状态"""
        while self.running:
            try:
                for i, process in enumerate(self.processes):
                    if process.poll() is not None:  # 进程已退出
                        self.logger.error(f"进程 PID {process.pid} 异常退出，退出码: {process.returncode}")
                        
                        # 读取错误输出
                        try:
                            stdout, stderr = process.communicate(timeout=1.0)
                            if stderr:
                                self.logger.error(f"进程错误输出: {stderr}")
                        except:
                            pass
                        
                        # 移除已退出的进程
                        self.processes.pop(i)
                        break
                
                time.sleep(5.0)  # 每5秒检查一次
                
            except Exception as e:
                self.logger.error(f"进程监控异常: {e}")
                time.sleep(1.0)
    
    def run(self):
        """运行系统"""
        if not self.start_all():
            return False
        
        try:
            self.monitor_processes()
        except KeyboardInterrupt:
            self.logger.info("收到键盘中断信号")
        finally:
            self.stop_all()
        
        return True


async def run_single_module(module_name: str):
    """运行单个模块"""
    logger = get_logger("single_module")
    
    try:
        if module_name == "ingest":
            from .ingest.cam_ingest import main
            await main()
        elif module_name == "detect":
            from .detect.yolo import main
            await main()
        elif module_name == "track":
            from .track.bytetrack import main
            await main()
        elif module_name == "reid":
            from .reid.service import main
            await main()
        elif module_name == "project":
            from .calib.project import main  # type: ignore
            await main()
        elif module_name == "analytics":
            from .analytics.core import main
            await main()
        elif module_name == "api":
            from .api.main import main
            await main()
        else:
            logger.error(f"未知模块: {module_name}")
            return False
    except Exception as e:
        logger.error(f"模块 {module_name} 运行异常: {e}")
        return False
    
    return True


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Mall Flow Tracking System")
    parser.add_argument(
        "command",
        choices=["run", "start", "ingest", "detect", "track", "reid", "project", "analytics", "api"],
        help="要执行的命令"
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="日志级别"
    )
    parser.add_argument(
        "--config",
        help="配置文件路径"
    )
    
    args = parser.parse_args()
    
    # 设置日志
    setup_logging(args.log_level)
    
    # 加载配置
    if args.config:
        # 重新指定配置目录
        config_manager.config_dir = Path(args.config).parent
        config_manager.reload()
    
    if args.command == "run" or args.command == "start":
        # 启动完整系统
        manager = SystemManager()
        success = manager.run()
        sys.exit(0 if success else 1)
    else:
        # 运行单个模块
        try:
            asyncio.run(run_single_module(args.command))
        except KeyboardInterrupt:
            print("\n收到停止信号")
        except Exception as e:
            print(f"运行失败: {e}")
            sys.exit(1)


if __name__ == "__main__":
    main()
