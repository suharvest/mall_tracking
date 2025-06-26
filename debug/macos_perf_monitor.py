#!/usr/bin/env python3
"""macOS系统性能监控工具

专门针对ZMQ通信的系统级性能监控
使用macOS原生工具和Python性能分析
"""

import time
import subprocess
import threading
import psutil
import os
import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from collections import defaultdict

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from mall_flow.utils import get_logger


@dataclass
class SystemMetrics:
    """系统性能指标"""
    timestamp: float
    cpu_percent: float
    memory_mb: float
    network_bytes_sent: int
    network_bytes_recv: int
    disk_io_read: int
    disk_io_write: int
    process_count: int
    zmq_process_cpu: float = 0.0
    zmq_process_memory: float = 0.0


class MacOSPerformanceMonitor:
    """macOS性能监控器"""
    
    def __init__(self, monitor_duration: int = 30):
        self.logger = get_logger("macos_perf_monitor")
        self.monitor_duration = monitor_duration
        self.monitoring = False
        self.metrics_history: List[SystemMetrics] = []
        self.zmq_processes: List[psutil.Process] = []
        
    def find_zmq_processes(self) -> List[psutil.Process]:
        """查找ZMQ相关进程"""
        zmq_processes = []
        
        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            try:
                cmdline = ' '.join(proc.info['cmdline'] or [])
                if any(keyword in cmdline.lower() for keyword in 
                      ['mall_flow', 'zmq_proxy', 'cam_ingest', 'yolo', 'reid', 'calib', 'fusion', 'api']):
                    zmq_processes.append(psutil.Process(proc.info['pid']))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        
        self.logger.info(f"找到 {len(zmq_processes)} 个ZMQ相关进程")
        return zmq_processes
    
    def get_system_metrics(self) -> SystemMetrics:
        """获取系统性能指标"""
        # 基础系统指标
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()
        network = psutil.net_io_counters()
        disk_io = psutil.disk_io_counters()
        
        # ZMQ进程指标
        zmq_cpu_total = 0.0
        zmq_memory_total = 0.0
        
        for proc in self.zmq_processes:
            try:
                zmq_cpu_total += proc.cpu_percent()
                zmq_memory_total += proc.memory_info().rss / 1024 / 1024  # MB
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        
        return SystemMetrics(
            timestamp=time.time(),
            cpu_percent=cpu_percent,
            memory_mb=memory.used / 1024 / 1024,
            network_bytes_sent=network.bytes_sent,
            network_bytes_recv=network.bytes_recv,
            disk_io_read=disk_io.read_bytes if disk_io else 0,
            disk_io_write=disk_io.write_bytes if disk_io else 0,
            process_count=len(psutil.pids()),
            zmq_process_cpu=zmq_cpu_total,
            zmq_process_memory=zmq_memory_total
        )
    
    def run_activity_monitor_sample(self, duration: int = 10) -> Dict[str, Any]:
        """使用Activity Monitor进行采样分析"""
        try:
            # 查找ZMQ相关进程PID
            zmq_pids = [str(proc.pid) for proc in self.zmq_processes]
            if not zmq_pids:
                return {"status": "error", "message": "未找到ZMQ进程"}
            
            # 使用sample命令进行采样
            cmd = ['sample'] + zmq_pids + [str(duration)]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=duration + 5)
            
            if result.returncode == 0:
                # 解析sample输出
                sample_data = self.parse_sample_output(result.stdout)
                return {"status": "success", "sample_data": sample_data}
            else:
                return {"status": "error", "message": result.stderr}
                
        except Exception as e:
            self.logger.warning(f"Activity Monitor采样失败: {e}")
            return {"status": "error", "message": str(e)}
    
    def parse_sample_output(self, sample_output: str) -> Dict[str, Any]:
        """解析sample命令输出"""
        lines = sample_output.split('\n')
        
        # 查找关键信息
        cpu_usage = {}
        call_tree = []
        
        in_call_tree = False
        for line in lines:
            line = line.strip()
            
            # CPU使用率信息
            if "CPU usage:" in line:
                cpu_usage["summary"] = line
            
            # 调用树开始
            if "Call graph:" in line:
                in_call_tree = True
                continue
            
            # 解析调用树
            if in_call_tree and line:
                if line.startswith('    ') and ('zmq' in line.lower() or 'msgpack' in line.lower()):
                    call_tree.append(line)
        
        return {
            "cpu_usage": cpu_usage,
            "zmq_call_tree": call_tree[:20],  # 前20行调用树
            "total_lines": len(lines)
        }
    
    def run_dtrace_analysis(self, duration: int = 10) -> Dict[str, Any]:
        """使用DTrace进行系统调用分析"""
        try:
            zmq_pids = [proc.pid for proc in self.zmq_processes]
            if not zmq_pids:
                return {"status": "error", "message": "未找到ZMQ进程"}
            
            # DTrace脚本：监控系统调用
            dtrace_script = f"""
            #!/usr/sbin/dtrace -s
            #pragma D option quiet
            
            syscall:::entry
            /pid == {zmq_pids[0] if zmq_pids else 0}/
            {{
                @syscalls[probefunc] = count();
                @times[probefunc] = sum(timestamp);
            }}
            
            tick-{duration}s
            {{
                printf("Top syscalls by count:\\n");
                trunc(@syscalls, 10);
                printa("%s: %@d\\n", @syscalls);
                
                printf("\\nTop syscalls by time:\\n");
                trunc(@times, 10);
                printa("%s: %@d ns\\n", @times);
                
                exit(0);
            }}
            """
            
            # 写入临时脚本文件
            script_file = '/tmp/zmq_dtrace.d'
            with open(script_file, 'w') as f:
                f.write(dtrace_script)
            
            # 执行DTrace (需要root权限)
            cmd = ['sudo', 'dtrace', '-s', script_file]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=duration + 5)
            
            # 清理临时文件
            os.unlink(script_file)
            
            if result.returncode == 0:
                return {"status": "success", "dtrace_output": result.stdout}
            else:
                return {"status": "error", "message": result.stderr}
                
        except Exception as e:
            self.logger.warning(f"DTrace分析失败: {e}")
            return {"status": "error", "message": str(e)}
    
    def monitor_system_performance(self):
        """持续监控系统性能"""
        self.logger.info(f"开始系统性能监控，持续时间: {self.monitor_duration}秒")
        self.monitoring = True
        self.zmq_processes = self.find_zmq_processes()
        
        start_time = time.time()
        while self.monitoring and (time.time() - start_time) < self.monitor_duration:
            try:
                metrics = self.get_system_metrics()
                self.metrics_history.append(metrics)
                
                # 每5秒输出一次状态
                if len(self.metrics_history) % 50 == 0:  # 0.1秒间隔，50次=5秒
                    self.logger.info(f"系统状态: CPU {metrics.cpu_percent:.1f}%, "
                                   f"内存 {metrics.memory_mb:.0f}MB, "
                                   f"ZMQ进程CPU {metrics.zmq_process_cpu:.1f}%")
                
                time.sleep(0.1)  # 100ms采样间隔
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                self.logger.error(f"监控异常: {e}")
                time.sleep(1)
        
        self.monitoring = False
        self.logger.info("系统性能监控完成")
    
    def start_monitoring_thread(self) -> threading.Thread:
        """启动监控线程"""
        monitor_thread = threading.Thread(target=self.monitor_system_performance)
        monitor_thread.start()
        return monitor_thread
    
    def stop_monitoring(self):
        """停止监控"""
        self.monitoring = False
    
    def generate_performance_analysis(self) -> Dict[str, Any]:
        """生成性能分析报告"""
        if not self.metrics_history:
            return {"error": "没有性能数据"}
        
        # 计算统计指标
        cpu_values = [m.cpu_percent for m in self.metrics_history]
        memory_values = [m.memory_mb for m in self.metrics_history]
        zmq_cpu_values = [m.zmq_process_cpu for m in self.metrics_history]
        zmq_memory_values = [m.zmq_process_memory for m in self.metrics_history]
        
        # 网络流量计算 (差值)
        network_sent_diff = self.metrics_history[-1].network_bytes_sent - self.metrics_history[0].network_bytes_sent
        network_recv_diff = self.metrics_history[-1].network_bytes_recv - self.metrics_history[0].network_bytes_recv
        
        # 磁盘IO计算 (差值)
        disk_read_diff = self.metrics_history[-1].disk_io_read - self.metrics_history[0].disk_io_read
        disk_write_diff = self.metrics_history[-1].disk_io_write - self.metrics_history[0].disk_io_write
        
        analysis = {
            "monitoring_summary": {
                "duration_seconds": self.monitor_duration,
                "sample_count": len(self.metrics_history),
                "zmq_processes_found": len(self.zmq_processes)
            },
            "system_performance": {
                "cpu_usage": {
                    "average": sum(cpu_values) / len(cpu_values),
                    "max": max(cpu_values),
                    "min": min(cpu_values)
                },
                "memory_usage": {
                    "average_mb": sum(memory_values) / len(memory_values),
                    "max_mb": max(memory_values),
                    "min_mb": min(memory_values)
                },
                "network_traffic": {
                    "bytes_sent": network_sent_diff,
                    "bytes_received": network_recv_diff,
                    "total_mb": (network_sent_diff + network_recv_diff) / 1024 / 1024
                },
                "disk_io": {
                    "bytes_read": disk_read_diff,
                    "bytes_written": disk_write_diff,
                    "total_mb": (disk_read_diff + disk_write_diff) / 1024 / 1024
                }
            },
            "zmq_process_performance": {
                "cpu_usage": {
                    "average": sum(zmq_cpu_values) / len(zmq_cpu_values) if zmq_cpu_values else 0,
                    "max": max(zmq_cpu_values) if zmq_cpu_values else 0
                },
                "memory_usage": {
                    "average_mb": sum(zmq_memory_values) / len(zmq_memory_values) if zmq_memory_values else 0,
                    "max_mb": max(zmq_memory_values) if zmq_memory_values else 0
                }
            },
            "process_details": [
                {
                    "pid": proc.pid,
                    "name": proc.name(),
                    "cmdline": ' '.join(proc.cmdline()[:3]) if proc.cmdline() else "",
                    "cpu_percent": proc.cpu_percent(),
                    "memory_mb": proc.memory_info().rss / 1024 / 1024
                }
                for proc in self.zmq_processes
                if proc.is_running()
            ]
        }
        
        return analysis


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="macOS系统性能监控工具")
    parser.add_argument("--duration", type=int, default=30, help="监控持续时间(秒)")
    parser.add_argument("--output", help="结果输出文件")
    parser.add_argument("--enable-sample", action="store_true", help="启用Activity Monitor采样")
    parser.add_argument("--enable-dtrace", action="store_true", help="启用DTrace分析")
    parser.add_argument("--sample-duration", type=int, default=10, help="采样持续时间(秒)")
    
    args = parser.parse_args()
    
    # 设置日志
    import logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    monitor = MacOSPerformanceMonitor(args.duration)
    
    print("macOS系统性能监控")
    print("=" * 50)
    
    # 启动性能监控
    monitor_thread = monitor.start_monitoring_thread()
    
    additional_analysis = {}
    
    # 可选的深度分析
    if args.enable_sample:
        print("运行Activity Monitor采样分析...")
        sample_result = monitor.run_activity_monitor_sample(args.sample_duration)
        additional_analysis["activity_monitor"] = sample_result
    
    if args.enable_dtrace:
        print("运行DTrace系统调用分析...")
        dtrace_result = monitor.run_dtrace_analysis(args.sample_duration)
        additional_analysis["dtrace"] = dtrace_result
    
    # 等待监控完成
    monitor_thread.join()
    
    # 生成分析报告
    analysis = monitor.generate_performance_analysis()
    analysis.update(additional_analysis)
    
    # 输出结果
    print("\n" + "=" * 50)
    print("系统性能分析报告")
    print("=" * 50)
    print(json.dumps(analysis, indent=2, ensure_ascii=False))
    
    # 保存结果
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)
        print(f"\n结果已保存到: {args.output}")


if __name__ == "__main__":
    main()