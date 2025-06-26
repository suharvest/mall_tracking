#!/usr/bin/env python3
"""运行完整的性能分析

1. 启动ZMQ代理
2. 运行实际系统
3. 分析性能瓶颈
4. 生成综合报告
"""

import os
import sys
import time
import subprocess
import threading
import json
import signal
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from mall_flow.utils import get_logger


class PerformanceAnalysisRunner:
    """性能分析运行器"""
    
    def __init__(self):
        self.logger = get_logger("perf_runner")
        self.processes = []
        self.analysis_data = {}
        
    def cleanup_zmq_sockets(self):
        """清理ZMQ socket文件"""
        socket_files = [
            "/tmp/mall_frontend.zmq",
            "/tmp/mall_backend.zmq"
        ]
        
        for socket_file in socket_files:
            try:
                if os.path.exists(socket_file):
                    os.unlink(socket_file)
                    self.logger.info(f"清理socket文件: {socket_file}")
            except Exception as e:
                self.logger.warning(f"清理socket失败 {socket_file}: {e}")
    
    def start_zmq_proxy(self):
        """启动ZMQ代理"""
        self.logger.info("启动ZMQ代理...")
        
        cmd = [sys.executable, "-m", "mall_flow.comm.zmq_proxy"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.processes.append(("zmq_proxy", proc))
        
        # 等待代理启动
        time.sleep(2)
        
        if proc.poll() is None:
            self.logger.info("ZMQ代理启动成功")
            return True
        else:
            self.logger.error("ZMQ代理启动失败")
            return False
    
    def start_system_modules(self, module_count: int = 3):
        """启动系统模块进行性能测试"""
        modules = [
            ("ingest", "mall_flow.ingest.cam_ingest"),
            ("detect", "mall_flow.detect.yolo"),
            ("reid", "mall_flow.reid.service")
        ]
        
        for name, module in modules[:module_count]:
            self.logger.info(f"启动模块: {name}")
            cmd = [sys.executable, "-m", module]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.processes.append((name, proc))
            time.sleep(1)  # 间隔启动
    
    def run_message_flow_analysis(self, duration: int = 30):
        """运行消息流分析"""
        self.logger.info(f"开始消息流分析，持续时间: {duration}秒")
        
        # 运行macOS性能监控
        cmd = [
            sys.executable, 
            "debug/macos_perf_monitor.py",
            "--duration", str(duration),
            "--output", "/tmp/macos_perf.json"
        ]
        
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(Path(__file__).parent.parent))
        
        if proc.returncode == 0:
            try:
                with open("/tmp/macos_perf.json", 'r') as f:
                    self.analysis_data["macos_perf"] = json.load(f)
                self.logger.info("macOS性能分析完成")
            except Exception as e:
                self.logger.error(f"读取macOS性能数据失败: {e}")
        else:
            self.logger.error(f"macOS性能分析失败: {proc.stderr}")
    
    def run_zmq_message_profiling(self):
        """运行ZMQ消息性能分析"""
        self.logger.info("开始ZMQ消息性能分析")
        
        # 启动消息监听器
        cmd = [
            sys.executable,
            "debug/debug_zmq_messages.py",
            "--duration", "20",
            "--output", "/tmp/zmq_messages.json"
        ]
        
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(Path(__file__).parent.parent))
        
        if proc.returncode == 0:
            try:
                with open("/tmp/zmq_messages.json", 'r') as f:
                    self.analysis_data["zmq_messages"] = json.load(f)
                self.logger.info("ZMQ消息分析完成")
            except Exception as e:
                self.logger.error(f"读取ZMQ消息数据失败: {e}")
        else:
            self.logger.error(f"ZMQ消息分析失败: {proc.stderr}")
    
    def analyze_serialization_performance(self):
        """分析序列化性能"""
        self.logger.info("分析序列化性能")
        
        import msgpack
        import cv2
        import numpy as np
        from mall_flow.utils import Timer
        
        # 创建不同大小的测试数据
        test_sizes = [50, 100, 200, 500]  # KB
        serialization_results = {}
        
        for size_kb in test_sizes:
            # 创建测试数据
            img_size = int(np.sqrt(size_kb * 1024 / 3))
            test_img = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)
            _, jpeg_bytes = cv2.imencode('.jpg', test_img)
            
            test_data = {
                "camera_id": "test_cam",
                "timestamp": time.time(),
                "tracks": [{"id": i, "bbox": (i*10, i*20, i*30, i*40)} for i in range(5)],
                "jpeg_bytes": jpeg_bytes.tobytes()
            }
            
            # 测量序列化性能
            serialize_times = []
            deserialize_times = []
            
            for _ in range(100):
                with Timer() as t:
                    packed = msgpack.packb(test_data, use_bin_type=True)
                serialize_times.append(t.elapsed_ms)
                
                with Timer() as t:
                    unpacked = msgpack.unpackb(packed, raw=False, strict_map_key=False)
                deserialize_times.append(t.elapsed_ms)
            
            serialization_results[f"{size_kb}KB"] = {
                "serialize_ms_avg": sum(serialize_times) / len(serialize_times),
                "deserialize_ms_avg": sum(deserialize_times) / len(deserialize_times),
                "message_size_bytes": len(packed),
                "compression_ratio": len(packed) / (size_kb * 1024)
            }
        
        self.analysis_data["serialization"] = serialization_results
        self.logger.info("序列化性能分析完成")
    
    def stop_all_processes(self):
        """停止所有进程"""
        self.logger.info("停止所有进程...")
        
        for name, proc in self.processes:
            if proc.poll() is None:
                self.logger.info(f"停止进程: {name}")
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    
    def generate_comprehensive_report(self) -> dict:
        """生成综合性能报告"""
        self.logger.info("生成综合性能报告")
        
        report = {
            "analysis_timestamp": time.time(),
            "executive_summary": {},
            "detailed_analysis": self.analysis_data,
            "bottleneck_identification": {},
            "optimization_recommendations": []
        }
        
        # 分析序列化占比
        if "serialization" in self.analysis_data:
            ser_data = self.analysis_data["serialization"]
            avg_serialize_time = sum(data["serialize_ms_avg"] for data in ser_data.values()) / len(ser_data)
            avg_deserialize_time = sum(data["deserialize_ms_avg"] for data in ser_data.values()) / len(ser_data)
            
            report["executive_summary"]["serialization"] = {
                "avg_serialize_ms": avg_serialize_time,
                "avg_deserialize_ms": avg_deserialize_time,
                "total_serialization_overhead_ms": avg_serialize_time + avg_deserialize_time
            }
        
        # 分析系统性能
        if "macos_perf" in self.analysis_data:
            perf_data = self.analysis_data["macos_perf"]
            
            if "system_performance" in perf_data:
                sys_perf = perf_data["system_performance"]
                report["executive_summary"]["system_resources"] = {
                    "avg_cpu_percent": sys_perf.get("cpu_usage", {}).get("average", 0),
                    "max_cpu_percent": sys_perf.get("cpu_usage", {}).get("max", 0),
                    "avg_memory_mb": sys_perf.get("memory_usage", {}).get("average_mb", 0),
                    "network_traffic_mb": sys_perf.get("network_traffic", {}).get("total_mb", 0)
                }
        
        # 瓶颈分析
        bottlenecks = []
        
        # 检查序列化瓶颈
        if "serialization" in report["executive_summary"]:
            total_ser_time = report["executive_summary"]["serialization"]["total_serialization_overhead_ms"]
            if total_ser_time > 10:  # >10ms认为是瓶颈
                bottlenecks.append({
                    "type": "serialization",
                    "severity": "high" if total_ser_time > 20 else "medium",
                    "description": f"序列化开销过高: {total_ser_time:.2f}ms",
                    "impact": "增加端到端延迟，降低吞吐量"
                })
        
        # 检查CPU瓶颈
        if "system_resources" in report["executive_summary"]:
            max_cpu = report["executive_summary"]["system_resources"]["max_cpu_percent"]
            if max_cpu > 80:
                bottlenecks.append({
                    "type": "cpu",
                    "severity": "high" if max_cpu > 90 else "medium",
                    "description": f"CPU使用率过高: {max_cpu:.1f}%",
                    "impact": "系统响应延迟，可能出现消息积压"
                })
        
        report["bottleneck_identification"]["detected_bottlenecks"] = bottlenecks
        
        # 优化建议
        recommendations = []
        
        for bottleneck in bottlenecks:
            if bottleneck["type"] == "serialization":
                recommendations.append("考虑使用更快的序列化库（如protobuf、orjson）")
                recommendations.append("优化消息格式，减少不必要的数据传输")
                recommendations.append("实现消息压缩")
            
            elif bottleneck["type"] == "cpu":
                recommendations.append("优化算法实现，减少CPU密集计算")
                recommendations.append("考虑多进程并行处理")
                recommendations.append("使用GPU加速计算密集任务")
        
        # 通用建议
        recommendations.extend([
            "监控ZMQ队列长度，避免消息积压",
            "调整ZMQ高水位线设置",
            "考虑使用共享内存减少数据拷贝",
            "实现自适应帧率控制"
        ])
        
        report["optimization_recommendations"] = list(set(recommendations))
        
        return report
    
    def run_full_analysis(self, duration: int = 30):
        """运行完整性能分析"""
        try:
            # 1. 清理环境
            self.cleanup_zmq_sockets()
            
            # 2. 启动ZMQ代理
            if not self.start_zmq_proxy():
                return None
            
            # 3. 启动系统模块
            self.start_system_modules()
            
            # 4. 等待系统稳定
            self.logger.info("等待系统稳定...")
            time.sleep(5)
            
            # 5. 运行各种性能分析
            self.run_message_flow_analysis(duration)
            self.run_zmq_message_profiling()
            self.analyze_serialization_performance()
            
            # 6. 生成综合报告
            report = self.generate_comprehensive_report()
            
            return report
            
        finally:
            # 7. 清理
            self.stop_all_processes()
            self.cleanup_zmq_sockets()


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="ZMQ性能分析运行器")
    parser.add_argument("--duration", type=int, default=30, help="分析持续时间(秒)")
    parser.add_argument("--output", default="/tmp/zmq_performance_report.json", help="报告输出文件")
    
    args = parser.parse_args()
    
    # 设置日志
    import logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    runner = PerformanceAnalysisRunner()
    
    print("ZMQ系统性能综合分析")
    print("=" * 60)
    print(f"分析持续时间: {args.duration}秒")
    print("=" * 60)
    
    # 运行分析
    report = runner.run_full_analysis(args.duration)
    
    if report:
        # 输出结果
        print("\n" + "=" * 60)
        print("性能分析报告")
        print("=" * 60)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        
        # 保存报告
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\n📊 完整报告已保存到: {args.output}")
        
        # 输出关键发现
        print("\n🔍 关键发现:")
        if "bottleneck_identification" in report:
            bottlenecks = report["bottleneck_identification"].get("detected_bottlenecks", [])
            if bottlenecks:
                for b in bottlenecks:
                    print(f"  • {b['description']} (严重程度: {b['severity']})")
            else:
                print("  • 未发现明显性能瓶颈")
        
        print("\n💡 优化建议:")
        recommendations = report.get("optimization_recommendations", [])[:5]  # 前5条
        for rec in recommendations:
            print(f"  • {rec}")
    
    else:
        print("❌ 性能分析失败")


if __name__ == "__main__":
    main()