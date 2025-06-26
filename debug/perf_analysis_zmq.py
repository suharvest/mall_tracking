#!/usr/bin/env python3
"""ZMQ通信性能分析工具 - macOS优化版本

分析每个数据流hop的CPU cycles和传输开销
支持macOS的instruments和py-spy性能分析
"""

import time
import asyncio
import argparse
import statistics
import psutil
import subprocess
import threading
from typing import Dict, List, Any, Tuple
from pathlib import Path
import sys
import zmq
import msgpack
import cv2
import numpy as np
import json
from dataclasses import dataclass
from collections import defaultdict
import os

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from mall_flow.utils import get_logger, Timer
from mall_flow.utils.zmq_utils import create_pub_socket, create_sub_socket


@dataclass
class PerformanceMetrics:
    """性能指标数据类"""
    hop_name: str
    cpu_cycles: int = 0
    wall_time_ms: float = 0.0
    memory_mb: float = 0.0
    message_size_bytes: int = 0
    serialize_time_ms: float = 0.0
    deserialize_time_ms: float = 0.0
    network_time_ms: float = 0.0
    throughput_mbps: float = 0.0


class MacOSPerformanceProfiler:
    """macOS性能分析器"""
    
    def __init__(self):
        self.logger = get_logger("perf_analysis")
        self.process = psutil.Process()
        
    def get_cpu_usage(self) -> float:
        """获取CPU使用率"""
        return psutil.cpu_percent(interval=0.1)
    
    def get_memory_usage(self) -> float:
        """获取内存使用量 (MB)"""
        return self.process.memory_info().rss / 1024 / 1024
    
    def profile_with_instruments(self, duration: int = 10) -> Dict[str, Any]:
        """使用Instruments进行性能分析 (macOS专用)"""
        try:
            pid = os.getpid()
            cmd = [
                'xcrun', 'xctrace', 'record',
                '--template', 'Time Profiler',
                '--target-pid', str(pid),
                '--time-limit', f'{duration}s',
                '--output', f'/tmp/zmq_profile_{pid}.trace'
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=duration + 5)
            
            if result.returncode == 0:
                return {"status": "success", "trace_file": f'/tmp/zmq_profile_{pid}.trace'}
            else:
                return {"status": "error", "message": result.stderr}
                
        except Exception as e:
            self.logger.warning(f"Instruments profiling failed: {e}")
            return {"status": "error", "message": str(e)}
    
    def profile_with_py_spy(self, duration: int = 10) -> Dict[str, Any]:
        """使用py-spy进行Python性能分析"""
        try:
            pid = os.getpid()
            output_file = f'/tmp/zmq_pyspy_{pid}.svg'
            
            cmd = [
                'py-spy', 'record',
                '-p', str(pid),
                '-d', str(duration),
                '-o', output_file,
                '--format', 'svg'
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=duration + 5)
            
            if result.returncode == 0:
                return {"status": "success", "flame_graph": output_file}
            else:
                return {"status": "error", "message": result.stderr}
                
        except Exception as e:
            self.logger.warning(f"py-spy profiling failed: {e}")
            return {"status": "error", "message": str(e)}


class ZMQHopAnalyzer:
    """ZMQ数据流hop分析器"""
    
    def __init__(self):
        self.logger = get_logger("zmq_hop_analyzer")
        self.profiler = MacOSPerformanceProfiler()
        self.zmq_context = zmq.Context()
        self.metrics: Dict[str, List[PerformanceMetrics]] = defaultdict(list)
        
    def create_test_data(self, size_kb: int = 100) -> Tuple[Dict, bytes]:
        """创建测试数据"""
        # 创建测试图像
        img_size = int(np.sqrt(size_kb * 1024 / 3))  # 估算图像尺寸
        test_img = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)
        _, jpeg_bytes = cv2.imencode('.jpg', test_img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        
        # 创建测试消息
        test_message = {
            "camera_id": "test_cam",
            "timestamp": time.time(),
            "frame_id": 12345,
            "tracks": [
                {
                    "local_track_id": i,
                    "bbox": (100 + i * 50, 200 + i * 30, 150 + i * 50, 300 + i * 30),
                    "confidence": 0.8 + i * 0.05,
                    "class_id": 0
                }
                for i in range(3)  # 3个轨迹
            ],
            "jpeg_bytes": jpeg_bytes.tobytes(),
            "metadata": {
                "resolution": (img_size, img_size),
                "fps": 25.0,
                "quality": 80
            }
        }
        
        return test_message, jpeg_bytes.tobytes()
    
    def measure_serialization(self, data: Dict, iterations: int = 1000) -> PerformanceMetrics:
        """测量序列化性能"""
        self.logger.info(f"测量msgpack序列化性能，迭代次数: {iterations}")
        
        serialize_times = []
        deserialize_times = []
        serialized_sizes = []
        
        for i in range(iterations):
            # 序列化测试
            with Timer() as serialize_timer:
                serialized = msgpack.packb(data, use_bin_type=True)
            serialize_times.append(serialize_timer.elapsed_ms)
            serialized_sizes.append(len(serialized))
            
            # 反序列化测试
            with Timer() as deserialize_timer:
                deserialized = msgpack.unpackb(serialized, raw=False, strict_map_key=False)
            deserialize_times.append(deserialize_timer.elapsed_ms)
        
        metrics = PerformanceMetrics(
            hop_name="msgpack_serialization",
            serialize_time_ms=statistics.mean(serialize_times),
            deserialize_time_ms=statistics.mean(deserialize_times),
            message_size_bytes=statistics.mean(serialized_sizes),
            wall_time_ms=statistics.mean(serialize_times) + statistics.mean(deserialize_times)
        )
        
        self.logger.info(f"序列化性能: {metrics.serialize_time_ms:.3f}ms, "
                        f"反序列化: {metrics.deserialize_time_ms:.3f}ms, "
                        f"消息大小: {metrics.message_size_bytes/1024:.1f}KB")
        
        return metrics
    
    def measure_zmq_hop(self, hop_name: str, pub_endpoint: str, sub_endpoint: str, 
                       iterations: int = 100) -> PerformanceMetrics:
        """测量单个ZMQ hop性能"""
        self.logger.info(f"测量ZMQ hop性能: {hop_name}, 迭代次数: {iterations}")
        
        # 创建发布者和订阅者
        pub_socket = create_pub_socket(self.zmq_context)
        sub_socket = create_sub_socket(self.zmq_context, ["test."])
        
        # 等待连接建立
        time.sleep(0.5)
        
        # 测试数据
        test_data, jpeg_data = self.create_test_data(100)  # 100KB测试数据
        
        send_times = []
        recv_times = []
        total_times = []
        message_sizes = []
        
        def receiver():
            """接收者线程"""
            nonlocal recv_times
            recv_times = []
            
            for i in range(iterations):
                start_time = time.perf_counter()
                
                # 接收消息
                topic, data = sub_socket.recv_multipart()
                
                # 反序列化
                with Timer() as deserialize_timer:
                    message = msgpack.unpackb(data, raw=False, strict_map_key=False)
                
                end_time = time.perf_counter()
                recv_times.append((end_time - start_time) * 1000)
        
        # 启动接收者线程
        recv_thread = threading.Thread(target=receiver)
        recv_thread.start()
        
        # 发送消息
        for i in range(iterations):
            start_time = time.perf_counter()
            
            # 序列化
            with Timer() as serialize_timer:
                serialized = msgpack.packb(test_data, use_bin_type=True)
            
            # 发送
            pub_socket.send_multipart([b"test.data", serialized])
            
            end_time = time.perf_counter()
            send_times.append((end_time - start_time) * 1000)
            message_sizes.append(len(serialized))
            
            time.sleep(0.001)  # 1ms间隔
        
        # 等待接收完成
        recv_thread.join(timeout=10)
        
        # 清理
        pub_socket.close()
        sub_socket.close()
        
        # 计算指标
        if recv_times:
            avg_total_time = (statistics.mean(send_times) + statistics.mean(recv_times)) / 2
            avg_message_size = statistics.mean(message_sizes)
            throughput_mbps = (avg_message_size * 8 / 1000000) / (avg_total_time / 1000)
        else:
            avg_total_time = statistics.mean(send_times)
            avg_message_size = statistics.mean(message_sizes)
            throughput_mbps = 0
        
        metrics = PerformanceMetrics(
            hop_name=hop_name,
            wall_time_ms=avg_total_time,
            message_size_bytes=int(avg_message_size),
            throughput_mbps=throughput_mbps,
            serialize_time_ms=statistics.mean([t.elapsed_ms for t in [Timer() for _ in range(10)]]) if iterations > 0 else 0,
            network_time_ms=avg_total_time
        )
        
        self.logger.info(f"ZMQ hop性能 {hop_name}: {metrics.wall_time_ms:.3f}ms, "
                        f"吞吐量: {metrics.throughput_mbps:.1f}Mbps, "
                        f"消息大小: {metrics.message_size_bytes/1024:.1f}KB")
        
        return metrics
    
    def analyze_full_pipeline(self, iterations: int = 50) -> Dict[str, PerformanceMetrics]:
        """分析完整数据流管道"""
        self.logger.info(f"分析完整ZMQ数据流管道，迭代次数: {iterations}")
        
        # 定义数据流hops
        hops = [
            ("ingest_to_detect", "ipc:///tmp/test_frontend.zmq", "ipc:///tmp/test_backend.zmq"),
            ("detect_to_reid", "ipc:///tmp/test_frontend.zmq", "ipc:///tmp/test_backend.zmq"),
            ("reid_to_calib", "ipc:///tmp/test_frontend.zmq", "ipc:///tmp/test_backend.zmq"),
            ("calib_to_fusion", "ipc:///tmp/test_frontend.zmq", "ipc:///tmp/test_backend.zmq"),
            ("fusion_to_api", "ipc:///tmp/test_frontend.zmq", "ipc:///tmp/test_backend.zmq")
        ]
        
        results = {}
        
        # 测量序列化性能
        test_data, _ = self.create_test_data(100)
        results["serialization"] = self.measure_serialization(test_data, iterations)
        
        # 测量每个hop
        for hop_name, pub_endpoint, sub_endpoint in hops:
            try:
                results[hop_name] = self.measure_zmq_hop(hop_name, pub_endpoint, sub_endpoint, iterations)
            except Exception as e:
                self.logger.error(f"测量hop {hop_name} 失败: {e}")
                results[hop_name] = PerformanceMetrics(hop_name=hop_name, wall_time_ms=-1)
        
        return results
    
    def generate_performance_report(self, results: Dict[str, PerformanceMetrics]) -> Dict[str, Any]:
        """生成性能分析报告"""
        self.logger.info("生成性能分析报告")
        
        # 计算总体指标
        total_latency = sum(metrics.wall_time_ms for metrics in results.values() if metrics.wall_time_ms > 0)
        total_message_size = max(metrics.message_size_bytes for metrics in results.values() if metrics.message_size_bytes > 0)
        
        # 找出性能瓶颈
        bottleneck = max(results.items(), key=lambda x: x[1].wall_time_ms if x[1].wall_time_ms > 0 else 0)
        
        # 计算占比
        hop_percentages = {}
        for name, metrics in results.items():
            if metrics.wall_time_ms > 0:
                hop_percentages[name] = (metrics.wall_time_ms / total_latency) * 100
            else:
                hop_percentages[name] = 0
        
        report = {
            "summary": {
                "total_pipeline_latency_ms": total_latency,
                "total_message_size_kb": total_message_size / 1024,
                "bottleneck_hop": bottleneck[0],
                "bottleneck_latency_ms": bottleneck[1].wall_time_ms,
                "serialization_overhead_percent": hop_percentages.get("serialization", 0),
                "estimated_fps": 1000 / total_latency if total_latency > 0 else 0
            },
            "hop_details": {},
            "bottleneck_analysis": {
                "zmq_vs_serialization": {
                    "zmq_hops_total_ms": sum(m.wall_time_ms for name, m in results.items() 
                                           if name != "serialization" and m.wall_time_ms > 0),
                    "serialization_total_ms": results.get("serialization", PerformanceMetrics("")).wall_time_ms,
                    "zmq_percentage": 0,
                    "serialization_percentage": 0
                }
            },
            "recommendations": []
        }
        
        # 计算ZMQ vs 序列化占比
        zmq_total = report["bottleneck_analysis"]["zmq_vs_serialization"]["zmq_hops_total_ms"]
        ser_total = report["bottleneck_analysis"]["zmq_vs_serialization"]["serialization_total_ms"]
        if total_latency > 0:
            report["bottleneck_analysis"]["zmq_vs_serialization"]["zmq_percentage"] = (zmq_total / total_latency) * 100
            report["bottleneck_analysis"]["zmq_vs_serialization"]["serialization_percentage"] = (ser_total / total_latency) * 100
        
        # 填充hop详情
        for name, metrics in results.items():
            report["hop_details"][name] = {
                "latency_ms": metrics.wall_time_ms,
                "message_size_kb": metrics.message_size_bytes / 1024,
                "throughput_mbps": metrics.throughput_mbps,
                "percentage_of_total": hop_percentages.get(name, 0),
                "serialize_time_ms": metrics.serialize_time_ms,
                "deserialize_time_ms": metrics.deserialize_time_ms
            }
        
        # 生成优化建议
        if hop_percentages.get("serialization", 0) > 30:
            report["recommendations"].append("序列化开销过高(>30%)，考虑使用更快的序列化库如protobuf或orjson")
        
        if zmq_total > ser_total * 2:
            report["recommendations"].append("ZMQ传输开销高于序列化，考虑优化网络配置或使用共享内存")
        
        if total_message_size > 500 * 1024:  # >500KB
            report["recommendations"].append("消息过大(>500KB)，考虑图像压缩或分块传输")
        
        if total_latency > 100:  # >100ms
            report["recommendations"].append("总延迟过高(>100ms)，考虑并行处理或异步模式")
        
        return report


async def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="ZMQ通信性能分析工具")
    parser.add_argument("--iterations", type=int, default=50, help="测试迭代次数")
    parser.add_argument("--output", help="结果输出文件")
    parser.add_argument("--profile-duration", type=int, default=10, help="性能分析时长(秒)")
    parser.add_argument("--enable-instruments", action="store_true", help="启用Instruments分析(macOS)")
    parser.add_argument("--enable-py-spy", action="store_true", help="启用py-spy分析")
    
    args = parser.parse_args()
    
    # 设置日志
    import logging
    logging.basicConfig(level=logging.INFO)
    
    analyzer = ZMQHopAnalyzer()
    
    print("开始ZMQ性能分析...")
    print("=" * 60)
    
    # 分析数据流管道
    results = analyzer.analyze_full_pipeline(args.iterations)
    
    # 生成报告
    report = analyzer.generate_performance_report(results)
    
    # 可选的性能分析
    if args.enable_instruments:
        print("\n启动Instruments性能分析...")
        instruments_result = analyzer.profiler.profile_with_instruments(args.profile_duration)
        report["instruments_profile"] = instruments_result
    
    if args.enable_py_spy:
        print("\n启动py-spy性能分析...")
        pyspy_result = analyzer.profiler.profile_with_py_spy(args.profile_duration)
        report["pyspy_profile"] = pyspy_result
    
    # 输出结果
    print("\n" + "=" * 60)
    print("ZMQ性能分析报告")
    print("=" * 60)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    
    # 保存结果
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n结果已保存到: {args.output}")
    
    # 清理
    analyzer.zmq_context.term()


if __name__ == "__main__":
    asyncio.run(main())