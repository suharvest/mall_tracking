#!/usr/bin/env python3
"""简化的ZMQ性能分析

专门分析序列化和ZMQ传输的性能开销
"""

import time
import msgpack
import cv2
import numpy as np
import statistics
import json
from typing import Dict, List, Any
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from mall_flow.utils import get_logger, Timer


class SimpleZMQPerformanceAnalyzer:
    """简化ZMQ性能分析器"""
    
    def __init__(self):
        self.logger = get_logger("simple_zmq_perf")
    
    def create_test_message(self, size_kb: int = 100) -> Dict:
        """创建测试消息"""
        # 计算图像尺寸以达到目标大小
        img_pixels = (size_kb * 1024) // 3  # 假设3字节/像素
        img_size = int(np.sqrt(img_pixels))
        
        # 创建测试图像
        test_img = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)
        _, jpeg_bytes = cv2.imencode('.jpg', test_img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        
        # 创建完整的tracks消息
        message = {
            "camera_id": "test_camera",
            "timestamp": time.time(),
            "frame_id": 12345,
            "tracks": [
                {
                    "local_track_id": i,
                    "bbox": (100 + i * 50, 200 + i * 30, 150 + i * 50, 300 + i * 30),
                    "confidence": 0.85 + i * 0.01,
                    "class_id": 0,
                    "global_id": 1000 + i
                }
                for i in range(5)  # 5个轨迹
            ],
            "jpeg_bytes": jpeg_bytes.tobytes(),
            "metadata": {
                "fps": 25.0,
                "resolution": (img_size, img_size),
                "processing_time": 33.2,
                "model_version": "yolov8n"
            }
        }
        
        return message
    
    def benchmark_serialization(self, iterations: int = 1000) -> Dict[str, Any]:
        """基准测试序列化性能"""
        self.logger.info(f"基准测试序列化性能，迭代次数: {iterations}")
        
        # 测试不同大小的消息
        test_sizes = [50, 100, 200, 500, 1000]  # KB
        results = {}
        
        for size_kb in test_sizes:
            self.logger.info(f"测试 {size_kb}KB 消息...")
            
            # 创建测试消息
            test_message = self.create_test_message(size_kb)
            
            # 性能指标
            serialize_times = []
            deserialize_times = []
            packed_sizes = []
            
            for i in range(iterations):
                # 序列化测试
                with Timer() as timer:
                    packed = msgpack.packb(test_message, use_bin_type=True)
                serialize_times.append(timer.elapsed_ms)
                packed_sizes.append(len(packed))
                
                # 反序列化测试
                with Timer() as timer:
                    unpacked = msgpack.unpackb(packed, raw=False, strict_map_key=False)
                deserialize_times.append(timer.elapsed_ms)
            
            # 计算统计指标
            results[f"{size_kb}KB"] = {
                "target_size_kb": size_kb,
                "actual_size_kb": statistics.mean(packed_sizes) / 1024,
                "serialize_ms": {
                    "mean": statistics.mean(serialize_times),
                    "median": statistics.median(serialize_times),
                    "min": min(serialize_times),
                    "max": max(serialize_times),
                    "std": statistics.stdev(serialize_times) if len(serialize_times) > 1 else 0
                },
                "deserialize_ms": {
                    "mean": statistics.mean(deserialize_times),
                    "median": statistics.median(deserialize_times),
                    "min": min(deserialize_times),
                    "max": max(deserialize_times),
                    "std": statistics.stdev(deserialize_times) if len(deserialize_times) > 1 else 0
                },
                "total_roundtrip_ms": statistics.mean(serialize_times) + statistics.mean(deserialize_times),
                "throughput_mbps": (statistics.mean(packed_sizes) * 8) / ((statistics.mean(serialize_times) + statistics.mean(deserialize_times)) / 1000) / 1000000
            }
            
            self.logger.info(f"{size_kb}KB: 序列化 {results[f'{size_kb}KB']['serialize_ms']['mean']:.3f}ms, "
                           f"反序列化 {results[f'{size_kb}KB']['deserialize_ms']['mean']:.3f}ms")
        
        return results
    
    def analyze_jpeg_compression_impact(self, iterations: int = 500) -> Dict[str, Any]:
        """分析JPEG压缩对性能的影响"""
        self.logger.info("分析JPEG压缩对性能的影响...")
        
        # 测试不同JPEG质量
        quality_levels = [50, 70, 80, 90, 95]
        img_size = 640  # 固定图像尺寸
        test_img = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)
        
        results = {}
        
        for quality in quality_levels:
            self.logger.info(f"测试JPEG质量 {quality}...")
            
            encode_times = []
            decode_times = []
            jpeg_sizes = []
            
            for i in range(iterations):
                # JPEG编码
                with Timer() as timer:
                    _, jpeg_bytes = cv2.imencode('.jpg', test_img, [cv2.IMWRITE_JPEG_QUALITY, quality])
                encode_times.append(timer.elapsed_ms)
                jpeg_sizes.append(len(jpeg_bytes))
                
                # JPEG解码
                jpeg_data = jpeg_bytes.tobytes()
                with Timer() as timer:
                    decoded_img = cv2.imdecode(np.frombuffer(jpeg_data, np.uint8), cv2.IMREAD_COLOR)
                decode_times.append(timer.elapsed_ms)
            
            results[f"quality_{quality}"] = {
                "jpeg_quality": quality,
                "avg_size_kb": statistics.mean(jpeg_sizes) / 1024,
                "compression_ratio": (img_size * img_size * 3) / statistics.mean(jpeg_sizes),
                "encode_ms": {
                    "mean": statistics.mean(encode_times),
                    "min": min(encode_times),
                    "max": max(encode_times)
                },
                "decode_ms": {
                    "mean": statistics.mean(decode_times),
                    "min": min(decode_times),
                    "max": max(decode_times)
                },
                "total_codec_ms": statistics.mean(encode_times) + statistics.mean(decode_times)
            }
        
        return results
    
    def estimate_pipeline_overhead(self, serialization_results: Dict, jpeg_results: Dict) -> Dict[str, Any]:
        """估算完整管道的序列化开销"""
        self.logger.info("估算完整管道的序列化开销...")
        
        # 选择典型的消息大小 (100KB)
        typical_msg = serialization_results.get("100KB", {})
        typical_jpeg = jpeg_results.get("quality_80", {})  # 质量80%是常用设置
        
        if not typical_msg or not typical_jpeg:
            return {"error": "缺少基准数据"}
        
        # 每个hop的序列化开销
        hops = ["ingest→detect", "detect→reid", "reid→calib", "calib→fusion", "fusion→api"]
        
        # 估算参数
        serialize_ms = typical_msg["serialize_ms"]["mean"]
        deserialize_ms = typical_msg["deserialize_ms"]["mean"]
        jpeg_encode_ms = typical_jpeg["encode_ms"]["mean"]
        jpeg_decode_ms = typical_jpeg["decode_ms"]["mean"]
        
        pipeline_analysis = {
            "per_hop_overhead": {
                "serialize_ms": serialize_ms,
                "deserialize_ms": deserialize_ms,
                "total_per_hop_ms": serialize_ms + deserialize_ms
            },
            "jpeg_codec_overhead": {
                "encode_ms": jpeg_encode_ms,
                "decode_ms": jpeg_decode_ms,
                "total_codec_ms": jpeg_encode_ms + jpeg_decode_ms
            },
            "pipeline_estimation": {
                "total_hops": len(hops),
                "total_serialization_ms": (serialize_ms + deserialize_ms) * len(hops),
                "jpeg_operations": 2,  # 一次编码(ingest)，一次解码(reid)
                "total_jpeg_ms": jpeg_encode_ms + jpeg_decode_ms,
                "estimated_total_overhead_ms": (serialize_ms + deserialize_ms) * len(hops) + jpeg_encode_ms + jpeg_decode_ms
            },
            "percentage_breakdown": {}
        }
        
        total_overhead = pipeline_analysis["pipeline_estimation"]["estimated_total_overhead_ms"]
        pipeline_analysis["percentage_breakdown"] = {
            "serialization_percent": (pipeline_analysis["pipeline_estimation"]["total_serialization_ms"] / total_overhead) * 100,
            "jpeg_codec_percent": (pipeline_analysis["pipeline_estimation"]["total_jpeg_ms"] / total_overhead) * 100
        }
        
        return pipeline_analysis
    
    def generate_optimization_recommendations(self, analysis_results: Dict) -> List[str]:
        """生成优化建议"""
        recommendations = []
        
        # 检查序列化性能
        if "100KB" in analysis_results.get("serialization", {}):
            serialize_time = analysis_results["serialization"]["100KB"]["serialize_ms"]["mean"]
            deserialize_time = analysis_results["serialization"]["100KB"]["deserialize_ms"]["mean"]
            
            if serialize_time > 2.0:  # >2ms
                recommendations.append(f"序列化时间过高({serialize_time:.2f}ms)，考虑使用protobuf或orjson")
            
            if deserialize_time > 2.0:  # >2ms
                recommendations.append(f"反序列化时间过高({deserialize_time:.2f}ms)，考虑优化数据结构")
        
        # 检查JPEG压缩
        if "quality_80" in analysis_results.get("jpeg_compression", {}):
            encode_time = analysis_results["jpeg_compression"]["quality_80"]["encode_ms"]["mean"]
            decode_time = analysis_results["jpeg_compression"]["quality_80"]["decode_ms"]["mean"]
            
            if encode_time > 5.0:  # >5ms
                recommendations.append(f"JPEG编码时间过高({encode_time:.2f}ms)，考虑降低分辨率或使用硬件编码")
            
            if decode_time > 5.0:  # >5ms
                recommendations.append(f"JPEG解码时间过高({decode_time:.2f}ms)，考虑使用硬件解码")
        
        # 检查总开销
        if "pipeline_estimation" in analysis_results.get("pipeline_overhead", {}):
            total_overhead = analysis_results["pipeline_overhead"]["pipeline_estimation"]["estimated_total_overhead_ms"]
            
            if total_overhead > 50:  # >50ms
                recommendations.append(f"总序列化开销过高({total_overhead:.1f}ms)，考虑减少hop数量或使用共享内存")
            
            serialization_percent = analysis_results["pipeline_overhead"]["percentage_breakdown"]["serialization_percent"]
            if serialization_percent > 70:
                recommendations.append("序列化占主要开销，优先优化序列化库")
            
            jpeg_percent = analysis_results["pipeline_overhead"]["percentage_breakdown"]["jpeg_codec_percent"]
            if jpeg_percent > 50:
                recommendations.append("JPEG编解码占主要开销，考虑视频流压缩或减少图像传输")
        
        # 通用建议
        recommendations.extend([
            "使用ZMQ的高水位线设置避免内存积压",
            "考虑批量处理减少序列化次数",
            "监控系统CPU和内存使用情况",
            "在高负载环境中考虑使用专用硬件加速"
        ])
        
        return recommendations
    
    def run_comprehensive_analysis(self) -> Dict[str, Any]:
        """运行综合性能分析"""
        self.logger.info("开始综合性能分析...")
        
        results = {
            "timestamp": time.time(),
            "analysis_type": "zmq_serialization_performance"
        }
        
        # 1. 序列化性能分析
        results["serialization"] = self.benchmark_serialization(1000)
        
        # 2. JPEG压缩影响分析
        results["jpeg_compression"] = self.analyze_jpeg_compression_impact(500)
        
        # 3. 管道开销估算
        results["pipeline_overhead"] = self.estimate_pipeline_overhead(
            results["serialization"], 
            results["jpeg_compression"]
        )
        
        # 4. 优化建议
        results["optimization_recommendations"] = self.generate_optimization_recommendations(results)
        
        return results


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="简化ZMQ性能分析")
    parser.add_argument("--output", default="/tmp/simple_zmq_perf_report.json", help="输出文件")
    
    args = parser.parse_args()
    
    # 设置日志
    import logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    analyzer = SimpleZMQPerformanceAnalyzer()
    
    print("ZMQ序列化性能分析")
    print("=" * 60)
    
    # 运行分析
    results = analyzer.run_comprehensive_analysis()
    
    # 输出结果
    print("\n" + "=" * 60)
    print("性能分析报告")
    print("=" * 60)
    
    # 输出关键指标
    if "pipeline_overhead" in results and "pipeline_estimation" in results["pipeline_overhead"]:
        overhead = results["pipeline_overhead"]["pipeline_estimation"]
        print(f"\n🔍 关键发现:")
        print(f"  • 总序列化开销: {overhead['estimated_total_overhead_ms']:.1f}ms")
        print(f"  • 序列化占比: {results['pipeline_overhead']['percentage_breakdown']['serialization_percent']:.1f}%")
        print(f"  • JPEG编解码占比: {results['pipeline_overhead']['percentage_breakdown']['jpeg_codec_percent']:.1f}%")
    
    if "100KB" in results.get("serialization", {}):
        msg_100kb = results["serialization"]["100KB"]
        print(f"  • 100KB消息序列化: {msg_100kb['serialize_ms']['mean']:.2f}ms")
        print(f"  • 100KB消息反序列化: {msg_100kb['deserialize_ms']['mean']:.2f}ms")
        print(f"  • 消息吞吐量: {msg_100kb['throughput_mbps']:.1f}Mbps")
    
    print(f"\n💡 优化建议 (前5条):")
    recommendations = results.get("optimization_recommendations", [])[:5]
    for i, rec in enumerate(recommendations, 1):
        print(f"  {i}. {rec}")
    
    # 保存完整报告
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n📊 完整报告已保存到: {args.output}")


if __name__ == "__main__":
    main()