#!/usr/bin/env python3
"""ZMQ消息详细分析工具

监听ZMQ消息流，分析消息大小、频率和性能特征
"""

import time
import zmq
import msgpack
import json
import threading
from collections import defaultdict, deque
from typing import Dict, List, Any
import sys
from pathlib import Path
import argparse

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from mall_flow.utils import get_logger
from mall_flow.utils.zmq_utils import create_sub_socket


class ZMQMessageAnalyzer:
    """ZMQ消息分析器"""
    
    def __init__(self, duration: int = 30):
        self.logger = get_logger("zmq_msg_analyzer")
        self.duration = duration
        self.zmq_context = zmq.Context()
        
        # 统计数据
        self.message_stats = defaultdict(lambda: {
            "count": 0,
            "total_size": 0,
            "sizes": deque(maxlen=1000),
            "timestamps": deque(maxlen=1000),
            "avg_interval": 0,
            "max_size": 0,
            "min_size": float('inf')
        })
        
        self.start_time = None
        self.end_time = None
        self.monitoring = False
    
    def analyze_message_content(self, topic: str, data: bytes) -> Dict[str, Any]:
        """分析消息内容"""
        analysis = {
            "topic": topic,
            "raw_size": len(data),
            "timestamp": time.time()
        }
        
        try:
            # 尝试解析msgpack
            decoded = msgpack.unpackb(data, raw=False, strict_map_key=False)
            analysis["decoded"] = True
            analysis["content_type"] = type(decoded).__name__
            
            if isinstance(decoded, dict):
                analysis["keys"] = list(decoded.keys())
                
                # 分析JPEG数据
                if "jpeg_bytes" in decoded:
                    jpeg_size = len(decoded["jpeg_bytes"])
                    analysis["jpeg_size"] = jpeg_size
                    analysis["jpeg_ratio"] = jpeg_size / len(data)
                
                # 分析tracks数据
                if "tracks" in decoded:
                    tracks = decoded["tracks"]
                    if isinstance(tracks, list):
                        analysis["track_count"] = len(tracks)
                
                # 分析时间戳
                if "timestamp" in decoded:
                    analysis["message_timestamp"] = decoded["timestamp"]
                    analysis["latency"] = time.time() - decoded["timestamp"]
            
        except Exception as e:
            analysis["decoded"] = False
            analysis["decode_error"] = str(e)
        
        return analysis
    
    def monitor_messages(self):
        """监控ZMQ消息"""
        self.logger.info(f"开始监控ZMQ消息，持续时间: {self.duration}秒")
        
        # 创建订阅socket，订阅所有消息
        socket = create_sub_socket(self.zmq_context, [""])
        socket.setsockopt(zmq.RCVTIMEO, 1000)  # 1秒超时
        
        self.start_time = time.time()
        self.monitoring = True
        
        message_count = 0
        
        while self.monitoring and (time.time() - self.start_time) < self.duration:
            try:
                # 接收消息
                parts = socket.recv_multipart(zmq.NOBLOCK)
                
                if len(parts) >= 2:
                    topic = parts[0].decode('utf-8', errors='ignore')
                    data = parts[1]
                    
                    # 分析消息
                    analysis = self.analyze_message_content(topic, data)
                    
                    # 更新统计
                    stats = self.message_stats[topic]
                    stats["count"] += 1
                    stats["total_size"] += len(data)
                    stats["sizes"].append(len(data))
                    stats["timestamps"].append(time.time())
                    stats["max_size"] = max(stats["max_size"], len(data))
                    stats["min_size"] = min(stats["min_size"], len(data))
                    
                    # 计算消息间隔
                    if len(stats["timestamps"]) > 1:
                        intervals = [stats["timestamps"][i] - stats["timestamps"][i-1] 
                                   for i in range(1, len(stats["timestamps"]))]
                        stats["avg_interval"] = sum(intervals) / len(intervals)
                    
                    message_count += 1
                    
                    # 每100条消息输出一次状态
                    if message_count % 100 == 0:
                        self.logger.info(f"已处理 {message_count} 条消息")
                
            except zmq.Again:
                # 超时，继续监听
                continue
            except Exception as e:
                self.logger.error(f"处理消息异常: {e}")
                continue
        
        self.end_time = time.time()
        self.monitoring = False
        
        socket.close()
        self.logger.info(f"消息监控完成，共处理 {message_count} 条消息")
    
    def calculate_throughput_stats(self) -> Dict[str, Any]:
        """计算吞吐量统计"""
        if not self.start_time or not self.end_time:
            return {}
        
        duration = self.end_time - self.start_time
        total_messages = sum(stats["count"] for stats in self.message_stats.values())
        total_bytes = sum(stats["total_size"] for stats in self.message_stats.values())
        
        return {
            "duration_seconds": duration,
            "total_messages": total_messages,
            "total_bytes": total_bytes,
            "messages_per_second": total_messages / duration if duration > 0 else 0,
            "bytes_per_second": total_bytes / duration if duration > 0 else 0,
            "mbps": (total_bytes * 8) / (duration * 1000000) if duration > 0 else 0
        }
    
    def analyze_topic_patterns(self) -> Dict[str, Any]:
        """分析主题模式"""
        patterns = {}
        
        for topic, stats in self.message_stats.items():
            # 提取主题前缀
            topic_prefix = topic.split('.')[0] if '.' in topic else topic
            
            if topic_prefix not in patterns:
                patterns[topic_prefix] = {
                    "topics": [],
                    "total_messages": 0,
                    "total_size": 0,
                    "avg_message_size": 0
                }
            
            patterns[topic_prefix]["topics"].append(topic)
            patterns[topic_prefix]["total_messages"] += stats["count"]
            patterns[topic_prefix]["total_size"] += stats["total_size"]
        
        # 计算平均消息大小
        for pattern_data in patterns.values():
            if pattern_data["total_messages"] > 0:
                pattern_data["avg_message_size"] = pattern_data["total_size"] / pattern_data["total_messages"]
        
        return patterns
    
    def generate_analysis_report(self) -> Dict[str, Any]:
        """生成分析报告"""
        throughput = self.calculate_throughput_stats()
        patterns = self.analyze_topic_patterns()
        
        # 详细主题统计
        topic_details = {}
        for topic, stats in self.message_stats.items():
            if stats["count"] > 0:
                topic_details[topic] = {
                    "message_count": stats["count"],
                    "total_size_kb": stats["total_size"] / 1024,
                    "avg_size_bytes": stats["total_size"] / stats["count"],
                    "max_size_bytes": stats["max_size"],
                    "min_size_bytes": stats["min_size"] if stats["min_size"] != float('inf') else 0,
                    "avg_interval_ms": stats["avg_interval"] * 1000 if stats["avg_interval"] > 0 else 0,
                    "frequency_hz": 1.0 / stats["avg_interval"] if stats["avg_interval"] > 0 else 0
                }
        
        # 找出最大的消息主题
        largest_topic = max(self.message_stats.items(), 
                          key=lambda x: x[1]["total_size"], 
                          default=(None, {"total_size": 0}))
        
        # 找出最频繁的消息主题
        most_frequent_topic = max(self.message_stats.items(), 
                                key=lambda x: x[1]["count"], 
                                default=(None, {"count": 0}))
        
        report = {
            "analysis_summary": {
                "monitoring_duration": throughput.get("duration_seconds", 0),
                "unique_topics": len(self.message_stats),
                "total_messages": throughput.get("total_messages", 0),
                "total_data_mb": throughput.get("total_bytes", 0) / 1024 / 1024,
                "avg_throughput_mbps": throughput.get("mbps", 0),
                "avg_message_rate": throughput.get("messages_per_second", 0)
            },
            "topic_patterns": patterns,
            "topic_details": topic_details,
            "performance_highlights": {
                "largest_data_topic": {
                    "topic": largest_topic[0],
                    "total_size_mb": largest_topic[1]["total_size"] / 1024 / 1024 if largest_topic[0] else 0
                },
                "most_frequent_topic": {
                    "topic": most_frequent_topic[0],
                    "message_count": most_frequent_topic[1]["count"] if most_frequent_topic[0] else 0
                }
            },
            "bottleneck_analysis": self.identify_bottlenecks(topic_details)
        }
        
        return report
    
    def identify_bottlenecks(self, topic_details: Dict[str, Any]) -> Dict[str, Any]:
        """识别性能瓶颈"""
        bottlenecks = {
            "large_messages": [],
            "high_frequency": [],
            "bandwidth_heavy": []
        }
        
        for topic, details in topic_details.items():
            # 大消息检测 (>1MB)
            if details["avg_size_bytes"] > 1024 * 1024:
                bottlenecks["large_messages"].append({
                    "topic": topic,
                    "avg_size_mb": details["avg_size_bytes"] / 1024 / 1024,
                    "impact": "可能导致网络拥塞和延迟"
                })
            
            # 高频消息检测 (>100Hz)
            if details["frequency_hz"] > 100:
                bottlenecks["high_frequency"].append({
                    "topic": topic,
                    "frequency_hz": details["frequency_hz"],
                    "impact": "可能导致CPU使用率过高"
                })
            
            # 带宽密集检测 (>10MB总数据)
            if details["total_size_kb"] > 10 * 1024:
                bottlenecks["bandwidth_heavy"].append({
                    "topic": topic,
                    "total_size_mb": details["total_size_kb"] / 1024,
                    "impact": "占用大量网络带宽"
                })
        
        return bottlenecks


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="ZMQ消息分析工具")
    parser.add_argument("--duration", type=int, default=30, help="监控持续时间(秒)")
    parser.add_argument("--output", help="结果输出文件")
    
    args = parser.parse_args()
    
    # 设置日志
    import logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    analyzer = ZMQMessageAnalyzer(args.duration)
    
    print("ZMQ消息流分析")
    print("=" * 50)
    
    try:
        # 运行监控
        analyzer.monitor_messages()
        
        # 生成报告
        report = analyzer.generate_analysis_report()
        
        # 输出结果
        print("\n" + "=" * 50)
        print("ZMQ消息分析报告")
        print("=" * 50)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        
        # 保存结果
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            print(f"\n结果已保存到: {args.output}")
        
    finally:
        analyzer.zmq_context.term()


if __name__ == "__main__":
    main()