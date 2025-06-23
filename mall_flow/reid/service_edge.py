"""边缘设备优化的ReID服务"""

import zmq
import msgpack
import time
import threading
from typing import Dict, Any, Optional
import numpy as np

from .edge_extractor import EdgeReIDExtractor, EdgeReIDQuantized
from .faiss_index import FaissIndex
from .global_tracker import GlobalTracker
from ..comm.zmq_utils import create_publisher, create_subscriber
from ..utils import get_logger


class EdgeReIDService:
    """边缘设备优化的ReID服务"""
    
    def __init__(
        self,
        model_type: str = "mobilenet_v3",
        use_quantization: bool = True,
        similarity_threshold: float = 0.6,
        max_distance: float = 15.0,
        time_window: float = 3.0,
        batch_size: int = 1,  # 边缘设备通常批处理大小为1
        max_memory_usage: float = 500.0  # MB
    ):
        self.logger = get_logger("edge_reid_service")
        
        # 边缘设备配置
        self.batch_size = batch_size
        self.max_memory_usage = max_memory_usage
        
        # 初始化特征提取器
        if use_quantization:
            self.feature_extractor = EdgeReIDQuantized(model_type)
            self.logger.info(f"使用量化的{model_type}模型")
        else:
            self.feature_extractor = EdgeReIDExtractor(model_type)
            self.logger.info(f"使用标准{model_type}模型")
        
        # 应用推理优化
        self.feature_extractor.optimize_for_inference()
        
        # Faiss索引（使用更小的索引）
        self.faiss_index = FaissIndex(
            feature_dim=512,
            index_type="Flat",  # 边缘设备使用简单索引
            max_elements=1000   # 限制索引大小
        )
        
        # 全局追踪器
        self.global_tracker = GlobalTracker(
            similarity_threshold=similarity_threshold,
            max_distance=max_distance,
            time_window=time_window
        )
        
        # ZMQ连接
        self.subscriber = None
        self.publisher = None
        
        # 性能监控
        self.performance_stats = {
            "processed_tracks": 0,
            "processing_times": [],
            "memory_usage": [],
            "error_count": 0
        }
        
        # 内存管理
        self.memory_check_interval = 10  # 秒
        self.last_memory_check = time.time()
        
        # 运行状态
        self.running = False
        self.processing_thread = None
        
    def start(self):
        """启动边缘ReID服务"""
        self.logger.info("启动边缘ReID服务...")
        
        try:
            # 设置ZMQ连接
            self.subscriber = create_subscriber(topics=[b"tracks."])
            self.publisher = create_publisher()
            
            self.running = True
            
            # 启动处理线程
            self.processing_thread = threading.Thread(target=self._processing_loop)
            self.processing_thread.daemon = True
            self.processing_thread.start()
            
            self.logger.info("边缘ReID服务启动成功")
            
        except Exception as e:
            self.logger.error(f"启动失败: {e}")
            self.stop()
            raise
    
    def stop(self):
        """停止服务"""
        self.logger.info("停止边缘ReID服务...")
        
        self.running = False
        
        if self.processing_thread:
            self.processing_thread.join(timeout=5)
        
        if self.subscriber:
            self.subscriber.close()
        if self.publisher:
            self.publisher.close()
        
        self.logger.info("边缘ReID服务已停止")
    
    def _processing_loop(self):
        """主处理循环"""
        batch_buffer = []
        last_batch_time = time.time()
        batch_timeout = 0.1  # 100ms批处理超时
        
        while self.running:
            try:
                # 检查内存使用
                self._check_memory_usage()
                
                # 接收消息（非阻塞）
                try:
                    message = self.subscriber.recv_multipart(zmq.NOBLOCK)
                    topic, data = message[0], message[1]
                    
                    # 解析追踪数据
                    tracks_data = msgpack.unpackb(data, raw=False, strict_map_key=False)
                    
                    # 添加到批处理缓冲
                    batch_buffer.append((topic, tracks_data))
                    
                except zmq.Again:
                    # 无消息可接收
                    pass
                
                # 检查是否需要处理批次
                current_time = time.time()
                should_process = (
                    len(batch_buffer) >= self.batch_size or
                    (batch_buffer and current_time - last_batch_time > batch_timeout)
                )
                
                if should_process and batch_buffer:
                    self._process_batch(batch_buffer)
                    batch_buffer.clear()
                    last_batch_time = current_time
                
                # 短暂休眠避免CPU占用过高
                time.sleep(0.001)
                
            except Exception as e:
                self.logger.error(f"处理循环错误: {e}")
                self.performance_stats["error_count"] += 1
                time.sleep(0.1)
    
    def _process_batch(self, batch_buffer):
        """处理一个批次的追踪数据"""
        start_time = time.time()
        
        try:
            for topic, tracks_data in batch_buffer:
                self._process_tracks(topic, tracks_data)
                
        except Exception as e:
            self.logger.error(f"批处理失败: {e}")
            self.performance_stats["error_count"] += 1
        
        # 记录处理时间
        processing_time = time.time() - start_time
        self.performance_stats["processing_times"].append(processing_time)
        
        # 保持最近100次记录
        if len(self.performance_stats["processing_times"]) > 100:
            self.performance_stats["processing_times"] = \
                self.performance_stats["processing_times"][-100:]
    
    def _process_tracks(self, topic: bytes, tracks_data: Dict[str, Any]):
        """处理单个摄像头的追踪数据"""
        try:
            camera_id = tracks_data.get("camera_id")
            frame_data = tracks_data.get("frame_data")
            detections = tracks_data.get("detections", [])
            
            if not camera_id or not frame_data or not detections:
                return
            
            # 处理每个检测
            for detection in detections:
                track_id = detection.get("track_id")
                bbox = detection.get("bbox")
                confidence = detection.get("confidence", 0.0)
                
                if track_id is None or not bbox:
                    continue
                
                # 置信度过滤
                if confidence < 0.5:
                    continue
                
                # 提取特征
                feature = self.feature_extractor.extract_from_jpeg(frame_data, bbox)
                
                if feature is None or np.all(feature == 0):
                    continue
                
                # 全局追踪关联
                global_id = self.global_tracker.associate_track(
                    camera_id=camera_id,
                    local_track_id=track_id,
                    feature=feature,
                    position=(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2),
                    timestamp=time.time(),
                    faiss_index=self.faiss_index
                )
                
                # 发布结果
                self._publish_result(camera_id, track_id, global_id, bbox, confidence)
                
            self.performance_stats["processed_tracks"] += len(detections)
            
        except Exception as e:
            self.logger.error(f"处理追踪数据失败: {e}")
            self.performance_stats["error_count"] += 1
    
    def _publish_result(
        self, 
        camera_id: str, 
        local_track_id: int, 
        global_id: int, 
        bbox: list, 
        confidence: float
    ):
        """发布ReID结果"""
        try:
            result = {
                "timestamp": time.time(),
                "camera_id": camera_id,
                "local_track_id": local_track_id,
                "global_id": global_id,
                "bbox": bbox,
                "confidence": confidence
            }
            
            topic = f"reid.{camera_id}".encode()
            data = msgpack.packb(result, use_bin_type=True)
            
            self.publisher.send_multipart([topic, data])
            
        except Exception as e:
            self.logger.error(f"发布结果失败: {e}")
    
    def _check_memory_usage(self):
        """检查内存使用情况"""
        current_time = time.time()
        
        if current_time - self.last_memory_check < self.memory_check_interval:
            return
        
        try:
            import psutil
            import os
            
            process = psutil.Process(os.getpid())
            memory_mb = process.memory_info().rss / 1024 / 1024
            
            self.performance_stats["memory_usage"].append(memory_mb)
            
            # 保持最近20次记录
            if len(self.performance_stats["memory_usage"]) > 20:
                self.performance_stats["memory_usage"] = \
                    self.performance_stats["memory_usage"][-20:]
            
            # 内存超限处理
            if memory_mb > self.max_memory_usage:
                self.logger.warning(f"内存使用过高: {memory_mb:.1f}MB")
                self._cleanup_memory()
            
            self.last_memory_check = current_time
            
        except ImportError:
            # psutil未安装，跳过内存检查
            pass
        except Exception as e:
            self.logger.error(f"内存检查失败: {e}")
    
    def _cleanup_memory(self):
        """清理内存"""
        try:
            # 清理Faiss索引（保留最近的特征）
            if self.faiss_index.get_size() > 500:
                self.logger.info("清理Faiss索引...")
                # 这里可以实现索引清理逻辑
            
            # 清理全局追踪器
            self.global_tracker.cleanup_old_tracks(max_age=300)  # 5分钟
            
            # Python垃圾回收
            import gc
            gc.collect()
            
            self.logger.info("内存清理完成")
            
        except Exception as e:
            self.logger.error(f"内存清理失败: {e}")
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """获取性能统计"""
        extractor_stats = self.feature_extractor.get_performance_stats()
        tracker_stats = self.global_tracker.get_stats()
        
        processing_times = self.performance_stats["processing_times"]
        memory_usage = self.performance_stats["memory_usage"]
        
        return {
            "processed_tracks": self.performance_stats["processed_tracks"],
            "error_count": self.performance_stats["error_count"],
            "avg_processing_time_ms": np.mean(processing_times) * 1000 if processing_times else 0,
            "current_memory_mb": memory_usage[-1] if memory_usage else 0,
            "avg_memory_mb": np.mean(memory_usage) if memory_usage else 0,
            "feature_extractor": extractor_stats,
            "global_tracker": tracker_stats,
            "faiss_index_size": self.faiss_index.get_size()
        }
    
    def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        return {
            "status": "healthy" if self.running else "stopped",
            "uptime": time.time() - getattr(self, 'start_time', time.time()),
            "performance": self.get_performance_stats(),
            "model_type": getattr(self.feature_extractor, 'model', 'unknown'),
            "quantized": isinstance(self.feature_extractor, EdgeReIDQuantized)
        }


def main():
    """边缘ReID服务主入口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="边缘设备ReID服务")
    parser.add_argument("--model", default="mobilenet_v3", 
                       choices=["mobilenet_v3", "shufflenet_v2", "osnet_ain"],
                       help="模型类型")
    parser.add_argument("--quantize", action="store_true", help="使用量化模型")
    parser.add_argument("--threshold", type=float, default=0.6, help="相似度阈值")
    parser.add_argument("--memory-limit", type=float, default=500.0, help="内存限制(MB)")
    
    args = parser.parse_args()
    
    # 创建服务
    service = EdgeReIDService(
        model_type=args.model,
        use_quantization=args.quantize,
        similarity_threshold=args.threshold,
        max_memory_usage=args.memory_limit
    )
    
    try:
        service.start()
        
        # 运行直到中断
        while True:
            time.sleep(1)
            
            # 定期输出统计信息
            stats = service.get_performance_stats()
            if stats["processed_tracks"] > 0:
                print(f"已处理: {stats['processed_tracks']} tracks, "
                      f"平均时间: {stats['avg_processing_time_ms']:.1f}ms, "
                      f"内存: {stats['current_memory_mb']:.1f}MB")
    
    except KeyboardInterrupt:
        print("\n正在停止服务...")
        service.stop()


if __name__ == "__main__":
    main()