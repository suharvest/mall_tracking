"""异步YOLO目标检测模块 - 多模型路由版本"""

import asyncio
import time
from typing import List, Tuple, Optional, Dict, Any, AsyncGenerator
import numpy as np
import torch
from ultralytics import YOLO
from dataclasses import dataclass

from ..utils import get_logger, config_manager


@dataclass
class AsyncDetection:
    """异步检测结果"""
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str
    track_id: Optional[int] = None
    local_track_id: Optional[int] = None  # ByteTrack本地轨迹ID


@dataclass
class AsyncDetectionResult:
    """异步检测结果集合"""
    camera_id: str
    timestamp: float
    frame_number: int
    detections: List[AsyncDetection]
    inference_time_ms: float
    width: int
    height: int
    model_key: str  # 使用的模型标识


class AsyncYOLODetector:
    """异步YOLO检测器 - 支持多模型路由"""
    
    def __init__(
        self,
        model_name: str,
        device: torch.device,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.5,
        target_classes: List[int] = None,
        model_key: str = "yolov8n"
    ):
        self.model_name = model_name
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.target_classes = target_classes or [0]  # 默认检测人类
        self.model_key = model_key
        
        self.logger = get_logger(f"async_yolo_{model_key}")
        
        # 模型加载
        self.model = None
        self.is_loaded = False
        
        # 性能统计
        self.inference_times = []
        self.total_detections = 0
        
        # 跟踪器状态
        self.trackers = {}  # 每个摄像头一个跟踪器实例
    
    async def load_model(self):
        """异步加载模型"""
        if self.is_loaded:
            return
            
        self.logger.info(f"加载YOLO模型: {self.model_name} 到设备: {self.device}")
        
        try:
            # 在线程池中执行模型加载（避免阻塞事件循环）
            loop = asyncio.get_event_loop()
            self.model = await loop.run_in_executor(
                None, 
                lambda: YOLO(self.model_name).to(self.device)
            )
            
            # 预热模型
            dummy_input = torch.randn(1, 3, 640, 640).to(self.device)
            await loop.run_in_executor(
                None,
                lambda: self.model(dummy_input, verbose=False)
            )
            
            self.is_loaded = True
            self.logger.info(f"模型 {self.model_name} 加载完成")
            
        except Exception as e:
            self.logger.error(f"模型加载失败: {e}")
            raise
    
    async def detect_and_track(
        self, 
        frame: np.ndarray, 
        camera_id: str, 
        timestamp: float, 
        frame_number: int
    ) -> AsyncDetectionResult:
        """异步检测和跟踪"""
        if not self.is_loaded:
            await self.load_model()
        
        start_time = time.time()
        
        # 在线程池中执行推理（避免阻塞事件循环）
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            lambda: self.model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                classes=self.target_classes,
                verbose=False
            )
        )
        
        inference_time = (time.time() - start_time) * 1000
        self.inference_times.append(inference_time)
        
        # 解析结果
        detections = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            
            for i in range(len(boxes)):
                # 边界框坐标
                xyxy = boxes.xyxy[i].cpu().numpy()
                bbox = (float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))
                
                # 置信度
                confidence = float(boxes.conf[i].cpu().numpy())
                
                # 类别
                class_id = int(boxes.cls[i].cpu().numpy())
                class_name = self.model.names[class_id]
                
                # 跟踪ID
                track_id = None
                local_track_id = None
                if hasattr(boxes, 'id') and boxes.id is not None:
                    local_track_id = int(boxes.id[i].cpu().numpy())
                    track_id = f"{camera_id}_{local_track_id}"
                
                detection = AsyncDetection(
                    bbox=bbox,
                    confidence=confidence,
                    class_id=class_id,
                    class_name=class_name,
                    track_id=track_id,
                    local_track_id=local_track_id
                )
                
                detections.append(detection)
        
        self.total_detections += len(detections)
        
        return AsyncDetectionResult(
            camera_id=camera_id,
            timestamp=timestamp,
            frame_number=frame_number,
            detections=detections,
            inference_time_ms=inference_time,
            width=frame.shape[1],
            height=frame.shape[0],
            model_key=self.model_key
        )
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """获取性能统计"""
        if not self.inference_times:
            return {
                "model_key": self.model_key,
                "avg_inference_ms": 0,
                "total_detections": self.total_detections,
                "samples": 0
            }
        
        return {
            "model_key": self.model_key,
            "avg_inference_ms": sum(self.inference_times) / len(self.inference_times),
            "min_inference_ms": min(self.inference_times),
            "max_inference_ms": max(self.inference_times),
            "total_detections": self.total_detections,
            "samples": len(self.inference_times)
        }


class AsyncYOLORouter:
    """异步YOLO多模型路由器"""
    
    def __init__(self):
        self.logger = get_logger("async_yolo_router")
        
        # 模型实例映射
        self.detectors: Dict[str, AsyncYOLODetector] = {}
        
        # 摄像头到模型的映射
        self.camera_model_mapping: Dict[str, str] = {}
        
        # 设备配置
        self.device = torch.device(
            config_manager.env_config.get("REMOTE_TORCH_DEVICE", "cpu")
        )
        
        # 检测参数
        self.confidence = float(config_manager.env_config.get("YOLO_CONFIDENCE", 0.25))
        self.iou_threshold = float(config_manager.env_config.get("YOLO_IOU_THRESHOLD", 0.5))
        
        self.logger.info(f"YOLO路由器初始化: 设备={self.device}, 置信度={self.confidence}")
    
    async def initialize_models(self, camera_config: Dict[str, Dict[str, Any]]):
        """初始化所有需要的模型"""
        model_keys = set()
        
        # 收集所有需要的模型
        for camera_id, config in camera_config.items():
            model_key = config.get("model_key", "yolov8n")
            model_keys.add(model_key)
            self.camera_model_mapping[camera_id] = model_key
        
        self.logger.info(f"需要加载的模型: {list(model_keys)}")
        
        # 并行加载所有模型
        load_tasks = []
        for model_key in model_keys:
            model_name = f"{model_key}.pt"
            detector = AsyncYOLODetector(
                model_name=model_name,
                device=self.device,
                confidence_threshold=self.confidence,
                iou_threshold=self.iou_threshold,
                target_classes=[0],  # person class
                model_key=model_key
            )
            
            self.detectors[model_key] = detector
            load_tasks.append(detector.load_model())
        
        # 并行加载
        await asyncio.gather(*load_tasks)
        self.logger.info(f"所有模型加载完成: {list(model_keys)}")
    
    async def detect_frame(
        self, 
        frame: np.ndarray, 
        camera_id: str, 
        timestamp: float, 
        frame_number: int
    ) -> AsyncDetectionResult:
        """为帧执行检测"""
        model_key = self.camera_model_mapping.get(camera_id, "yolov8n")
        detector = self.detectors.get(model_key)
        
        if not detector:
            raise ValueError(f"摄像头 {camera_id} 的模型 {model_key} 未加载")
        
        return await detector.detect_and_track(frame, camera_id, timestamp, frame_number)
    
    def get_all_performance_stats(self) -> Dict[str, Any]:
        """获取所有模型的性能统计"""
        stats = {}
        for model_key, detector in self.detectors.items():
            stats[model_key] = detector.get_performance_stats()
        return stats


class AsyncYOLOService:
    """异步YOLO检测服务"""
    
    def __init__(self):
        self.logger = get_logger("async_yolo_service")
        self.router = AsyncYOLORouter()
        self.running = False
        
        # 加载摄像头配置
        self.camera_config = config_manager.get_cameras_config()
    
    async def start(self):
        """启动服务"""
        self.logger.info("启动异步YOLO检测服务...")
        
        # 初始化模型
        await self.router.initialize_models(self.camera_config)
        
        self.running = True
        self.logger.info("异步YOLO检测服务已启动")
    
    async def stop(self):
        """停止服务"""
        self.running = False
        self.logger.info("异步YOLO检测服务已停止")
    
    async def process_frame_batch(
        self, 
        frames: List[Tuple[np.ndarray, str, float, int]]
    ) -> List[AsyncDetectionResult]:
        """批量处理帧"""
        if not self.running:
            return []
        
        # 并行处理所有帧
        tasks = []
        for frame, camera_id, timestamp, frame_number in frames:
            task = self.router.detect_frame(frame, camera_id, timestamp, frame_number)
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 过滤异常结果
        valid_results = []
        for result in results:
            if isinstance(result, AsyncDetectionResult):
                valid_results.append(result)
            else:
                self.logger.error(f"检测异常: {result}")
        
        return valid_results
    
    async def get_router_stats(self) -> Dict[str, Any]:
        """获取路由器统计"""
        return self.router.get_all_performance_stats()
    
    async def __aenter__(self):
        """异步上下文管理器入口"""
        await self.start()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口"""
        await self.stop()


# 便利函数
async def create_async_yolo_service() -> AsyncYOLOService:
    """创建异步YOLO服务"""
    service = AsyncYOLOService()
    await service.start()
    return service


# 单独运行测试
async def main():
    """测试主函数"""
    import sys
    from pathlib import Path
    
    # 添加项目路径
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    
    from mall_flow.utils import setup_logging
    
    setup_logging("INFO")
    logger = get_logger("test_async_yolo")
    
    logger.info("🎯 测试异步YOLO检测")
    
    try:
        async with AsyncYOLOService() as yolo_service:
            logger.info("异步YOLO服务已启动")
            
            # 创建测试图像
            test_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
            
            # 测试检测
            result = await yolo_service.router.detect_frame(
                test_frame, "test_camera", time.time(), 0
            )
            
            logger.info(f"检测结果: {len(result.detections)} 个检测")
            logger.info(f"推理时间: {result.inference_time_ms:.2f}ms")
            
            # 获取统计
            stats = await yolo_service.get_router_stats()
            logger.info(f"性能统计: {stats}")
            
    except KeyboardInterrupt:
        logger.info("收到中断信号")
    except Exception as e:
        logger.error(f"测试异常: {e}", exc_info=True)
    
    logger.info("测试完成")


if __name__ == "__main__":
    asyncio.run(main())