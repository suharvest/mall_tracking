#!/usr/bin/env python3
"""性能基准测试脚本"""

import time
import asyncio
import argparse
import statistics
from typing import List, Dict, Any
import psutil
import torch
import cv2
import numpy as np

import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from mall_flow.detect.yolo import YOLODetector, PersonDetector
from mall_flow.reid.service import FeatureExtractor
from mall_flow.calib.project import HomographyProjector
from mall_flow.utils import get_logger, Timer


class BenchmarkRunner:
    """基准测试运行器"""
    
    def __init__(self):
        self.logger = get_logger("benchmark")
        self.results: Dict[str, List[float]] = {}
        
        # 创建测试图像
        self.test_images = self._create_test_images()
        
        # 初始化组件
        self.detector = None
        self.reid_extractor = None
        self.projector = None
    
    def _create_test_images(self, count: int = 100) -> List[np.ndarray]:
        """创建测试图像"""
        images = []
        for i in range(count):
            # 创建720p测试图像
            img = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
            
            # 添加一些"人形"矩形区域
            for _ in range(np.random.randint(0, 8)):
                x = np.random.randint(0, 1200)
                y = np.random.randint(0, 600)
                w = np.random.randint(40, 120)
                h = np.random.randint(80, 200)
                
                # 随机颜色
                color = np.random.randint(0, 255, 3)
                cv2.rectangle(img, (x, y), (x+w, y+h), color.tolist(), -1)
            
            images.append(img)
        
        return images
    
    async def benchmark_detection(self, iterations: int = 100) -> Dict[str, float]:
        """基准测试目标检测"""
        self.logger.info(f"开始检测基准测试，迭代次数: {iterations}")
        
        # 初始化检测器 (现在包含ByteTrack)
        self.detector = YOLODetector(
            model_name="models/yolov8n.pt",
            device=torch.device("cpu"),
            confidence_threshold=0.4,
            iou_threshold=0.45,
            target_classes=[0]
        )
        
        # 预热
        for _ in range(5):
            test_img = self.test_images[0]
            tracks = self.detector.track(test_img)
        
        # 基准测试
        times = []
        memory_usage = []
        
        for i in range(iterations):
            test_img = self.test_images[i % len(self.test_images)]
            
            # 记录内存使用
            process = psutil.Process()
            mem_before = process.memory_info().rss / 1024 / 1024  # MB
            
            # 计时检测+跟踪 (重构后合并了)
            with Timer() as timer:
                tracks = self.detector.track(test_img)
            
            times.append(timer.elapsed_ms)
            
            mem_after = process.memory_info().rss / 1024 / 1024  # MB
            memory_usage.append(mem_after)
            
            if (i + 1) % 20 == 0:
                avg_time = statistics.mean(times[-20:])
                self.logger.info(f"检测进度: {i+1}/{iterations}, 平均耗时: {avg_time:.2f}ms")
        
        results = {
            "det_ms_mean": statistics.mean(times),
            "det_ms_median": statistics.median(times),
            "det_ms_std": statistics.stdev(times) if len(times) > 1 else 0,
            "det_ms_min": min(times),
            "det_ms_max": max(times),
            "memory_mb_mean": statistics.mean(memory_usage),
            "memory_mb_max": max(memory_usage),
            "fps": 1000.0 / statistics.mean(times)
        }
        
        self.logger.info(f"检测基准测试完成: {results}")
        return results
    
    async def benchmark_projection(self, iterations: int = 100) -> Dict[str, float]:
        """基准测试坐标投影"""
        self.logger.info(f"开始投影基准测试，迭代次数: {iterations}")
        
        # 初始化投影器
        self.projector = HomographyProjector("test_cam", "configs/homography/HallWide_h.json")
        
        # 创建测试边界框
        test_bboxes = []
        for _ in range(iterations):
            x1 = np.random.randint(0, 1000)
            y1 = np.random.randint(0, 600)
            x2 = x1 + np.random.randint(50, 150)
            y2 = y1 + np.random.randint(100, 220)
            test_bboxes.append((float(x1), float(y1), float(x2), float(y2)))
        
        # 基准测试
        times = []
        
        for i in range(iterations):
            bbox = test_bboxes[i]
            
            with Timer() as timer:
                world_pos = self.projector.project_bottom_center(bbox)
            
            times.append(timer.elapsed_ms)
            
            if (i + 1) % 20 == 0:
                avg_time = statistics.mean(times[-20:])
                self.logger.info(f"投影进度: {i+1}/{iterations}, 平均耗时: {avg_time:.2f}ms")
        
        results = {
            "proj_ms_mean": statistics.mean(times),
            "proj_ms_median": statistics.median(times),
            "proj_ms_std": statistics.stdev(times) if len(times) > 1 else 0,
            "proj_ms_min": min(times),
            "proj_ms_max": max(times),
            "fps": 1000.0 / statistics.mean(times)
        }
        
        self.logger.info(f"投影基准测试完成: {results}")
        return results
    
    async def benchmark_reid(self, iterations: int = 100) -> Dict[str, float]:
        """基准测试重识别 (包含JPEG解码)"""
        self.logger.info(f"开始重识别基准测试，迭代次数: {iterations}")
        
        # 初始化重识别
        self.reid_extractor = FeatureExtractor()
        
        # 创建测试tracks消息（包含JPEG数据）
        test_messages = []
        for _ in range(iterations):
            # 创建测试图像
            test_img = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
            _, jpeg_bytes = cv2.imencode('.jpg', test_img)
            
            # 创建模拟tracks消息
            tracks_msg = {
                "camera_id": "test_cam",
                "timestamp": time.time(),
                "tracks": [{
                    "local_track_id": 1,
                    "bbox": (100, 200, 200, 400),
                    "confidence": 0.8
                }],
                "jpeg_bytes": jpeg_bytes.tobytes()
            }
            test_messages.append(tracks_msg)
        
        # 预热
        for _ in range(5):
            msg = test_messages[0]
            frame = cv2.imdecode(np.frombuffer(msg["jpeg_bytes"], np.uint8), cv2.IMREAD_COLOR)
            track = msg["tracks"][0]
            bbox = track["bbox"]
            self.reid_extractor.extract_from_bbox(frame, bbox)
        
        # 基准测试
        times = []
        decode_times = []
        extract_times = []
        
        for i in range(iterations):
            msg = test_messages[i]
            
            with Timer() as total_timer:
                # 1. JPEG解码
                with Timer() as decode_timer:
                    frame = cv2.imdecode(np.frombuffer(msg["jpeg_bytes"], np.uint8), cv2.IMREAD_COLOR)
                decode_times.append(decode_timer.elapsed_ms)
                
                # 2. 特征提取
                track = msg["tracks"][0]
                bbox = track["bbox"]
                with Timer() as extract_timer:
                    features = self.reid_extractor.extract_from_bbox(frame, bbox)
                extract_times.append(extract_timer.elapsed_ms)
            
            times.append(total_timer.elapsed_ms)
            
            if (i + 1) % 20 == 0:
                avg_time = statistics.mean(times[-20:])
                avg_decode = statistics.mean(decode_times[-20:])
                avg_extract = statistics.mean(extract_times[-20:])
                self.logger.info(f"重识别进度: {i+1}/{iterations}, 总耗时: {avg_time:.2f}ms (解码: {avg_decode:.2f}ms, 提取: {avg_extract:.2f}ms)")
        
        results = {
            "reid_ms_mean": statistics.mean(times),
            "reid_ms_median": statistics.median(times),
            "reid_ms_std": statistics.stdev(times) if len(times) > 1 else 0,
            "reid_ms_min": min(times),
            "reid_ms_max": max(times),
            "decode_ms_mean": statistics.mean(decode_times),
            "extract_ms_mean": statistics.mean(extract_times),
            "fps": 1000.0 / statistics.mean(times)
        }
        
        self.logger.info(f"重识别基准测试完成: {results}")
        return results
    
    async def benchmark_end_to_end(self, iterations: int = 50) -> Dict[str, float]:
        """端到端基准测试"""
        self.logger.info(f"开始端到端基准测试，迭代次数: {iterations}")
        
        # 初始化所有组件
        if not self.detector:
            self.detector = YOLODetector(
                model_name="models/yolov8n.pt",
                device=torch.device("cpu"),
                confidence_threshold=0.4,
                iou_threshold=0.45,
                target_classes=[0]
            )
        if not self.reid_extractor:
            self.reid_extractor = FeatureExtractor()
        if not self.projector:
            self.projector = HomographyProjector("test_cam", "configs/homography/HallWide_h.json")
        
        # 基准测试
        e2e_times = []
        stage_times = {"detect_track": [], "reid": [], "projection": []}
        
        for i in range(iterations):
            test_img = self.test_images[i % len(self.test_images)]
            
            # 端到端计时
            with Timer() as e2e_timer:
                
                # 检测+跟踪阶段 (重构后合并)
                with Timer() as det_timer:
                    tracks_result = self.detector.track(test_img)
                    # 模拟extract_tracks方法
                    tracks_data = self.detector.extract_tracks(
                        tracks_result, "test_cam", time.time(), 
                        test_img.shape[1], test_img.shape[0]
                    )
                stage_times["detect_track"].append(det_timer.elapsed_ms)
                
                # 重识别阶段
                reid_time = 0
                tracks = tracks_data.get("tracks", [])
                if tracks:
                    for track in tracks[:2]:  # 最多处理2个轨迹
                        bbox = track["bbox"]
                        x1, y1, x2, y2 = bbox
                        if x2 > x1 and y2 > y1:  # 有效边界框
                            with Timer() as reid_timer:
                                features = self.reid_extractor.extract_from_bbox(test_img, bbox)
                            reid_time += reid_timer.elapsed_ms
                stage_times["reid"].append(reid_time)
                
                # 投影阶段
                projection_time = 0
                if tracks:
                    for track in tracks[:2]:
                        bbox = track["bbox"]
                        with Timer() as proj_timer:
                            world_pos = self.projector.project_bottom_center(bbox)
                        projection_time += proj_timer.elapsed_ms
                stage_times["projection"].append(projection_time)
            
            e2e_times.append(e2e_timer.elapsed_ms)
            
            if (i + 1) % 10 == 0:
                avg_time = statistics.mean(e2e_times[-10:])
                self.logger.info(f"端到端进度: {i+1}/{iterations}, 平均耗时: {avg_time:.2f}ms")
        
        results = {
            "end2end_ms_mean": statistics.mean(e2e_times),
            "end2end_ms_median": statistics.median(e2e_times),
            "end2end_ms_std": statistics.stdev(e2e_times) if len(e2e_times) > 1 else 0,
            "end2end_ms_min": min(e2e_times),
            "end2end_ms_max": max(e2e_times),
            "end2end_fps": 1000.0 / statistics.mean(e2e_times),
            "stage_detect_track_ms": statistics.mean(stage_times["detect_track"]),
            "stage_reid_ms": statistics.mean(stage_times["reid"]),
            "stage_projection_ms": statistics.mean(stage_times["projection"])
        }
        
        self.logger.info(f"端到端基准测试完成: {results}")
        return results
    
    def get_system_info(self) -> Dict[str, Any]:
        """获取系统信息"""
        info = {
            "cpu_count": psutil.cpu_count(),
            "memory_gb": psutil.virtual_memory().total / 1024**3,
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "mps_available": torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False
        }
        
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name()
            info["cuda_memory_gb"] = torch.cuda.get_device_properties(0).total_memory / 1024**3
        
        return info
    
    async def run_all_benchmarks(self, iterations: int = 100) -> Dict[str, Any]:
        """运行所有基准测试"""
        self.logger.info("开始完整基准测试套件")
        
        results = {
            "system_info": self.get_system_info(),
            "timestamp": time.time(),
            "iterations": iterations
        }
        
        try:
            # 单模块测试
            results["detection"] = await self.benchmark_detection(iterations)
            results["projection"] = await self.benchmark_projection(iterations)
            results["reid"] = await self.benchmark_reid(iterations)
            
            # 端到端测试
            results["end_to_end"] = await self.benchmark_end_to_end(iterations // 2)
            
        except Exception as e:
            self.logger.error(f"基准测试异常: {e}")
            results["error"] = str(e)
        
        return results


async def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Mall Flow 性能基准测试")
    parser.add_argument("--iterations", type=int, default=100, help="测试迭代次数")
    parser.add_argument("--output", help="结果输出文件")
    parser.add_argument("--module", choices=["detect", "projection", "reid", "e2e", "all"], 
                       default="all", help="测试模块")
    
    args = parser.parse_args()
    
    # 设置日志
    import logging
    logging.basicConfig(level=logging.INFO)
    
    runner = BenchmarkRunner()
    
    # 初始化结果
    results = {}
    
    if args.module == "all":
        results = await runner.run_all_benchmarks(args.iterations)
    elif args.module == "detect":
        results = {"detection": await runner.benchmark_detection(args.iterations)}
    elif args.module == "projection":
        results = {"projection": await runner.benchmark_projection(args.iterations)}
    elif args.module == "reid":
        results = {"reid": await runner.benchmark_reid(args.iterations)}
    elif args.module == "e2e":
        results = {"end_to_end": await runner.benchmark_end_to_end(args.iterations)}
    else:
        results = {"error": f"未知的模块: {args.module}"}
    
    # 输出结果
    import json
    
    print("\n" + "="*50)
    print("基准测试结果")
    print("="*50)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    
    # 保存结果
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n结果已保存到: {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
