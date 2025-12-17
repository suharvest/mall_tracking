"""完整系统集成测试 - 验证OSNet ReID功能"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import time
import asyncio
import threading
import zmq
import msgpack
import numpy as np
import cv2
from typing import Dict, List, Any

def create_test_image_with_people():
    """创建包含多个人物的测试图像"""
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    
    # 人物1: 红色上衣蓝色裤子 (左侧)
    cv2.rectangle(image, (100, 200), (200, 400), (0, 0, 200), -1)   # 红色上衣
    cv2.rectangle(image, (100, 400), (200, 600), (200, 0, 0), -1)   # 蓝色裤子
    cv2.circle(image, (150, 150), 25, (255, 255, 255), -1)          # 头部
    
    # 人物2: 绿色上衣黑色裤子 (中间)
    cv2.rectangle(image, (500, 250), (600, 450), (0, 200, 0), -1)   # 绿色上衣
    cv2.rectangle(image, (500, 450), (600, 650), (50, 50, 50), -1)  # 黑色裤子
    cv2.circle(image, (550, 200), 25, (255, 255, 255), -1)          # 头部
    
    # 人物3: 黄色上衣白色裤子 (右侧)
    cv2.rectangle(image, (900, 180), (1000, 380), (0, 200, 200), -1)  # 黄色上衣
    cv2.rectangle(image, (900, 380), (1000, 580), (200, 200, 200), -1) # 白色裤子
    cv2.circle(image, (950, 130), 25, (255, 255, 255), -1)            # 头部
    
    return image

class MockDataIngestion:
    """模拟数据采集模块"""
    
    def __init__(self, zmq_context: zmq.Context):
        self.context = zmq_context
        self.publisher = self.context.socket(zmq.PUB)
        self.publisher.connect("ipc:///tmp/mall_frontend.zmq")
        self.running = False
        
    def start(self):
        """开始发送测试数据"""
        self.running = True
        thread = threading.Thread(target=self._send_loop, daemon=True)
        thread.start()
        return thread
        
    def _send_loop(self):
        """发送循环"""
        camera_configs = [
            {"id": "camera1", "position": (100, 200, 200, 600)},  # 人物1区域
            {"id": "camera2", "position": (450, 250, 650, 650)},  # 人物1+2重叠区域  
            {"id": "camera3", "position": (850, 180, 1050, 580)}, # 人物3区域
        ]
        
        frame_count = 0
        while self.running:
            timestamp = time.time()
            test_image = create_test_image_with_people()
            
            for cam_config in camera_configs:
                camera_id = cam_config["id"]
                x1, y1, x2, y2 = cam_config["position"]
                
                # 裁剪对应摄像头视野
                cropped_frame = test_image[y1:y2, x1:x2]
                
                # 编码为JPEG
                _, jpeg_data = cv2.imencode('.jpg', cropped_frame)
                jpeg_bytes = jpeg_data.tobytes()
                
                # 发送帧数据
                frame_message = {
                    "camera_id": camera_id,
                    "timestamp": timestamp,
                    "frame_number": frame_count,
                    "jpeg_data": jpeg_bytes
                }
                
                topic = f"frames.{camera_id}".encode()
                data = msgpack.packb(frame_message, use_bin_type=True)
                self.publisher.send_multipart([topic, data], zmq.NOBLOCK)
                
            frame_count += 1
            time.sleep(0.1)  # 10 FPS

class MockYOLODetection:
    """模拟YOLO检测模块"""
    
    def __init__(self, zmq_context: zmq.Context):
        self.context = zmq_context
        self.subscriber = self.context.socket(zmq.SUB)
        self.subscriber.connect("ipc:///tmp/mall_backend.zmq")
        self.subscriber.setsockopt(zmq.SUBSCRIBE, b"frames.")
        
        self.publisher = self.context.socket(zmq.PUB)
        self.publisher.connect("ipc:///tmp/mall_frontend.zmq")
        self.running = False
        
    def start(self):
        """开始处理"""
        self.running = True
        thread = threading.Thread(target=self._process_loop, daemon=True)
        thread.start()
        return thread
        
    def _process_loop(self):
        """处理循环"""
        track_id_counters = {}
        
        while self.running:
            try:
                if self.subscriber.poll(timeout=1000):
                    parts = self.subscriber.recv_multipart(zmq.NOBLOCK)
                    if len(parts) != 2:
                        continue
                        
                    topic, data = parts
                    topic_str = topic.decode()
                    message_data = msgpack.unpackb(data, raw=False, strict_map_key=False)
                    
                    if topic_str.startswith("frames."):
                        camera_id = topic_str.split(".", 1)[1]
                        timestamp = message_data["timestamp"]
                        
                        # 初始化轨迹计数器
                        if camera_id not in track_id_counters:
                            track_id_counters[camera_id] = 1
                        
                        # 模拟检测结果
                        tracks = []
                        
                        # 基于摄像头生成不同的检测
                        if camera_id == "camera1":
                            # 只有人物1
                            tracks = [{
                                "track_id": 1,
                                "bbox": [0, 0, 100, 400],  # 相对于裁剪区域
                                "confidence": 0.85,
                                "class_id": 0  # person
                            }]
                        elif camera_id == "camera2":
                            # 人物1和人物2 (位置偏移)
                            tracks = [
                                {
                                    "track_id": 10,  # 不同的local ID
                                    "bbox": [0, 0, 80, 350],   # 人物1 (轻微变化)
                                    "confidence": 0.82,
                                    "class_id": 0
                                },
                                {
                                    "track_id": 20,
                                    "bbox": [120, 0, 200, 400], # 人物2
                                    "confidence": 0.88,
                                    "class_id": 0
                                }
                            ]
                        elif camera_id == "camera3":
                            # 只有人物3
                            tracks = [{
                                "track_id": 30,
                                "bbox": [50, 0, 150, 400],
                                "confidence": 0.90,
                                "class_id": 0
                            }]
                        
                        # 发送轨迹数据
                        if tracks:
                            track_message = {
                                "camera_id": camera_id,
                                "timestamp": timestamp,
                                "tracks": tracks
                            }
                            
                            topic = f"tracks.{camera_id}".encode()
                            data = msgpack.packb(track_message, use_bin_type=True)
                            self.publisher.send_multipart([topic, data], zmq.NOBLOCK)
                            
            except zmq.Again:
                continue
            except Exception as e:
                print(f"YOLO模拟器错误: {e}")
                time.sleep(0.1)

class ReIDResultCollector:
    """ReID结果收集器"""
    
    def __init__(self, zmq_context: zmq.Context):
        self.context = zmq_context
        self.subscriber = self.context.socket(zmq.SUB)
        self.subscriber.connect("ipc:///tmp/mall_backend.zmq")
        self.subscriber.setsockopt(zmq.SUBSCRIBE, b"reid.")
        
        self.results: List[Dict[str, Any]] = []
        self.running = False
        
    def start(self):
        """开始收集"""
        self.running = True
        thread = threading.Thread(target=self._collect_loop, daemon=True)
        thread.start()
        return thread
        
    def _collect_loop(self):
        """收集循环"""
        while self.running:
            try:
                if self.subscriber.poll(timeout=1000):
                    parts = self.subscriber.recv_multipart(zmq.NOBLOCK)
                    if len(parts) != 2:
                        continue
                        
                    topic, data = parts
                    topic_str = topic.decode()
                    message_data = msgpack.unpackb(data, raw=False, strict_map_key=False)
                    
                    if topic_str.startswith("reid."):
                        self.results.append({
                            "topic": topic_str,
                            "timestamp": message_data.get("timestamp"),
                            "camera_id": message_data.get("camera_id"),
                            "global_tracks": message_data.get("global_tracks", [])
                        })
                        
            except zmq.Again:
                continue
            except Exception as e:
                print(f"ReID收集器错误: {e}")
                time.sleep(0.1)
                
    def get_results(self) -> List[Dict[str, Any]]:
        """获取收集到的结果"""
        return self.results.copy()

def analyze_reid_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """分析ReID结果"""
    if not results:
        return {"error": "没有收集到ReID结果"}
    
    # 统计信息
    total_results = len(results)
    cameras_seen = set()
    global_ids_seen = set()
    cross_camera_matches = 0
    
    # 按摄像头分组
    camera_results = {}
    
    for result in results:
        camera_id = result["camera_id"]
        cameras_seen.add(camera_id)
        
        if camera_id not in camera_results:
            camera_results[camera_id] = []
        camera_results[camera_id].append(result)
        
        # 收集全局ID
        for track in result["global_tracks"]:
            global_id = track["global_id"]
            global_ids_seen.add(global_id)
    
    # 检查跨摄像头匹配
    global_id_cameras = {}
    for result in results:
        for track in result["global_tracks"]:
            global_id = track["global_id"]
            camera_id = result["camera_id"]
            
            if global_id not in global_id_cameras:
                global_id_cameras[global_id] = set()
            global_id_cameras[global_id].add(camera_id)
    
    # 统计跨摄像头轨迹
    for global_id, cameras in global_id_cameras.items():
        if len(cameras) > 1:
            cross_camera_matches += 1
    
    return {
        "total_results": total_results,
        "cameras_seen": list(cameras_seen),
        "unique_global_ids": len(global_ids_seen),
        "cross_camera_tracks": cross_camera_matches,
        "camera_results": camera_results,
        "global_id_distribution": global_id_cameras
    }

async def test_system_integration():
    """完整系统集成测试"""
    print("=== 完整系统集成测试 (OSNet ReID) ===")
    
    # 启动ZMQ代理
    print("1. 启动ZMQ代理...")
    from mall_flow.comm.zmq_proxy import ZMQProxy
    proxy = ZMQProxy()
    proxy.start()
    time.sleep(2)  # 等待代理启动
    
    # 创建ZMQ上下文
    zmq_context = zmq.Context()
    
    try:
        # 启动ReID服务
        print("2. 启动ReID服务...")
        from mall_flow.reid.service import ReIDService
        reid_service = ReIDService()
        reid_service.start()
        time.sleep(2)  # 等待服务启动
        
        # 启动模拟组件
        print("3. 启动模拟组件...")
        data_ingestion = MockDataIngestion(zmq_context)
        yolo_detection = MockYOLODetection(zmq_context)
        reid_collector = ReIDResultCollector(zmq_context)
        
        # 启动所有组件
        threads = [
            data_ingestion.start(),
            yolo_detection.start(),
            reid_collector.start()
        ]
        
        print("4. 运行测试...")
        
        # 运行测试
        test_duration = 10  # 秒
        for i in range(test_duration):
            await asyncio.sleep(1)
            results_count = len(reid_collector.get_results())
            print(f"   测试进度: {i+1}/{test_duration}s - 已收集{results_count}个ReID结果")
        
        # 停止组件
        print("5. 停止组件...")
        data_ingestion.running = False
        yolo_detection.running = False
        reid_collector.running = False
        
        # 等待线程结束
        for thread in threads:
            thread.join(timeout=2)
        
        # 分析结果
        print("6. 分析结果...")
        results = reid_collector.get_results()
        analysis = analyze_reid_results(results)
        
        print(f"\n结果分析:")
        print(f"  总ReID结果数: {analysis.get('total_results', 0)}")
        print(f"  涉及摄像头: {analysis.get('cameras_seen', [])}")
        print(f"  唯一全局ID数: {analysis.get('unique_global_ids', 0)}")
        print(f"  跨摄像头轨迹: {analysis.get('cross_camera_tracks', 0)}")
        
        # 详细分析
        if 'global_id_distribution' in analysis:
            print(f"\n全局ID分布:")
            for global_id, cameras in analysis['global_id_distribution'].items():
                print(f"  Global ID {global_id}: {list(cameras)}")
        
        # 评价
        success_criteria = {
            "has_results": analysis.get('total_results', 0) > 0,
            "multiple_cameras": len(analysis.get('cameras_seen', [])) >= 2,
            "reasonable_global_ids": analysis.get('unique_global_ids', 0) <= 5,  # 不应该有太多ID
            "has_cross_camera": analysis.get('cross_camera_tracks', 0) > 0
        }
        
        print(f"\n成功标准:")
        for criterion, passed in success_criteria.items():
            status = "✅ 通过" if passed else "❌ 失败"
            print(f"  {criterion}: {status}")
        
        overall_success = all(success_criteria.values())
        print(f"\n总体评价: {'🎉 系统集成成功!' if overall_success else '⚠️ 需要调优'}")
        
        if overall_success:
            print("\n建议:")
            print("1. ReID功能正常，可以继续前端集成")
            print("2. 检查实际视频数据的效果")
            print("3. 根据需要调整阈值参数")
        
        # 停止ReID服务
        reid_service.stop()
        
        # 停止代理
        proxy.stop()
        
        return overall_success
        
    except Exception as e:
        print(f"集成测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        zmq_context.term()
        if 'proxy' in locals():
            proxy.stop()

def main():
    """主函数"""
    print("OSNet ReID系统集成测试")
    print("=" * 50)
    
    # 运行测试
    success = asyncio.run(test_system_integration())
    
    print("\n" + "=" * 50)
    if success:
        print("🎉 OSNet ReID集成测试成功!")
        print("\n下一步:")
        print("1. 启动完整系统 (python run_all.py)")
        print("2. 检查前端全局ID显示")
        print("3. 使用实际视频数据验证")
    else:
        print("⚠️ 集成测试需要调优")
        print("\n建议:")
        print("1. 检查ReID阈值设置")
        print("2. 验证特征提取质量")
        print("3. 调试全局轨迹关联逻辑")

if __name__ == "__main__":
    main()