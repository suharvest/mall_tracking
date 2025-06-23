"""多摄像头融合服务"""

import asyncio
import time
import threading
import json
import os
from typing import List, Dict, Optional, Any
import zmq
import msgpack
import numpy as np
import cv2

from .core import MultiCameraFusion
from .types import CameraObservation, FusedTrack
from ..utils import get_logger, config_manager, Timer, MetricsLogger
from ..utils.zmq_utils import create_pub_socket, create_sub_socket


class FusionService:
    """多摄像头融合服务"""
    
    def __init__(self):
        self.logger = get_logger("fusion_service")
        self.metrics_logger = MetricsLogger("fusion_service")
        
        # ZMQ setup
        self.zmq_context = zmq.Context()
        
        # 订阅轨迹数据
        self.subscriber = create_sub_socket(self.zmq_context, ["tracks."])
        
        # 发布融合结果
        self.publisher = create_pub_socket(self.zmq_context)
        
        # 融合核心
        self.fusion_core = MultiCameraFusion()
        
        # 加载单应矩阵
        self.homography_matrices = self._load_homography_matrices()
        
        # 运行控制
        self.running = False
        self.fusion_thread: Optional[threading.Thread] = None
        
        # 数据缓冲
        self.observation_queue = asyncio.Queue(maxsize=1000)
        self.last_fusion_time = 0
        self.fusion_interval = 0.1  # 100ms融合间隔
        
        # 统计信息
        self.stats = {
            'total_observations': 0,
            'total_fusions': 0,
            'avg_fusion_time_ms': 0.0,
            'active_tracks': 0,
            'observations_per_second': 0.0
        }
        
        self.logger.info("多摄像头融合服务已初始化")
    
    def _load_homography_matrices(self) -> Dict[str, np.ndarray]:
        """加载所有摄像头的单应矩阵"""
        h_matrices = {}
        camera_ids = config_manager.get_camera_list()
        if not camera_ids:
            self.logger.error("配置文件中未找到任何摄像头信息！")
            return {}

        for cam_id in camera_ids:
            try:
                cam_info = config_manager.get_camera_config(cam_id)
            except ValueError as e:
                self.logger.error(f"无法获取摄像头 {cam_id} 的配置: {e}")
                continue

            if not cam_info:
                self.logger.warning(f"获取摄像头 {cam_id} 的配置信息为空")
                continue
                
            h_path = cam_info.get("homography_path")
            if not h_path:
                self.logger.warning(f"摄像头 {cam_id} 未配置 'homography_path'")
                continue
            
            # 修正：使用绝对路径或正确的相对路径
            full_path = config_manager.get_config_path(h_path)
            
            if not full_path or not os.path.exists(full_path):
                self.logger.error(f"单应矩阵文件不存在: {h_path} (Resolved: {full_path})")
                continue
                
            try:
                with open(full_path, 'r') as f:
                    h_data = json.load(f)
                    h_matrices[cam_id] = np.array(h_data['homography'], dtype=np.float32)
                self.logger.info(f"成功加载摄像头 {cam_id} 的单应矩阵: {full_path}")
            except (IOError, json.JSONDecodeError, KeyError) as e:
                self.logger.error(f"加载或解析单应矩阵文件失败: {full_path}, 错误: {e}")
                
        if not h_matrices:
            self.logger.critical("一个单应矩阵都未能成功加载！系统将无法进行坐标投影。")
            
        return h_matrices
    
    def start(self):
        """启动融合服务"""
        if self.running:
            return
            
        self.running = True
        
        # 启动融合线程
        self.fusion_thread = threading.Thread(target=self._fusion_loop, daemon=True)
        self.fusion_thread.start()
        
        self.logger.info("多摄像头融合服务已启动")
    
    def stop(self):
        """停止融合服务"""
        self.logger.info("正在停止多摄像头融合服务...")
        
        self.running = False
        
        if self.fusion_thread:
            self.fusion_thread.join(timeout=2.0)
        
        # 关闭ZMQ
        self.subscriber.close()
        self.publisher.close()
        self.zmq_context.term()
        
        self.logger.info("多摄像头融合服务已停止")
    
    def _fusion_loop(self):
        """融合主循环"""
        self.logger.info("融合循环已启动")
        
        # 创建异步事件循环
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        try:
            loop.run_until_complete(self._async_fusion_loop())
        except Exception as e:
            self.logger.error(f"融合循环发生错误: {e}", exc_info=True)
        finally:
            loop.close()
    
    async def _async_fusion_loop(self):
        """异步融合循环"""
        last_stats_time = time.time()
        
        # 启动数据接收任务
        receive_task = asyncio.create_task(self._receive_observations())
        
        # 启动融合处理任务
        fusion_task = asyncio.create_task(self._process_fusion())
        
        # 启动统计报告任务
        stats_task = asyncio.create_task(self._report_stats())
        
        try:
            # 等待所有任务
            await asyncio.gather(receive_task, fusion_task, stats_task)
        except Exception as e:
            self.logger.error(f"异步融合循环错误: {e}", exc_info=True)
    
    async def _receive_observations(self):
        """接收观测数据"""
        while self.running:
            try:
                # 非阻塞接收
                if self.subscriber.poll(timeout=100):  # 100ms超时
                    topic, payload = self.subscriber.recv_multipart()
                    topic_str = topic.decode()
                    
                    # 解析数据
                    try:
                        data = msgpack.unpackb(payload, raw=False, strict_map_key=False)
                        
                        # 转换为观测对象
                        observations = self._parse_track_data(topic_str, data)
                        
                        # 添加到队列
                        for obs in observations:
                            try:
                                self.observation_queue.put_nowait(obs)
                                self.stats['total_observations'] += 1
                            except asyncio.QueueFull:
                                self.logger.warning("观测队列已满，丢弃数据")
                                break
                                
                    except Exception as e:
                        self.logger.warning(f"解析观测数据失败: {e}")
                        continue
                
                else:
                    # 短暂休眠避免CPU占用过高
                    await asyncio.sleep(0.01)
                    
            except Exception as e:
                self.logger.error(f"接收观测数据时发生错误: {e}")
                await asyncio.sleep(0.1)
    
    def _parse_track_data(self, topic: str, data: Dict) -> List[CameraObservation]:
        """解析轨迹数据为观测对象"""
        observations = []
        
        try:
            # 从topic中提取camera_id
            camera_id = topic.split('.')[1] if '.' in topic else 'unknown'
            
            # 解析检测数据
            detections = data.get('tracks', [])
            timestamp = data.get('timestamp', time.time())
            
            for detection in detections:
                bbox = detection.get('bbox', [0, 0, 0, 0])
                track_id = detection.get('track_id', -1)
                confidence = detection.get('confidence', 0.0)
                
                # 计算接地点（边界框底部中心）
                image_point = np.array([[(bbox[0] + bbox[2]) / 2, bbox[3]]], dtype=np.float32)
                
                # 使用单应矩阵进行投影
                h_matrix = self.homography_matrices.get(camera_id)
                if h_matrix is not None:
                    world_position_3d = cv2.perspectiveTransform(image_point.reshape(-1, 1, 2), h_matrix)
                    if world_position_3d is not None and world_position_3d.shape[0] > 0:
                        world_position = world_position_3d[0][0]
                    else:
                        self.logger.warning(f"摄像头 {camera_id} 的坐标投影失败")
                        world_position = np.array([-1.0, -1.0]) # 标记为无效位置
                else:
                    self.logger.warning(f"未找到摄像头 {camera_id} 的单应矩阵，无法进行投影")
                    world_position = np.array([-1.0, -1.0])
                
                reid_feature = np.array(detection.get('reid_feature', [])) if detection.get('reid_feature') else None

                # 严格按照 types.py 中的定义创建对象
                obs = CameraObservation(
                    camera_id=camera_id,
                    local_track_id=track_id,
                    bbox=tuple(bbox),
                    image_point=tuple(image_point[0]),
                    world_position=world_position,
                    confidence=confidence,
                    timestamp=timestamp,
                    reid_feature=reid_feature
                )
                self.logger.info(f"FUSION_INPUT: {obs}") # 保留此日志用于调试
                observations.append(obs)
            
            return observations
        except Exception as e:
            self.logger.warning(f"解析轨迹数据失败: {e}")
            
        return observations
    
    async def _process_fusion(self):
        """处理融合任务"""
        observations_batch = []
        
        while self.running:
            try:
                current_time = time.time()
                
                # 收集观测数据
                batch_size = 0
                max_batch_size = 50
                timeout = 0.01  # 10ms
                
                while batch_size < max_batch_size:
                    try:
                        observation = await asyncio.wait_for(
                            self.observation_queue.get(), 
                            timeout=timeout
                        )
                        observations_batch.append(observation)
                        batch_size += 1
                    except asyncio.TimeoutError:
                        break
                
                # 检查是否需要融合
                if (observations_batch and 
                    current_time - self.last_fusion_time >= self.fusion_interval):
                    
                    # 执行融合
                    start_time = time.time()
                    
                    fused_tracks = await self.fusion_core.process_observations(observations_batch)
                    
                    fusion_time = time.time() - start_time
                    
                    # 发布融合结果
                    if fused_tracks:
                        await self._publish_fused_tracks(fused_tracks)
                    
                    # 更新统计
                    self.stats['total_fusions'] += 1
                    self.stats['avg_fusion_time_ms'] = (
                        self.stats['avg_fusion_time_ms'] * 0.9 + 
                        fusion_time * 1000 * 0.1
                    )
                    self.stats['active_tracks'] = len(fused_tracks)
                    
                    self.last_fusion_time = current_time
                    observations_batch.clear()
                    
                    self.logger.debug(f"融合完成: {len(fused_tracks)} 轨迹，耗时 {fusion_time*1000:.1f}ms")
                
                # 短暂休眠
                await asyncio.sleep(0.01)
                
            except Exception as e:
                self.logger.error(f"融合处理错误: {e}", exc_info=True)
                await asyncio.sleep(0.1)
    
    async def _publish_fused_tracks(self, fused_tracks: List[FusedTrack]):
        """发布融合轨迹结果"""
        try:
            # 创建融合结果消息
            fusion_message = {
                "timestamp": time.time(),
                "global_tracks": [],
                "fusion_stats": self.fusion_core.get_fusion_stats()
            }
            
            # 转换轨迹数据
            for track in fused_tracks:
                track_data = {
                    "global_id": track.global_id,
                    "state": track.state,
                    "observations": track.observations,
                    "fusion_info": track.fusion_info,
                    "trajectory": track.trajectory,
                    "attributes": track.attributes
                }
                fusion_message["global_tracks"].append(track_data)
            
            # 发布到ZMQ
            topic = "fusion.global_tracks"
            payload = msgpack.packb(fusion_message, use_bin_type=True)
            
            self.publisher.send_multipart([topic.encode(), payload])
            
            self.logger.debug(f"发布融合结果: {len(fused_tracks)} 轨迹")
            
        except Exception as e:
            self.logger.error(f"发布融合结果失败: {e}", exc_info=True)
    
    async def _report_stats(self):
        """定期报告统计信息"""
        last_report_time = time.time()
        last_observation_count = 0
        
        while self.running:
            try:
                await asyncio.sleep(10)  # 每10秒报告一次
                
                current_time = time.time()
                time_diff = current_time - last_report_time
                
                # 计算观测速率
                observation_diff = self.stats['total_observations'] - last_observation_count
                self.stats['observations_per_second'] = observation_diff / time_diff
                
                # 记录指标
                self.metrics_logger.log_metric("observations_per_second", self.stats['observations_per_second'])
                self.metrics_logger.log_metric("active_tracks", self.stats['active_tracks'])
                self.metrics_logger.log_metric("avg_fusion_time_ms", self.stats['avg_fusion_time_ms'])
                
                self.logger.info(
                    f"融合统计: 观测速率={self.stats['observations_per_second']:.1f}/s, "
                    f"活跃轨迹={self.stats['active_tracks']}, "
                    f"平均融合时间={self.stats['avg_fusion_time_ms']:.1f}ms"
                )
                
                last_report_time = current_time
                last_observation_count = self.stats['total_observations']
                
            except Exception as e:
                self.logger.error(f"统计报告错误: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取服务统计信息"""
        return {
            **self.stats,
            "queue_size": self.observation_queue.qsize(),
            "running": self.running,
            "fusion_core_stats": self.fusion_core.get_fusion_stats()
        }


def main():
    """主函数"""
    import signal
    import sys
    
    # 创建融合服务
    fusion_service = FusionService()
    
    # 信号处理
    def signal_handler(signum, frame):
        print(f"\n收到信号 {signum}，正在停止融合服务...")
        fusion_service.stop()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        # 启动服务
        fusion_service.start()
        
        print("多摄像头融合服务已启动，按 Ctrl+C 停止")
        
        # 保持运行
        while fusion_service.running:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n用户中断，正在停止服务...")
    except Exception as e:
        print(f"服务运行错误: {e}")
    finally:
        fusion_service.stop()


if __name__ == "__main__":
    main()