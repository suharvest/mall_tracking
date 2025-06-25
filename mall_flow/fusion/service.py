"""多摄像头融合服务"""

import asyncio
import time
import threading
from typing import List, Dict, Optional, Any
import zmq
import msgpack
import numpy as np

from .core import MultiCameraFusion
from .types import CameraObservation, FusedTrack
from ..utils import get_logger, config_manager, MetricsLogger
from ..utils.zmq_utils import create_pub_socket, create_sub_socket


class FusionService:
    """多摄像头融合服务"""
    
    def __init__(self):
        self.logger = get_logger("fusion_service")
        self.metrics_logger = MetricsLogger("fusion_service")
        
        # ZMQ setup
        self.zmq_context = zmq.Context()
        
        # 订阅已投影的坐标数据
        self.subscriber = create_sub_socket(self.zmq_context, ["projection."])
        
        # 发布融合结果
        self.publisher = create_pub_socket(self.zmq_context)
        
        # 融合核心
        self.fusion_core = MultiCameraFusion()
        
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
            self.logger.info("开始运行异步融合循环")
            loop.run_until_complete(self._async_fusion_loop())
        except Exception as e:
            self.logger.error(f"融合循环发生错误: {e}", exc_info=True)
        finally:
            loop.close()
            self.logger.info("融合循环已关闭")
            
    def _parse_projection_data(self, data: Dict) -> List[CameraObservation]:
        """解析投影数据为观测对象"""
        observations = []
        try:
            camera_id = data.get('camera_id', 'unknown')
            projections = data.get('projections', [])
            
            for proj in projections:
                world_pos = proj.get("world_position")
                if world_pos is None:
                    continue

                bbox_tuple = tuple(proj.get("bbox", (0,0,0,0)))
                obs = CameraObservation(
                    camera_id=camera_id,
                    local_track_id=proj.get("local_track_id", -1),
                    global_id=proj.get("global_id", -1),
                    bbox=bbox_tuple,
                    image_point=((bbox_tuple[0] + bbox_tuple[2]) / 2, bbox_tuple[3]),
                    world_position=np.array(world_pos),
                    confidence=proj.get("confidence", 0.0),
                    timestamp=proj.get("timestamp", time.time()),
                    reid_feature=None
                )
                observations.append(obs)
            
            return observations
        except Exception as e:
            self.logger.warning(f"解析投影数据失败: {e}", exc_info=True)
            
        return observations

    async def _async_fusion_loop(self):
        """异步融合循环"""
        # 启动数据接收任务
        receive_task = asyncio.create_task(self._receive_observations())
        
        # 启动融合处理任务
        fusion_task = asyncio.create_task(self._process_fusion())
        
        # 启动统计报告任务
        stats_task = asyncio.create_task(self._report_stats())
        
        try:
            await asyncio.gather(receive_task, fusion_task, stats_task)
        except Exception as e:
            self.logger.error(f"异步融合循环错误: {e}", exc_info=True)
    
    async def _receive_observations(self):
        """接收观测数据"""
        while self.running:
            try:
                if self.subscriber.poll(timeout=100):
                    message_parts = self.subscriber.recv_multipart()
                    
                    # ZMQ代理可能添加额外的帧，取最后两个
                    if len(message_parts) < 2:
                        self.logger.warning(f"收到格式错误的消息，部分数: {len(message_parts)}")
                        continue
                    
                    topic = message_parts[-2]
                    payload = message_parts[-1]
                    
                    try:
                        data = msgpack.unpackb(payload, raw=False, strict_map_key=False)
                        observations = self._parse_projection_data(data)
                        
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
                    await asyncio.sleep(0.01)
                    
            except Exception as e:
                self.logger.error(f"接收观测数据时发生错误: {e}")
                await asyncio.sleep(0.1)
    
    async def _process_fusion(self):
        """处理融合任务"""
        observations_batch = []
        
        while self.running:
            try:
                current_time = time.time()
                
                # 收集观测数据
                batch_size = 0
                max_batch_size = 50
                timeout = 0.01
                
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
                
                if (observations_batch and 
                    current_time - self.last_fusion_time >= self.fusion_interval):
                    
                    start_time = time.time()
                    
                    fused_tracks = await self.fusion_core.process_observations(observations_batch)
                    
                    fusion_time = time.time() - start_time
                    
                    if fused_tracks:
                        await self._publish_fused_tracks(fused_tracks)
                    
                    self.stats['total_fusions'] += 1
                    self.stats['avg_fusion_time_ms'] = (
                        self.stats['avg_fusion_time_ms'] * 0.9 + 
                        fusion_time * 1000 * 0.1
                    )
                    self.stats['active_tracks'] = len(fused_tracks)
                    
                    self.last_fusion_time = current_time
                    observations_batch.clear()
                    
                    self.logger.debug(f"融合完成: {len(fused_tracks)} 轨迹，耗时 {fusion_time*1000:.1f}ms")
                
                await asyncio.sleep(0.01)
                
            except Exception as e:
                self.logger.error(f"融合处理错误: {e}", exc_info=True)
                await asyncio.sleep(0.1)
    
    async def _publish_fused_tracks(self, fused_tracks: List[FusedTrack]):
        """发布融合轨迹结果"""
        try:
            fusion_message = {
                "timestamp": time.time(),
                "global_tracks": [],
                "fusion_stats": self.fusion_core.get_fusion_stats()
            }
            
            for track in fused_tracks:
                track_data = {
                    "global_id": track.global_id,
                    "state": track.state,
                    "observations": track.observations,
                    "fusion_info": track.fusion_info,
                    "trajectory": track.trajectory,
                    "attributes": track.attributes,
                    "active": track.state.get("active", True), # Add active flag
                    "camera_id": list(track.observations.keys())[0] if track.observations else None,
                }
                fusion_message["global_tracks"].append(track_data)
            
            topic = "fusion.global_tracks"
            payload = msgpack.packb(fusion_message, use_bin_type=True, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o)
            
            self.publisher.send_multipart([topic.encode(), payload])
            
            self.logger.info(f"发布融合结果到 {topic}: {len(fused_tracks)} 轨迹, 消息大小: {len(payload)} bytes")
            
        except Exception as e:
            self.logger.error(f"发布融合结果失败: {e}", exc_info=True)
    
    async def _report_stats(self):
        """定期报告统计信息"""
        last_report_time = time.time()
        last_observation_count = 0
        
        while self.running:
            try:
                await asyncio.sleep(10)
                
                current_time = time.time()
                time_diff = current_time - last_report_time
                if time_diff == 0: 
                    continue

                observation_diff = self.stats['total_observations'] - last_observation_count
                self.stats['observations_per_second'] = observation_diff / time_diff
                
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
    
    fusion_service = FusionService()
    
    def signal_handler(signum, frame):
        print(f"\n收到信号 {signum}，正在停止融合服务...")
        fusion_service.stop()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        fusion_service.start()
        print("多摄像头融合服务已启动，按 Ctrl+C 停止")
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
