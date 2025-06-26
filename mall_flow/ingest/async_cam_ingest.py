"""异步摄像头视频流采集模块 - PyAV版本"""

import asyncio
import time
import sys
from typing import Dict, Optional, Tuple, Any, AsyncGenerator
import numpy as np
from dataclasses import dataclass
from pathlib import Path

from ..utils import get_logger, config_manager

try:
    import av
except ImportError:
    print("PyAV not found. Please install: uv add av")
    sys.exit(1)


@dataclass
class AsyncFrameData:
    """异步帧数据结构"""
    camera_id: str
    timestamp: float
    frame_number: int
    frame: np.ndarray  # 直接存储numpy数组而非JPEG
    width: int
    height: int
    fps: float


class AsyncFrameGrabber:
    """异步单摄像头帧采集器 - 基于PyAV"""
    
    def __init__(
        self,
        camera_id: str,
        rtsp_url: str,
        target_fps: int = 10,
        roi: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
        max_retries: int = 5,
        retry_delay: float = 2.0,
        loop: bool = False,
        enable_hwaccel: bool = True
    ):
        self.camera_id = camera_id
        self.rtsp_url = rtsp_url
        self.target_fps = target_fps
        self.roi = roi
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.loop = loop
        self.enable_hwaccel = enable_hwaccel
        
        self.logger = get_logger(f"frame_grabber_{camera_id}")
        self.running = False
        self.container = None
        self.video_stream = None
        
        # 性能统计
        self.frame_count = 0
        self.start_time = time.time()
        self.last_log_time = time.time()
        
    async def __aenter__(self):
        """异步上下文管理器入口"""
        await self.start()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口"""
        await self.stop()
        
    async def start(self):
        """启动视频流"""
        self.logger.info(f"启动摄像头 {self.camera_id}: {self.rtsp_url} @ {self.target_fps}fps")
        
        retry_count = 0
        while retry_count < self.max_retries:
            try:
                # 使用PyAV打开视频流
                self.container = av.open(self.rtsp_url)
                self.video_stream = self.container.streams.video[0]
                
                # 配置硬件解码器
                if self.enable_hwaccel and hasattr(self.video_stream.codec_context, 'options'):
                    # macOS VideoToolbox硬件加速
                    self.video_stream.codec_context.options = {
                        'hwaccel': 'videotoolbox'
                    }
                    self.logger.info(f"启用硬件加速 (VideoToolbox)")
                
                self.running = True
                self.start_time = time.time()
                self.logger.info(f"摄像头 {self.camera_id} 启动成功")
                return
                
            except Exception as e:
                retry_count += 1
                self.logger.error(f"摄像头 {self.camera_id} 启动失败 (尝试 {retry_count}/{self.max_retries}): {e}")
                
                if retry_count < self.max_retries:
                    await asyncio.sleep(self.retry_delay)
                else:
                    raise RuntimeError(f"摄像头 {self.camera_id} 启动失败，已达最大重试次数")
    
    async def stop(self):
        """停止视频流"""
        self.running = False
        
        if self.container:
            try:
                self.container.close()
            except Exception as e:
                self.logger.error(f"关闭视频容器失败: {e}")
            finally:
                self.container = None
                self.video_stream = None
        
        self.logger.info(f"摄像头 {self.camera_id} 已停止")
    
    async def grab_frames(self) -> AsyncGenerator[AsyncFrameData, None]:
        """异步帧生成器"""
        if not self.running or not self.container:
            self.logger.error("视频流未启动")
            return
        
        frame_interval = 1.0 / self.target_fps
        last_frame_time = time.time()
        
        try:
            for frame in self.container.decode(self.video_stream):
                if not self.running:
                    break
                
                current_time = time.time()
                
                # 帧率控制
                if current_time - last_frame_time < frame_interval:
                    continue
                
                # 转换为numpy数组 (BGR格式)
                try:
                    frame_array = frame.to_ndarray(format='bgr24')
                except Exception as e:
                    self.logger.error(f"帧转换失败: {e}")
                    continue
                
                # ROI裁剪
                if self.roi:
                    (x1, y1), (x2, y2) = self.roi
                    frame_array = frame_array[y1:y2, x1:x2]
                
                # 创建帧数据
                frame_data = AsyncFrameData(
                    camera_id=self.camera_id,
                    timestamp=current_time,
                    frame_number=self.frame_count,
                    frame=frame_array,
                    width=frame_array.shape[1],
                    height=frame_array.shape[0],
                    fps=self.target_fps
                )
                
                yield frame_data
                
                self.frame_count += 1
                last_frame_time = current_time
                
                # 定期统计日志
                if current_time - self.last_log_time >= 10.0:
                    elapsed = current_time - self.start_time
                    actual_fps = self.frame_count / elapsed if elapsed > 0 else 0
                    self.logger.info(
                        f"摄像头 {self.camera_id}: {self.frame_count} 帧, "
                        f"实际FPS: {actual_fps:.2f}, 目标FPS: {self.target_fps}"
                    )
                    self.last_log_time = current_time
                    
                # 让出控制权给其他协程
                await asyncio.sleep(0)
                
        except Exception as e:
            self.logger.error(f"帧采集异常: {e}", exc_info=True)
        finally:
            await self.stop()


class AsyncCameraIngest:
    """异步多摄像头采集服务"""
    
    def __init__(self):
        self.logger = get_logger("async_cam_ingest")
        self.grabbers: Dict[str, AsyncFrameGrabber] = {}
        self.tasks: Dict[str, asyncio.Task] = {}
        self.running = False
        
        # 加载摄像头配置
        self.camera_config = config_manager.get_cameras_config()
        self.logger.info(f"加载了 {len(self.camera_config)} 个摄像头配置")
    
    async def start_camera(self, camera_id: str, config: Dict[str, Any]) -> bool:
        """启动单个摄像头"""
        try:
            grabber = AsyncFrameGrabber(
                camera_id=camera_id,
                rtsp_url=config["url"],
                target_fps=config.get("fps", 10),
                roi=config.get("roi"),
                loop=config.get("loop", False)
            )
            
            await grabber.start()
            self.grabbers[camera_id] = grabber
            
            # 创建帧采集任务
            task = asyncio.create_task(
                self._frame_collection_task(camera_id, grabber),
                name=f"camera_{camera_id}"
            )
            self.tasks[camera_id] = task
            
            self.logger.info(f"摄像头 {camera_id} 启动成功")
            return True
            
        except Exception as e:
            self.logger.error(f"启动摄像头 {camera_id} 失败: {e}")
            return False
    
    async def _frame_collection_task(self, camera_id: str, grabber: AsyncFrameGrabber):
        """帧采集任务"""
        try:
            async for frame_data in grabber.grab_frames():
                if not self.running:
                    break
                
                # 这里可以添加帧处理逻辑
                # 在异步流水线中，帧直接通过队列传递
                await self._process_frame(frame_data)
                
        except Exception as e:
            self.logger.error(f"摄像头 {camera_id} 采集任务异常: {e}", exc_info=True)
        finally:
            self.logger.info(f"摄像头 {camera_id} 采集任务结束")
    
    async def _process_frame(self, frame_data: AsyncFrameData):
        """处理单帧数据"""
        # 在异步流水线架构中，这个方法由流水线管理器调用
        # 这里只是占位符
        pass
    
    async def start_all_cameras(self):
        """启动所有摄像头"""
        self.running = True
        self.logger.info("启动所有摄像头...")
        
        started_count = 0
        for camera_id, config in self.camera_config.items():
            if await self.start_camera(camera_id, config):
                started_count += 1
        
        self.logger.info(f"成功启动 {started_count}/{len(self.camera_config)} 个摄像头")
        return started_count > 0
    
    async def stop_all_cameras(self):
        """停止所有摄像头"""
        self.running = False
        self.logger.info("停止所有摄像头...")
        
        # 取消所有任务
        for camera_id, task in self.tasks.items():
            task.cancel()
        
        # 等待任务完成
        if self.tasks:
            await asyncio.gather(*self.tasks.values(), return_exceptions=True)
        
        # 停止所有采集器
        for camera_id, grabber in self.grabbers.items():
            try:
                await grabber.stop()
            except Exception as e:
                self.logger.error(f"停止摄像头 {camera_id} 失败: {e}")
        
        self.grabbers.clear()
        self.tasks.clear()
        
        self.logger.info("所有摄像头已停止")
    
    async def get_frame_generator(self, camera_id: str) -> Optional[AsyncGenerator[AsyncFrameData, None]]:
        """获取指定摄像头的帧生成器"""
        if camera_id in self.grabbers:
            return self.grabbers[camera_id].grab_frames()
        return None
    
    async def __aenter__(self):
        """异步上下文管理器入口"""
        await self.start_all_cameras()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口"""
        await self.stop_all_cameras()


# 便利函数
async def create_async_camera_service() -> AsyncCameraIngest:
    """创建异步摄像头服务"""
    service = AsyncCameraIngest()
    await service.start_all_cameras()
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
    logger = get_logger("test_async_ingest")
    
    logger.info("🎬 测试异步摄像头采集")
    
    try:
        async with AsyncCameraIngest() as ingest:
            logger.info("异步摄像头服务已启动，运行30秒...")
            await asyncio.sleep(30)
            
    except KeyboardInterrupt:
        logger.info("收到中断信号")
    except Exception as e:
        logger.error(f"测试异常: {e}", exc_info=True)
    
    logger.info("测试完成")


if __name__ == "__main__":
    asyncio.run(main())