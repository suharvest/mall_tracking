"""摄像头视频流采集模块"""

import asyncio
import time
import threading
from typing import Dict, Optional, Tuple, Any
import cv2
import numpy as np
import zmq
import msgpack
from dataclasses import dataclass
from pathlib import Path

from ..utils import get_logger, config_manager, Timer, FPSCounter, MetricsLogger
from ..utils.zmq_utils import create_pub_socket


@dataclass
class FrameData:
    """帧数据结构"""
    camera_id: str
    timestamp: float
    frame_number: int
    jpeg_data: bytes
    width: int
    height: int
    fps: float


class FrameGrabber:
    """单个摄像头帧采集器"""
    
    def __init__(
        self,
        camera_id: str,
        rtsp_url: str,
        target_fps: int = 10,
        roi: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
        max_retries: int = 5,
        retry_delay: float = 2.0,
        loop: bool = False
    ):
        self.camera_id = camera_id
        self.rtsp_url = rtsp_url
        self.target_fps = target_fps
        self.roi = roi
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.loop = loop
        
        self.logger = get_logger(f"frame_grab.{camera_id}")
        self.metrics_logger = MetricsLogger(f"frame_grab.{camera_id}")
        self.fps_counter = FPSCounter(window_size=30)
        
        self.cap: Optional[cv2.VideoCapture] = None
        self.running = False
        self.connected = False
        self.frame_number = 0
        self.last_frame_time = 0.0
        
        # 性能监控
        self.error_count = 0
        self.total_frames = 0
        
    def connect(self) -> bool:
        """连接摄像头"""
        try:
            self.logger.info(f"连接摄像头: {self.rtsp_url}")
            
            # 创建VideoCapture
            self.cap = cv2.VideoCapture(self.rtsp_url)
            
            # 设置缓冲区大小
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            # 设置FPS
            self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            
            # 对于视频文件，跳转到中间部分增加检测到人的概率
            if not self.rtsp_url.startswith("rtsp://"):
                total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if total_frames > 100:  # 只对有足够帧数的视频跳转
                    middle_frame = total_frames // 3  # 跳转到1/3处
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
                    self.logger.info(f"视频文件初始跳转到第{middle_frame}帧 (总帧数:{total_frames})")
            
            # 测试连接
            ret, frame = self.cap.read()
            if not ret or frame is None:
                raise RuntimeError("无法读取帧")
            
            # 记录视频信息
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            
            self.logger.info(
                f"摄像头连接成功: {width}x{height}@{actual_fps}fps"
            )
            
            self.connected = True
            self.error_count = 0
            return True
            
        except Exception as e:
            self.logger.error(f"连接摄像头失败: {e}")
            if self.cap:
                self.cap.release()
                self.cap = None
            self.connected = False
            return False
    
    def disconnect(self) -> None:
        """断开连接"""
        if self.cap:
            self.cap.release()
            self.cap = None
        self.connected = False
        self.logger.info("摄像头已断开")
    
    def grab_frame(self) -> Optional[FrameData]:
        """抓取一帧"""
        if not self.connected or not self.cap:
            return None
        
        try:
            with Timer() as timer:
                ret, frame = self.cap.read()
                
            if not ret or frame is None:
                # 如果是视频文件且支持循环播放，重新开始
                if self.loop and not self.rtsp_url.startswith("rtsp://"):
                    self.logger.info(f"视频结束，重新循环播放: {self.camera_id}")
                    # 重新创建VideoCapture对象，确保正确重置
                    self.cap.release()
                    self.cap = cv2.VideoCapture(self.rtsp_url)
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
                    
                    # 跳转到视频中间部分，增加检测到人的概率
                    total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    if total_frames > 100:  # 只对有足够帧数的视频跳转
                        middle_frame = total_frames // 3  # 跳转到1/3处
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
                        self.logger.info(f"视频重新播放，跳转到第{middle_frame}帧 (总帧数:{total_frames})")
                    
                    ret, frame = self.cap.read()
                    
                    if ret and frame is not None:
                        self.logger.info(f"循环播放重置成功: {self.camera_id}")
                    else:
                        self.logger.error(f"循环播放重置失败: {self.camera_id}")
                        
                if not ret or frame is None:
                    self.error_count += 1
                    self.logger.warning("读取帧失败")
                    return None
            
            # ROI裁剪
            if self.roi:
                x1, y1 = self.roi[0]
                x2, y2 = self.roi[1]
                frame = frame[y1:y2, x1:x2]
            
            # 编码为JPEG，使用更高的质量以保留细节
            encode_param = [cv2.IMWRITE_JPEG_QUALITY, 80]
            ret, jpeg_buffer = cv2.imencode('.jpg', frame, encode_param)
            
            if not ret:
                self.error_count += 1
                self.logger.warning("JPEG编码失败")
                return None
            
            # 创建帧数据
            current_time = time.time()
            frame_data = FrameData(
                camera_id=self.camera_id,
                timestamp=current_time,
                frame_number=self.frame_number,
                jpeg_data=jpeg_buffer.tobytes(),
                width=frame.shape[1],
                height=frame.shape[0],
                fps=self.fps_counter.fps
            )
            
            self.frame_number += 1
            self.total_frames += 1
            self.fps_counter.tick()
            self.last_frame_time = current_time
            
            # 记录性能指标
            if self.frame_number % 30 == 0:  # 每30帧记录一次
                queue_lag = (current_time - self.last_frame_time) * 1000
                self.metrics_logger.log_fps(
                    self.camera_id,
                    self.fps_counter.fps,
                    queue_lag
                )
            
            return frame_data
            
        except Exception as e:
            self.error_count += 1
            self.logger.error(f"抓取帧异常: {e}")
            return None
    
    def auto_reconnect(self) -> bool:
        """自动重连"""
        for attempt in range(self.max_retries):
            self.logger.info(f"尝试重连 ({attempt + 1}/{self.max_retries})")
            
            self.disconnect()
            time.sleep(self.retry_delay * (attempt + 1))
            
            if self.connect():
                return True
        
        self.logger.error("重连失败，达到最大重试次数")
        return False
    
    def get_error_rate(self) -> float:
        """获取错误率"""
        if self.total_frames == 0:
            return 0.0
        return self.error_count / self.total_frames


class CameraIngestor:
    """多摄像头采集器"""
    
    def __init__(self):
        self.logger = get_logger("camera_ingestor")
        
        # ZMQ发布器 - 通过辅助函数创建，连接到代理前端
        self.zmq_context = zmq.Context()
        self.zmq_socket = create_pub_socket(self.zmq_context)
        
        # 摄像头管理
        self.grabbers: Dict[str, FrameGrabber] = {}
        self.threads: Dict[str, threading.Thread] = {}
        self.running = False
        
        # 性能监控
        self.stats_timer = time.time()
        
    def setup_cameras(self) -> None:
        """设置摄像头"""
        camera_config = config_manager.camera_config
        cameras = camera_config.get("cameras", {})
        
        for camera_id, config in cameras.items():
            self.logger.info(f"设置摄像头: {camera_id}")
            
            # 解析ROI
            roi = None
            if "roi" in config and config["roi"]:
                roi_data = config["roi"]
                roi = (tuple(roi_data[0]), tuple(roi_data[1]))
            
            # 创建采集器
            grabber = FrameGrabber(
                camera_id=camera_id,
                rtsp_url=config["url"],
                target_fps=5,
                roi=roi,
                loop=config.get("loop", False)
            )
            
            self.grabbers[camera_id] = grabber
    
    def start(self) -> None:
        """启动采集"""
        self.logger.info("启动摄像头采集器")
        
        # BIND操作已由zmq_utils处理，此处无需操作
        self.logger.info(f"发布器已连接到ZMQ代理前端")
        
        # 设置摄像头
        self.setup_cameras()
        
        # 连接所有摄像头
        for camera_id, grabber in self.grabbers.items():
            if not grabber.connect():
                self.logger.error(f"摄像头 {camera_id} 连接失败")
        
        # 启动采集线程
        self.running = True
        for camera_id, grabber in self.grabbers.items():
            if grabber.connected:
                thread = threading.Thread(
                    target=self._grab_loop,
                    args=(camera_id,),
                    daemon=True
                )
                thread.start()
                self.threads[camera_id] = thread
        
        # 启动统计线程
        stats_thread = threading.Thread(
            target=self._stats_loop,
            daemon=True
        )
        stats_thread.start()
        
        self.logger.info("摄像头采集器已启动")
    
    def stop(self) -> None:
        """停止采集"""
        self.logger.info("停止摄像头采集器")
        
        self.running = False
        
        # 等待所有线程结束
        for thread in self.threads.values():
            thread.join(timeout=5.0)
        
        # 断开所有摄像头
        for grabber in self.grabbers.values():
            grabber.disconnect()
        
        # 关闭ZMQ
        self.zmq_socket.close()
        self.zmq_context.term()
        
        self.logger.info("摄像头采集器已停止")
    
    def _grab_loop(self, camera_id: str) -> None:
        """单个摄像头采集循环"""
        grabber = self.grabbers[camera_id]
        target_interval = 1.0 / grabber.target_fps
        consecutive_errors = 0
        
        self.logger.info(f"启动摄像头 {camera_id} 采集循环")
        
        while self.running:
            try:
                loop_start = time.time()
                
                # 检查连接状态
                if not grabber.connected:
                    self.logger.warning(f"摄像头 {camera_id} 未连接，尝试重连")
                    if not grabber.auto_reconnect():
                        self.logger.error(f"摄像头 {camera_id} 重连失败，等待重试")
                        time.sleep(5.0)
                        continue
                    self.logger.info(f"摄像头 {camera_id} 重连成功")
                
                # 抓取帧
                frame_data = grabber.grab_frame()
                if frame_data:
                    # 发送到ZMQ
                    self._send_frame(frame_data)
                    consecutive_errors = 0  # 重置错误计数
                else:
                    consecutive_errors += 1
                    self.logger.warning(f"摄像头 {camera_id} 抓取帧失败，连续错误: {consecutive_errors}")
                    
                    # 连续错误过多时重连
                    if consecutive_errors >= 10:
                        self.logger.error(f"摄像头 {camera_id} 连续错误过多，强制重连")
                        grabber.connected = False
                        consecutive_errors = 0
                        continue
                
                # 控制帧率
                elapsed = time.time() - loop_start
                sleep_time = target_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                    
            except Exception as e:
                self.logger.error(f"摄像头 {camera_id} 采集循环异常: {e}")
                consecutive_errors += 1
                time.sleep(1.0)
                
                # 异常过多时退出循环
                if consecutive_errors >= 20:
                    self.logger.error(f"摄像头 {camera_id} 异常过多，停止采集")
                    break
        
        self.logger.info(f"摄像头 {camera_id} 采集循环结束")
    
    def _send_frame(self, frame_data: FrameData) -> None:
        """发送帧数据到ZMQ"""
        try:
            # 序列化数据 - 使用二进制安全格式
            data = {
                "camera_id": frame_data.camera_id,
                "timestamp": frame_data.timestamp,
                "frame_number": frame_data.frame_number,
                "jpeg_data": frame_data.jpeg_data,
                "width": frame_data.width,
                "height": frame_data.height,
                "fps": frame_data.fps
            }
            
            # 使用严格模式避免msgpack错误
            packed_data = msgpack.packb(data, use_bin_type=True)
            
            # 发送 (topic + data) - 使用统一的topic格式
            topic = f"frames.{frame_data.camera_id}".encode()
            self.zmq_socket.send_multipart([topic, packed_data], zmq.NOBLOCK)
            
        except zmq.Again:
            # 发送队列满，丢弃帧
            self.logger.warning(f"ZMQ队列满，丢弃帧: {frame_data.camera_id}")
        except Exception as e:
            self.logger.error(f"发送帧失败: {e}")
    
    def _stats_loop(self) -> None:
        """统计循环"""
        while self.running:
            time.sleep(10.0)  # 每10秒记录一次统计
            
            for camera_id, grabber in self.grabbers.items():
                if grabber.connected:
                    stats = {
                        "camera": camera_id,
                        "fps": grabber.fps_counter.fps,
                        "frames": grabber.total_frames,
                        "errors": grabber.error_count,
                        "error_rate": grabber.get_error_rate()
                    }
                    self.logger.info(f"摄像头统计: {stats}")


async def main() -> None:
    """主函数"""
    from ..utils import setup_logging
    
    # 设置日志
    env_config = config_manager.env_config
    setup_logging(env_config.get("log_level", "INFO"))
    
    # 创建采集器 - 无需传入ZMQ URI
    ingestor = CameraIngestor()
    
    try:
        ingestor.start()
        
        # 保持运行
        while True:
            await asyncio.sleep(1.0)
            
    except KeyboardInterrupt:
        print("\n收到停止信号")
    finally:
        ingestor.stop()


if __name__ == "__main__":
    asyncio.run(main())
