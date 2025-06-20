"""ZMQ代理/转发器模块 - 解决ZMQ通信冲突"""

import asyncio
import time
import threading
import signal
import sys
from typing import Dict, Set, Optional
import zmq
import msgpack
from collections import defaultdict, deque

from ..utils import get_logger, config_manager


class ZMQProxy:
    """ZMQ代理服务器 - 中央消息转发器"""
    
    def __init__(
        self,
        frontend_uri: str = "ipc:///tmp/mall_frontend.zmq",
        backend_uri: str = "ipc:///tmp/mall_backend.zmq",
        stats_interval: float = 10.0
    ):
        self.frontend_uri = frontend_uri  # 发布者连接端点
        self.backend_uri = backend_uri    # 订阅者连接端点
        self.stats_interval = stats_interval
        
        self.logger = get_logger("zmq_proxy")
        
        # ZMQ上下文和套接字
        self.context = zmq.Context()
        self.frontend_socket: Optional[zmq.Socket] = None  # XSUB - 从发布者接收
        self.backend_socket: Optional[zmq.Socket] = None   # XPUB - 向订阅者转发
        
        # 统计信息
        self.message_count = 0
        self.bytes_transferred = 0
        self.topic_stats: Dict[str, int] = defaultdict(int)
        self.recent_messages = deque(maxlen=100)
        
        # 控制标志
        self.running = False
        self.proxy_thread: Optional[threading.Thread] = None
        self.stats_thread: Optional[threading.Thread] = None
        
        # 活跃的发布者和订阅者
        self.active_publishers: Set[str] = set()
        self.active_subscribers: Set[str] = set()
        
    def start(self) -> None:
        """启动代理服务"""
        self.logger.info("启动ZMQ代理服务")
        
        try:
            # 创建套接字
            self.frontend_socket = self.context.socket(zmq.XSUB)
            self.backend_socket = self.context.socket(zmq.XPUB)
            
            # 绑定端点
            self.frontend_socket.bind(self.frontend_uri)
            self.backend_socket.bind(self.backend_uri)
            
            self.logger.info(f"前端（发布者）端点: {self.frontend_uri}")
            self.logger.info(f"后端（订阅者）端点: {self.backend_uri}")
            
            # 设置高水位标记以防止消息堆积
            self.frontend_socket.set_hwm(1000)
            self.backend_socket.set_hwm(1000)
            
            # 启动代理线程
            self.running = True
            self.proxy_thread = threading.Thread(
                target=self._proxy_loop,
                daemon=True
            )
            self.proxy_thread.start()
            
            # 启动统计线程
            self.stats_thread = threading.Thread(
                target=self._stats_loop,
                daemon=True
            )
            self.stats_thread.start()
            
            self.logger.info("ZMQ代理服务已启动")
            
        except Exception as e:
            self.logger.error(f"启动代理服务失败: {e}")
            self.stop()
            raise
    
    def stop(self) -> None:
        """停止代理服务"""
        self.logger.info("停止ZMQ代理服务")
        
        self.running = False
        
        # 等待线程结束
        if self.proxy_thread:
            self.proxy_thread.join(timeout=5.0)
        
        if self.stats_thread:
            self.stats_thread.join(timeout=2.0)
        
        # 关闭套接字
        if self.frontend_socket:
            self.frontend_socket.close()
        if self.backend_socket:
            self.backend_socket.close()
        
        # 终止上下文
        self.context.term()
        
        self.logger.info("ZMQ代理服务已停止")
    
    def _proxy_loop(self) -> None:
        """代理循环 - 转发消息"""
        poller = zmq.Poller()
        poller.register(self.frontend_socket, zmq.POLLIN)
        poller.register(self.backend_socket, zmq.POLLIN)
        
        self.logger.info("代理循环已启动")
        
        while self.running:
            try:
                sockets = dict(poller.poll(timeout=1000))  # 1秒超时
                
                # 处理来自发布者的消息
                if self.frontend_socket in sockets:
                    try:
                        # 接收多部分消息
                        message = self.frontend_socket.recv_multipart(zmq.NOBLOCK)
                        
                        if len(message) >= 2:
                            topic = message[0]
                            data = message[1]
                            
                            # 记录统计
                            topic_str = topic.decode('utf-8', errors='ignore')
                            self.topic_stats[topic_str] += 1
                            self.message_count += 1
                            self.bytes_transferred += len(data)
                            
                            # 记录最近消息
                            self.recent_messages.append({
                                'timestamp': time.time(),
                                'topic': topic_str,
                                'size': len(data),
                                'direction': 'frontend->backend'
                            })
                            
                            # 转发到后端
                            self.backend_socket.send_multipart(message, zmq.NOBLOCK)
                            
                    except zmq.Again:
                        continue
                    except Exception as e:
                        self.logger.warning(f"处理前端消息失败: {e}")
                
                # 处理来自订阅者的订阅信息
                if self.backend_socket in sockets:
                    try:
                        # 接收订阅/取消订阅消息
                        message = self.backend_socket.recv_multipart(zmq.NOBLOCK)
                        
                        # 转发到前端
                        self.frontend_socket.send_multipart(message, zmq.NOBLOCK)
                        
                        # 记录订阅变化
                        if len(message) >= 1:
                            sub_info = message[0]
                            if len(sub_info) > 0:
                                if sub_info[0:1] == b'\x01':  # 订阅
                                    topic = sub_info[1:].decode('utf-8', errors='ignore')
                                    self.active_subscribers.add(topic)
                                    self.logger.debug(f"新订阅: {topic}")
                                elif sub_info[0:1] == b'\x00':  # 取消订阅
                                    topic = sub_info[1:].decode('utf-8', errors='ignore')
                                    self.active_subscribers.discard(topic)
                                    self.logger.debug(f"取消订阅: {topic}")
                        
                    except zmq.Again:
                        continue
                    except Exception as e:
                        self.logger.warning(f"处理后端消息失败: {e}")
                        
            except Exception as e:
                self.logger.error(f"代理循环异常: {e}")
                time.sleep(0.1)
        
        self.logger.info("代理循环已结束")
    
    def _stats_loop(self) -> None:
        """统计循环"""
        while self.running:
            time.sleep(self.stats_interval)
            
            if self.message_count > 0:
                # 计算速率
                avg_msg_size = self.bytes_transferred / self.message_count
                
                stats = {
                    "total_messages": self.message_count,
                    "total_bytes": self.bytes_transferred,
                    "avg_message_size": avg_msg_size,
                    "active_topics": len(self.topic_stats),
                    "active_subscribers": len(self.active_subscribers),
                    "top_topics": dict(sorted(
                        self.topic_stats.items(), 
                        key=lambda x: x[1], 
                        reverse=True
                    )[:5])
                }
                
                self.logger.info(f"代理统计: {stats}")
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            "message_count": self.message_count,
            "bytes_transferred": self.bytes_transferred,
            "topic_stats": dict(self.topic_stats),
            "active_subscribers": list(self.active_subscribers),
            "recent_messages": list(self.recent_messages)[-10:],  # 最近10条
            "running": self.running
        }


class ZMQProxyService:
    """ZMQ代理服务包装器"""
    
    def __init__(self):
        self.proxy: Optional[ZMQProxy] = None
        self.logger = get_logger("zmq_proxy_service")
    
    def start_service(self) -> None:
        """启动服务"""
        try:
            # 从配置获取URI
            env_config = config_manager.env_config
            
            # 使用新的前后端分离URI
            frontend_uri = "ipc:///tmp/mall_frontend.zmq"  # 发布者连接
            backend_uri = "ipc:///tmp/mall_backend.zmq"    # 订阅者连接
            
            self.proxy = ZMQProxy(
                frontend_uri=frontend_uri,
                backend_uri=backend_uri
            )
            
            self.proxy.start()
            
            # 设置信号处理
            def signal_handler(signum, frame):
                self.logger.info(f"接收到信号 {signum}")
                self.stop_service()
                sys.exit(0)
            
            signal.signal(signal.SIGINT, signal_handler)
            signal.signal(signal.SIGTERM, signal_handler)
            
            self.logger.info("ZMQ代理服务已启动，按Ctrl+C停止")
            
            # 保持运行
            try:
                while self.proxy and self.proxy.running:
                    time.sleep(1.0)
            except KeyboardInterrupt:
                self.logger.info("接收到中断信号")
            
        except Exception as e:
            self.logger.error(f"启动代理服务失败: {e}")
        finally:
            self.stop_service()
    
    def stop_service(self) -> None:
        """停止服务"""
        if self.proxy:
            self.proxy.stop()
            self.proxy = None


async def main():
    """主函数"""
    from ..utils import setup_logging
    
    # 设置日志
    env_config = config_manager.env_config
    setup_logging(env_config.get("log_level", "INFO"))
    
    # 启动代理服务
    service = ZMQProxyService()
    service.start_service()


if __name__ == "__main__":
    asyncio.run(main())