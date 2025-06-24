"""ZMQ辅助工具 - 统一管理ZMQ连接"""

import zmq
from .config import config_manager

# 从配置中获取代理的URI，如果未配置则使用默认值
ZMQ_FRONTEND_URI = "ipc:///tmp/mall_frontend.zmq"
ZMQ_BACKEND_URI = "ipc:///tmp/mall_backend.zmq"


def create_pub_socket(context: zmq.Context) -> zmq.Socket:
    """
    创建一个连接到ZMQ代理前端的PUB套接字。
    所有发布消息的模块都应使用此函数。
    """
    socket = context.socket(zmq.PUB)
    socket.setsockopt(zmq.SNDHWM, 10)  # 设置发送高水位线，减少缓冲
    socket.connect(ZMQ_FRONTEND_URI)
    return socket


def create_sub_socket(context: zmq.Context, topics: list[str], conflate: bool = False) -> zmq.Socket:
    """
    创建一个连接到ZMQ代理后端的SUB套接字。
    所有订阅消息的模块都应使用此函数。
    
    Args:
        context: ZMQ上下文。
        topics: 需要订阅的主题列表 (e.g., ["frames.", "detections."])。
        conflate: 是否只接收最新的消息，丢弃旧的。
    """
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.RCVHWM, 10)  # 设置接收高水位线，减少缓冲
    socket.connect(ZMQ_BACKEND_URI)
    
    if conflate:
        socket.setsockopt(zmq.CONFLATE, 1)
    
    if not topics:
        # 如果主题列表为空，则订阅所有消息
        socket.setsockopt_string(zmq.SUBSCRIBE, "")
    else:
        for topic in topics:
            socket.setsockopt_string(zmq.SUBSCRIBE, topic)
            
    return socket 