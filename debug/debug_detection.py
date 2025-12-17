#!/usr/bin/env python3
"""独立的检测模块调试脚本"""

import time
import cv2
import numpy as np
import zmq
import msgpack
from mall_flow.utils import get_logger, config_manager
from mall_flow.utils.zmq_utils import create_sub_socket, create_pub_socket
from mall_flow.detect.yolo import YOLODetector
import torch

def debug_detection():
    """调试检测模块"""
    logger = get_logger("debug_detection")
    logger.info("开始调试检测模块")
    
    # 1. 测试YOLO模型初始化
    try:
        device = torch.device("cpu")
        detector = YOLODetector(
            model_name="models/yolov8n.pt",
            device=device,
            confidence_threshold=0.25,
            iou_threshold=0.45,
            target_classes=[0]  # person class
        )
        logger.info("✅ YOLO模型初始化成功")
    except Exception as e:
        logger.error(f"❌ YOLO模型初始化失败: {e}")
        return
    
    # 2. 测试ZMQ连接
    try:
        context = zmq.Context()
        subscriber = create_sub_socket(context, ["frames.HallWide"], conflate=True)
        publisher = create_pub_socket(context)
        logger.info("✅ ZMQ连接初始化成功")
    except Exception as e:
        logger.error(f"❌ ZMQ连接初始化失败: {e}")
        return
    
    # 3. 测试接收一帧数据
    try:
        subscriber.setsockopt(zmq.RCVTIMEO, 5000)  # 5秒超时
        message_parts = subscriber.recv_multipart()
        
        topic = message_parts[-2].decode('utf-8')
        frame_data = msgpack.loads(message_parts[-1], raw=False)
        
        logger.info(f"✅ 成功接收帧数据: {topic}")
        logger.info(f"帧数据键: {list(frame_data.keys())}")
        
        # 解码图像
        frame_bytes = frame_data.get("frame")
        if frame_bytes:
            frame = cv2.imdecode(np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR)
            logger.info(f"✅ 成功解码图像: {frame.shape}")
            
            # 4. 测试YOLO检测
            start_time = time.time()
            results = detector.track(frame)
            detection_time = time.time() - start_time
            
            logger.info(f"✅ YOLO检测耗时: {detection_time*1000:.2f}ms")
            
            # 5. 提取轨迹数据
            if results and len(results) > 0:
                result = results[0]
                logger.info(f"检测结果: boxes={result.boxes is not None}")
                
                if result.boxes is not None:
                    logger.info(f"检测到框数量: {len(result.boxes)}")
                    logger.info(f"置信度: {result.boxes.conf.cpu().numpy()}")
                    
                    if result.boxes.id is not None:
                        track_ids = result.boxes.id.int().cpu().tolist()
                        logger.info(f"✅ 轨迹ID: {track_ids}")
                        
                        # 6. 测试消息发布
                        tracks_data = detector.extract_tracks(
                            results, "HallWide", time.time(), frame.shape[1], frame.shape[0]
                        )
                        
                        if tracks_data and tracks_data.get("tracks"):
                            pub_topic = "tracks.HallWide"
                            publisher.send_multipart([
                                pub_topic.encode('utf-8'),
                                msgpack.dumps(tracks_data)
                            ])
                            logger.info(f"✅ 成功发布轨迹数据: {len(tracks_data['tracks'])} 个轨迹")
                        else:
                            logger.warning("⚠️ 提取的轨迹数据为空")
                    else:
                        logger.warning("⚠️ 没有轨迹ID (首次检测正常)")
                else:
                    logger.warning("⚠️ 没有检测到框")
            else:
                logger.warning("⚠️ YOLO检测结果为空")
        else:
            logger.error("❌ 帧数据中没有'frame'字段")
            
    except zmq.Again:
        logger.error("❌ 超时：未收到帧数据")
    except Exception as e:
        logger.error(f"❌ 处理过程中发生错误: {e}", exc_info=True)
    finally:
        subscriber.close()
        publisher.close()
        context.term()
    
    logger.info("检测模块调试完成")

if __name__ == "__main__":
    debug_detection()