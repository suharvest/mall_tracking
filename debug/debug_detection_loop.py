#!/usr/bin/env python3
"""检测模块循环测试"""

import time
import cv2
import numpy as np
import zmq
import msgpack
from mall_flow.utils import get_logger, config_manager
from mall_flow.utils.zmq_utils import create_sub_socket, create_pub_socket
from mall_flow.detect.yolo import YOLODetector
import torch

def test_detection_loop():
    """测试检测循环"""
    logger = get_logger("test_detection_loop")
    logger.info("开始测试检测循环")
    
    device = torch.device("cpu")
    detector = YOLODetector(
        model_name="models/yolov8n.pt",
        device=device,
        confidence_threshold=0.25,  # 降低置信度阈值
        iou_threshold=0.45,
        target_classes=[0]  # person class
    )
    
    context = zmq.Context()
    subscriber = create_sub_socket(context, ["frames."], conflate=True)
    publisher = create_pub_socket(context)
    
    frame_count = 0
    track_count = 0
    
    try:
        for i in range(10):  # 处理10帧
            try:
                subscriber.setsockopt(zmq.RCVTIMEO, 3000)
                message_parts = subscriber.recv_multipart()
                
                topic = message_parts[-2].decode('utf-8')
                frame_data = msgpack.loads(message_parts[-1], raw=False)
                frame_bytes = frame_data.get("frame")
                
                if frame_bytes:
                    frame = cv2.imdecode(np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR)
                    frame_count += 1
                    
                    # YOLO检测
                    results = detector.track(frame)
                    
                    if results and len(results) > 0:
                        result = results[0]
                        if result.boxes is not None and result.boxes.id is not None:
                            track_ids = result.boxes.id.int().cpu().tolist()
                            confs = result.boxes.conf.cpu().numpy()
                            
                            tracks_data = detector.extract_tracks(
                                results, topic.split('.')[-1], time.time(), 
                                frame.shape[1], frame.shape[0]
                            )
                            
                            if tracks_data and tracks_data.get("tracks"):
                                track_count += len(tracks_data["tracks"])
                                pub_topic = f"tracks.{topic.split('.')[-1]}"
                                publisher.send_multipart([
                                    pub_topic.encode('utf-8'),
                                    msgpack.dumps(tracks_data)
                                ])
                                logger.info(f"帧 {frame_count}: 发布 {len(tracks_data['tracks'])} 个轨迹 (置信度: {confs})")
                            else:
                                logger.info(f"帧 {frame_count}: 有检测但无轨迹数据")
                        else:
                            logger.info(f"帧 {frame_count}: 有检测但无轨迹ID")
                    else:
                        logger.info(f"帧 {frame_count}: 无检测结果")
                
            except zmq.Again:
                logger.warning(f"帧 {i+1}: 超时")
                continue
            except Exception as e:
                logger.error(f"帧 {i+1}: 错误 {e}")
                continue
                
        logger.info(f"测试完成: 处理 {frame_count} 帧，生成 {track_count} 个轨迹")
        
    finally:
        subscriber.close()
        publisher.close()
        context.term()

if __name__ == "__main__":
    test_detection_loop()