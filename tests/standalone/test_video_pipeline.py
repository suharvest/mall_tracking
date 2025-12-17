#!/usr/bin/env python3
"""
单视频管道测试脚本

功能:
- 加载一个视频文件。
- 初始化YOLOv8检测和跟踪模型。
-逐帧处理视频，进行目标检测和跟踪。
- 在窗口中实时显示视频，并绘制跟踪结果（边界框和ID）。

用法:
1. 确保你的虚拟环境已激活。
2. 确保必要的模型文件 (如 yolov8n.pt) 存在于项目根目录。
3. 从项目根目录运行脚本:
   uv run python scripts/test_video_pipeline.py --video-path /path/to/your/video.mp4
   例如:
   uv run python scripts/test_video_pipeline.py --video-path ./asset/palace.mp4
"""

import cv2
import argparse
import sys
from pathlib import Path
import random
import numpy as np

# 将项目根目录添加到Python路径，以导入mall_flow模块
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mall_flow.detect.yolo import YOLODetector
from mall_flow.utils import get_logger

# --- 可视化颜色 ---
# 为每个tracker_id生成一个固定的颜色
class ColorManager:
    def __init__(self):
        self.colors = {}
        self.rng = random.Random(42)  # 使用固定种子以保证颜色可复现

    def get_color(self, track_id: int):
        if track_id not in self.colors:
            self.colors[track_id] = (
                self.rng.randint(0, 255),
                self.rng.randint(0, 255),
                self.rng.randint(0, 255)
            )
        return self.colors[track_id]

color_manager = ColorManager()

def draw_results(frame, tracks):
    """在帧上绘制跟踪结果"""
    for track in tracks:
        if 'box' not in track or 'id' not in track:
            continue

        box = track['box']
        track_id = track['id']
        x1, y1, x2, y2 = map(int, box)
        
        # 获取颜色
        color = color_manager.get_color(track_id)
        
        # 绘制边界框
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # 准备标签文字
        label = f"ID: {track_id}"
        
        # 计算标签位置
        label_size, base_line = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        y1_label = max(y1, label_size[1] + 10)
        
        # 绘制标签背景
        cv2.rectangle(frame, (x1, y1_label - label_size[1] - 10), (x1 + label_size[0], y1_label - 5), color, -1)
        
        # 绘制标签文字
        cv2.putText(frame, label, (x1, y1_label - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
    return frame


def run_test_pipeline(video_path: str, model_path: str):
    """运行测试管道"""
    logger = get_logger("test_video_pipeline")
    
    # 1. 初始化YOLOv8检测器
    logger.info("初始化YOLOv8模型...")
    try:
        detector = YOLODetector(model_name=model_path)
        detector.load_model()
        # yolo = YOLO("test_cam", model_path=model_path, tracker_config="bytetrack_custom.yaml")
        logger.info("模型初始化成功。")
    except Exception as e:
        logger.error(f"模型初始化失败: {e}", exc_info=True)
        return

    # 2. 打开视频文件
    if not Path(video_path).exists():
        logger.error(f"视频文件未找到: {video_path}")
        return
        
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"无法打开视频文件: {video_path}")
        return
    
    # 获取视频属性
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    logger.info(f"视频加载成功: {video_path} ({frame_width}x{frame_height} @ {fps:.2f} FPS)")

    # 3. 逐帧处理
    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            logger.info("视频处理完成。")
            break

        # --- 新增: 模拟系统中的JPEG压缩和解压 ---
        # 1. 编码为JPEG (模拟cam_ingest.py)
        # 使用质量95来复现原始问题
        encode_param = [cv2.IMWRITE_JPEG_QUALITY, 90]
        ret, jpeg_buffer = cv2.imencode('.jpg', frame, encode_param)
        if not ret:
            logger.warning("模拟JPEG编码失败，跳过此帧")
            continue

        # 2. 从JPEG解码 (模拟yolo.py)
        decompressed_frame = cv2.imdecode(np.frombuffer(jpeg_buffer, np.uint8), cv2.IMREAD_COLOR)
        if decompressed_frame is None:
            logger.warning("模拟JPEG解码失败，跳过此帧")
            continue
        # --- 模拟结束 ---
        
        # 4. 进行跟踪 (使用解压后的帧)
        detections = detector.track(decompressed_frame)
        
        tracked_objects = []
        for det in detections:
            if det.track_id is not None:
                tracked_objects.append({
                    'box': det.bbox,
                    'id': det.track_id,
                })

        # 5. 绘制结果
        frame_with_results = draw_results(frame.copy(), tracked_objects)
        
        # 6. 显示结果
        cv2.imshow('Tracking Results', frame_with_results)
        
        # 按 'q' 键退出
        if cv2.waitKey(int(1000/fps)) & 0xFF == ord('q'):
            break
            
        frame_id += 1

    # 7. 清理
    cap.release()
    cv2.destroyAllWindows()
    logger.info("测试脚本已退出。")


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="对单个视频文件运行YOLOv8跟踪管道。")
#     parser.add_argument(
#         "--video-path",
#         required=True,
#         type=str,
#         help="输入视频文件的路径。"
#     )
#     parser.add_argument(
#         "--model-path",
#         default="yolov8n.pt",
#         type=str,
#         help="YOLOv8模型文件的路径 (例如: yolov8n.pt)。"
#     )
#     args = parser.parse_args()
    
#     run_test_pipeline(args.video_path, args.model_path) 

if __name__ == "__main__":
    run_test_pipeline("/Users/harvest/project/mall_tracking/data/reid3.mp4", "/Users/harvest/project/mall_tracking/models/yolov8n.pt") 