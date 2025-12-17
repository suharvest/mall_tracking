import cv2
import numpy as np
import msgpack
from ultralytics import YOLO
from pathlib import Path

def run_tracking_test(stage, frame, model, tracker_config_path):
    """
    根据不同阶段运行跟踪测试。
    
    阶段 1: 直接跟踪原始帧 (黄金标准)
    阶段 2: 跟踪经过JPEG编解码的帧
    阶段 3: 跟踪经过JPEG和MsgPack处理的帧
    """
    print(f"\n--- Running Stage {stage} ---")
    
    image_to_process = None
    
    if stage == 1:
        # 直接使用原始帧
        image_to_process = frame
        print("模式: 原始帧 (BGR)")

    elif stage == 2:
        # 模拟JPEG编码/解码
        encode_param = [cv2.IMWRITE_JPEG_QUALITY, 95]
        success, jpeg_buffer = cv2.imencode('.jpg', frame, encode_param)
        if not success:
            print("❌ 阶段2: JPEG 编码失败")
            return False, 0
        
        nparr = np.frombuffer(jpeg_buffer, np.uint8)
        image_to_process = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        print("模式: JPEG 编码 -> 解码")

    elif stage == 3:
        # 模拟JPEG和MsgPack
        encode_param = [cv2.IMWRITE_JPEG_QUALITY, 95]
        success, jpeg_buffer = cv2.imencode('.jpg', frame, encode_param)
        if not success:
            print("❌ 阶段3: JPEG 编码失败")
            return False, 0
            
        # 模拟打包到ZMQ消息
        payload = {
            "jpeg_data": jpeg_buffer.tobytes()
        }
        packed_payload = msgpack.packb(payload, use_bin_type=True)
        unpacked_payload = msgpack.unpackb(packed_payload, raw=False)
        jpeg_from_payload = unpacked_payload["jpeg_data"]

        nparr = np.frombuffer(jpeg_from_payload, np.uint8)
        image_to_process = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        print("模式: JPEG -> MsgPack -> JPEG -> 解码")

    if image_to_process is None:
        print(f"❌ 阶段 {stage}: 图像处理失败，无法获取有效图像")
        return False, 0

    # 强制内存拷贝，这是一个好习惯
    image_to_process = image_to_process.copy()
    
    # 运行YOLOv8跟踪
    try:
        results = model.track(
            source=image_to_process,
            tracker=str(tracker_config_path),
            persist=True,
            verbose=False,
            conf=0.15 # 使用与主程序一致的低阈值
        )
        
        if results[0].boxes.id is not None:
            num_tracks = len(results[0].boxes.id)
            print(f"✅ 阶段 {stage}: 成功追踪到 {num_tracks} 个目标。")
            return True, num_tracks
        else:
            print(f"❌ 阶段 {stage}: 未追踪到任何目标。")
            return False, 0
    except Exception as e:
        print(f"❌ 阶段 {stage}: 跟踪时发生错误: {e}")
        return False, 0


def main():
    # --- 配置 ---
    video_path = Path("../citic-mtmc-dataset/capture1/PC.mp4")
    model_path = Path("models/yolov8n.pt")
    tracker_config_path = Path("configs/bytetrack_custom.yaml")
    
    print("--- 开始分阶段诊断追踪问题 ---")
    
    # --- 加载模型 ---
    try:
        model = YOLO(model_path)
        print("✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # --- 视频处理 ---
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"❌ 无法打开视频文件: {video_path}")
        return
        
    # --- 定位到有人的那一帧 ---
    # 根据之前的日志，PC视频在第800帧之后有清晰的人
    target_frame_num = 850
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_num)
    success, frame = cap.read()
    
    if not success or frame is None:
        print(f"❌ 无法读取或定位到第 {target_frame_num} 帧")
        cap.release()
        return

    print(f"✅ 已成功定位到视频的第 {target_frame_num} 帧，开始测试...")
    
    # --- 运行所有测试阶段 ---
    stage1_success, _ = run_tracking_test(1, frame, model, tracker_config_path)
    stage2_success, _ = run_tracking_test(2, frame, model, tracker_config_path)
    stage3_success, _ = run_tracking_test(3, frame, model, tracker_config_path)

    # --- 总结 ---
    print("\n--- 诊断总结 ---")
    if stage1_success and stage2_success and stage3_success:
        print("✅ 所有阶段测试通过！问题可能不在于数据格式或传输，非常奇怪。")
    elif not stage1_success:
        print("❌ [根本问题] 阶段1失败：模型无法在原始帧上进行追踪。这不应该发生，可能模型或环境有问题。")
    elif not stage2_success:
        print("❌ [根本问题] 阶段2失败：问题出在JPEG编解码过程。图像质量损失或格式问题导致追踪失败。")
    elif not stage3_success:
        print("❌ [根本问题] 阶段3失败：问题出在MsgPack序列化/反序列化过程。")
    
    cap.release()

if __name__ == "__main__":
    main() 