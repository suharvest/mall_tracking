#!/usr/bin/env python3
"""最小化检测模块测试"""
import os
import sys

# 动态获取项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from mall_flow.utils import config_manager, get_logger
from mall_flow.detect.yolo import YOLODetector
import torch

def test_detector_init():
    print("🔍 测试YOLODetector初始化...")
    
    try:
        # 获取配置
        confidence = float(os.getenv("YOLO_CONFIDENCE", "0.4"))
        print(f"置信度阈值: {confidence}")
        
        # 默认使用yolov8n模型
        model_name = "yolov8n.pt"
        print(f"模型名称: {model_name}")
        
        # 检查模型文件是否存在
        if os.path.exists(model_name):
            print(f"✅ 模型文件存在: {model_name}")
        else:
            print(f"❌ 模型文件不存在: {model_name}")
            return False
        
        # 初始化检测器
        print("正在初始化YOLODetector...")
        detector = YOLODetector(
            model_name=model_name,
            device=torch.device("cpu"),
            confidence_threshold=float(confidence),
            iou_threshold=0.45,
            target_classes=[0]
        )
        print("✅ YOLODetector初始化成功")
        
        return True
        
    except Exception as e:
        print(f"❌ YOLODetector初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_zmq_sockets():
    print("\n🔌 测试ZMQ Socket创建...")
    
    try:
        from mall_flow.utils.zmq_utils import create_sub_socket, create_pub_socket
        import zmq
        
        context = zmq.Context()
        print("✅ ZMQ Context创建成功")
        
        # 测试订阅socket
        print("正在创建订阅socket...")
        sub_socket = create_sub_socket(context, ["frames.test"], conflate=True)
        print("✅ 订阅socket创建成功")
        
        # 测试发布socket
        print("正在创建发布socket...")
        pub_socket = create_pub_socket(context)
        print("✅ 发布socket创建成功")
        
        # 清理
        sub_socket.close()
        pub_socket.close()
        context.term()
        print("✅ ZMQ资源清理完成")
        
        return True
        
    except Exception as e:
        print(f"❌ ZMQ测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🚀 开始检测模块组件测试...")
    
    detector_ok = test_detector_init()
    zmq_ok = test_zmq_sockets()
    
    if detector_ok and zmq_ok:
        print("\n🎉 所有组件测试通过！")
    else:
        print("\n❌ 某些组件测试失败")
        sys.exit(1)