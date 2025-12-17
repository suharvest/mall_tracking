#!/usr/bin/env python3
"""测试YOLO模型加载"""
import torch
from ultralytics import YOLO
import os
import sys

print("开始测试YOLO模型加载...")
print(f"当前工作目录: {os.getcwd()}")
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")

# 设置设备
device = "cpu"  # 强制使用CPU
print(f"使用设备: {device}")

try:
    # 测试加载YOLOv8n模型
    print("正在加载YOLOv8n模型...")
    model = YOLO("models/yolov8n.pt")
    print("✅ YOLO模型加载成功")
    
    # 测试模型
    import numpy as np
    dummy_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    print("正在进行测试推理...")
    results = model(dummy_image, device=device)
    print("✅ YOLO推理测试成功")
    
    print(f"检测到 {len(results[0].boxes)} 个对象")
    
except Exception as e:
    print(f"❌ YOLO测试失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("🎉 YOLO测试完成")