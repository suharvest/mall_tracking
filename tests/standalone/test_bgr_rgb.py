#!/usr/bin/env python3
"""Test BGR vs RGB impact on YOLO detection"""

import cv2
import torch
from ultralytics import YOLO
import numpy as np

def test_color_format():
    """Test YOLO detection with different color formats"""
    
    # Load video
    video_path = "../citic-mtmc-dataset/capture1/HallWide.mp4"
    cap = cv2.VideoCapture(video_path)
    
    # Read frame
    ret, frame = cap.read()
    if not ret:
        print("Could not read frame")
        return
        
    cap.release()
    
    print(f"Original frame shape: {frame.shape}")
    
    # Load YOLO model
    model = YOLO("models/yolov8n.pt")
    
    # Test with original BGR format (OpenCV default)
    print("\n--- Testing with BGR format (OpenCV default) ---")
    results_bgr = model(frame, conf=0.15, iou=0.5, classes=[0], verbose=False)
    
    person_count_bgr = 0
    if results_bgr and len(results_bgr) > 0:
        result = results_bgr[0]
        if result.boxes is not None:
            for i in range(len(result.boxes)):
                cls_id = int(result.boxes.cls[i].cpu().numpy())
                if cls_id == 0:
                    person_count_bgr += 1
                    conf = float(result.boxes.conf[i].cpu().numpy())
                    print(f"  Person detected: confidence={conf:.3f}")
    
    print(f"BGR format: {person_count_bgr} persons detected")
    
    # Test with RGB format (converted)
    print("\n--- Testing with RGB format (converted) ---")
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results_rgb = model(frame_rgb, conf=0.15, iou=0.5, classes=[0], verbose=False)
    
    person_count_rgb = 0
    if results_rgb and len(results_rgb) > 0:
        result = results_rgb[0]
        if result.boxes is not None:
            for i in range(len(result.boxes)):
                cls_id = int(result.boxes.cls[i].cpu().numpy())
                if cls_id == 0:
                    person_count_rgb += 1
                    conf = float(result.boxes.conf[i].cpu().numpy())
                    print(f"  Person detected: confidence={conf:.3f}")
    
    print(f"RGB format: {person_count_rgb} persons detected")
    
    # Test all classes with both formats
    print("\n--- Testing all classes ---")
    results_all_bgr = model(frame, conf=0.3, verbose=False)
    results_all_rgb = model(frame_rgb, conf=0.3, verbose=False)
    
    def count_detections(results):
        count = 0
        if results and len(results) > 0:
            result = results[0]
            if result.boxes is not None:
                count = len(result.boxes)
        return count
    
    print(f"BGR all classes: {count_detections(results_all_bgr)} detections")
    print(f"RGB all classes: {count_detections(results_all_rgb)} detections")

if __name__ == "__main__":
    test_color_format()