#!/usr/bin/env python3
"""Debug YOLO detection on sample frame"""

import cv2
import sys
import os
import torch
from ultralytics import YOLO
import numpy as np

def test_yolo_detection():
    """Test YOLO detection on a sample frame"""
    
    # Load video
    video_path = "../citic-mtmc-dataset/capture1/HallWide.mp4"
    if not os.path.exists(video_path):
        print(f"Video file not found: {video_path}")
        return
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return
    
    # Read first frame
    ret, frame = cap.read()
    if not ret:
        print("Could not read frame from video")
        cap.release()
        return
    
    print(f"Frame shape: {frame.shape}")
    
    # Load YOLO model
    print("Loading YOLO model...")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    
    model = YOLO("models/yolov8n.pt")
    
    # Test with very low confidence
    confidence_thresholds = [0.01, 0.05, 0.1, 0.15, 0.3, 0.5]
    
    for conf_thresh in confidence_thresholds:
        print(f"\n--- Testing with confidence threshold: {conf_thresh} ---")
        
        # Run detection
        results = model(
            frame,
            conf=conf_thresh,
            iou=0.5,
            classes=[0],  # Only detect person
            verbose=False
        )
        
        total_detections = 0
        person_detections = 0
        
        if results and len(results) > 0:
            result = results[0]
            if result.boxes is not None:
                boxes = result.boxes
                total_detections = len(boxes)
                
                for i in range(len(boxes)):
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    conf = float(boxes.conf[i].cpu().numpy())
                    
                    if cls_id == 0:  # person
                        person_detections += 1
                        xyxy = boxes.xyxy[i].cpu().numpy()
                        print(f"  Person detection {person_detections}: conf={conf:.3f}, bbox={xyxy}")
        
        print(f"Total detections: {total_detections}, Person detections: {person_detections}")
    
    cap.release()
    
    # Test on all videos
    print("\n--- Testing all videos ---")
    video_files = [
        "HallWide.mp4", "HallSeg.mp4", "PC.mp4", "PF.mp4", "Showroom.mp4"
    ]
    
    for video_file in video_files:
        video_path = f"../citic-mtmc-dataset/capture1/{video_file}"
        if not os.path.exists(video_path):
            continue
            
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            continue
        
        # Skip to middle of video
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
        
        ret, frame = cap.read()
        if ret:
            results = model(frame, conf=0.15, iou=0.5, classes=[0], verbose=False)
            
            person_count = 0
            if results and len(results) > 0:
                result = results[0]
                if result.boxes is not None:
                    for i in range(len(result.boxes)):
                        cls_id = int(result.boxes.cls[i].cpu().numpy())
                        if cls_id == 0:
                            person_count += 1
            
            print(f"{video_file}: {person_count} persons detected")
        
        cap.release()

if __name__ == "__main__":
    test_yolo_detection()