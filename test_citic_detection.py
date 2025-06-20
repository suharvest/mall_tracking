#!/usr/bin/env python3
"""Simple test to verify CITIC dataset detection works"""

import cv2
import time
import zmq
import msgpack
from mall_flow.utils.config import get_env_config
from mall_flow.detect.yolo import YOLODetector

def test_single_frame_detection():
    """Test detection on a single frame from CITIC dataset"""
    
    # Try different cameras to find people
    for video_file in ["data/reid0.mp4", "data/reid1.mp4", "data/reid2.mp4", "data/reid3.mp4"]:
        print(f"  Trying {video_file}...")
        cap = cv2.VideoCapture(video_file)
        
        # Skip some frames to find people
        for i in range(100):  # Skip first 100 frames
            ret, frame = cap.read()
            if not ret:
                break
                
        cap.release()
        
        if ret:
            break
    
    if not ret:
        # Try again with first camera
        cap = cv2.VideoCapture("data/reid0.mp4")
        ret, frame = cap.read()
        cap.release()
    
    if not ret:
        print("❌ Failed to read frame from CITIC video")
        return False
    
    print(f"✅ Loaded frame: {frame.shape}")
    
    # Save frame for inspection
    cv2.imwrite("debug_frame.jpg", frame)
    print("💾 Saved debug_frame.jpg for inspection")
    
    # Initialize detector
    detector = YOLODetector(confidence_threshold=0.1)  # Lower threshold
    detector.load_model()  # Load the model
    
    # Run detection
    detections = detector.detect(frame)
    
    print(f"✅ Detection results: {len(detections)} detections")
    for i, det in enumerate(detections):
        print(f"  Detection {i+1}: bbox={det.bbox}, conf={det.confidence:.3f}, class={det.class_name}")
    
    return len(detections) > 0

def test_zmq_pipeline():
    """Test ZMQ message flow with CITIC data"""
    
    context = zmq.Context()
    
    # Subscribe to detections
    subscriber = context.socket(zmq.SUB)
    subscriber.connect("ipc:///tmp/mall.zmq")
    subscriber.setsockopt_string(zmq.SUBSCRIBE, "detections.")
    subscriber.setsockopt(zmq.RCVTIMEO, 5000)  # 5 second timeout
    
    print("📡 Listening for detections on ZMQ...")
    
    try:
        topic, data = subscriber.recv_multipart()
        message = msgpack.unpackb(data)
        
        
        print(f"✅ Received message on topic: {topic.decode()}")
        print(f"   Camera: {message.get('camera_id')}")
        print(f"   Detections: {len(message.get('detections', []))}")
        
        return True
        
    except zmq.Again:
        print("❌ No messages received within timeout")
        return False
        
    finally:
        subscriber.close()
        context.term()

if __name__ == "__main__":
    print("🧪 Testing CITIC dataset with mall_flow")
    print("=" * 50)
    
    # Test 1: Single frame detection
    print("\n📸 Test 1: Single frame detection")
    if test_single_frame_detection():
        print("✅ Single frame detection working!")
    else:
        print("❌ Single frame detection failed")
    
    print("\n🔄 You can now run the full pipeline:")
    print("   Terminal 1: uv run python -m mall_flow.ingest.cam_ingest")
    print("   Terminal 2: uv run python -m mall_flow.detect.yolo") 
    print("   Terminal 3: uv run python -m mall_flow.track.bytetrack")
    print("   Terminal 4: uv run python -m mall_flow.api.main")
    print("   Then access: http://localhost:8000")