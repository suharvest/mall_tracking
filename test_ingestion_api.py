#!/usr/bin/env python3
"""Test camera ingestion + API gateway communication"""

import asyncio
import threading
import time
import subprocess
import sys
import signal
from pathlib import Path

# Add project path
sys.path.insert(0, str(Path(__file__).parent))

def signal_handler(signum, frame):
    print("\n🛑 Stopping all processes...")
    global running
    running = False

def start_camera_ingest():
    """Start camera ingestion module"""
    print("🎥 Starting camera ingestion...")
    cmd = [sys.executable, "-m", "mall_flow.ingest.cam_ingest"]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    
    # Monitor output
    while running and process.poll() is None:
        try:
            line = process.stdout.readline()
            if line and ("连接成功" in line or "启动" in line or "ERROR" in line or "失败" in line):
                print(f"📹 [INGEST] {line.strip()}")
        except:
            break
    
    if process.poll() is None:
        process.terminate()
        process.wait()

def start_api_gateway():
    """Start API gateway"""
    print("🌐 Starting API gateway...")
    cmd = [sys.executable, "-m", "mall_flow.api.main"]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    
    # Monitor output
    while running and process.poll() is None:
        try:
            line = process.stdout.readline()
            if line and ("started" in line or "Uvicorn" in line or "ERROR" in line or "failed" in line):
                print(f"🌐 [API] {line.strip()}")
        except:
            break
    
    if process.poll() is None:
        process.terminate()
        process.wait()

def test_api():
    """Test API endpoints after startup"""
    import requests
    
    time.sleep(8)  # Wait for services to start
    print("\n🧪 Testing API endpoints...")
    
    try:
        # Test health
        response = requests.get("http://localhost:8000/healthz", timeout=5)
        print(f"Health: {response.status_code}")
        
        # Test cameras
        response = requests.get("http://localhost:8000/api/cameras", timeout=5)
        if response.status_code == 200:
            cameras = response.json()
            print(f"Cameras: {len(cameras.get('cameras', {}))}")
            
            # Test frame for first camera
            first_camera = list(cameras.get('cameras', {}).keys())[0]
            response = requests.get(f"http://localhost:8000/api/cameras/{first_camera}/frame", timeout=5)
            print(f"Frame for {first_camera}: {response.status_code}")
            if response.status_code == 200:
                frame_data = response.json()
                print(f"  - Has frame: {'frame' in frame_data}")
                print(f"  - Frame size: {len(frame_data.get('frame', ''))}")
                
    except Exception as e:
        print(f"❌ API test failed: {e}")

if __name__ == "__main__":
    global running
    running = True
    
    # Set signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    print("🚀 Starting ingestion + API test...")
    
    # Start camera ingestion in background
    ingest_thread = threading.Thread(target=start_camera_ingest, daemon=True)
    ingest_thread.start()
    
    time.sleep(5)  # Let ingestion start first
    
    # Start API gateway in background
    api_thread = threading.Thread(target=start_api_gateway, daemon=True)
    api_thread.start()
    
    # Test API
    test_thread = threading.Thread(target=test_api, daemon=True)
    test_thread.start()
    
    # Keep running
    try:
        while running:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    
    print("✅ Test complete")