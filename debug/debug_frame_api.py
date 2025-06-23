#!/usr/bin/env python3
"""Debug script to test frame API and WebSocket communication"""

import asyncio
import json
import time
import requests
import websockets
from pprint import pprint

async def test_websocket():
    """Test WebSocket connection and messages"""
    uri = "ws://localhost:8000/ws"
    print(f"🔌 Connecting to WebSocket: {uri}")
    
    try:
        async with websockets.connect(uri) as websocket:
            print("✅ WebSocket connected successfully")
            
            # Send ping
            await websocket.send(json.dumps({"type": "ping"}))
            print("📤 Sent ping")
            
            # Listen for messages
            message_count = 0
            while message_count < 10:  # Listen for 10 messages
                try:
                    message = await asyncio.wait_for(websocket.recv(), timeout=5.0)
                    data = json.loads(message)
                    print(f"📨 Received message #{message_count + 1}: {data['type']}")
                    
                    if data['type'] == 'detection_update':
                        print(f"  - Camera: {data['data'].get('camera_id')}")
                        print(f"  - Detections: {len(data['data'].get('detections', []))}")
                    elif data['type'] == 'trajectory_update':
                        print(f"  - Camera: {data['data'].get('camera_id')}")
                        print(f"  - Positions: {len(data['data'].get('positions', []))}")
                    
                    message_count += 1
                    
                except asyncio.TimeoutError:
                    print("⏰ No message received in 5 seconds")
                    break
                    
    except Exception as e:
        print(f"❌ WebSocket connection failed: {e}")

def test_api_endpoints():
    """Test REST API endpoints"""
    base_url = "http://localhost:8000"
    
    # Test health endpoint
    print("\n🩺 Testing health endpoint...")
    try:
        response = requests.get(f"{base_url}/healthz", timeout=5)
        print(f"Health status: {response.status_code}")
        if response.status_code == 200:
            health_data = response.json()
            print(f"Services: {health_data.get('services', {})}")
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return False
    
    # Test cameras endpoint
    print("\n📹 Testing cameras endpoint...")
    try:
        response = requests.get(f"{base_url}/api/cameras", timeout=5)
        print(f"Cameras status: {response.status_code}")
        if response.status_code == 200:
            cameras_data = response.json()
            print(f"Camera count: {cameras_data.get('total', 0)}")
            print(f"Camera IDs: {list(cameras_data.get('cameras', {}).keys())}")
            
            # Test individual camera frames
            for camera_id in list(cameras_data.get('cameras', {}).keys())[:2]:  # Test first 2 cameras
                print(f"\n🎥 Testing frame endpoint for {camera_id}...")
                try:
                    response = requests.get(f"{base_url}/api/cameras/{camera_id}/frame", timeout=5)
                    print(f"Frame status: {response.status_code}")
                    if response.status_code == 200:
                        frame_data = response.json()
                        print(f"  - Timestamp: {frame_data.get('timestamp')}")
                        print(f"  - Has frame data: {'frame' in frame_data and len(frame_data.get('frame', '')) > 0}")
                        print(f"  - Frame size: {len(frame_data.get('frame', ''))}")
                        print(f"  - Detections: {len(frame_data.get('detections', []))}")
                    else:
                        print(f"  - Error: {response.text}")
                except Exception as e:
                    print(f"  - Frame request failed: {e}")
                    
    except Exception as e:
        print(f"❌ Cameras request failed: {e}")
        return False
    
    # Test stats endpoint
    print("\n📊 Testing stats endpoint...")
    try:
        response = requests.get(f"{base_url}/api/stats", timeout=5)
        print(f"Stats status: {response.status_code}")
        if response.status_code == 200:
            stats_data = response.json()
            print(f"Stats: {stats_data}")
    except Exception as e:
        print(f"❌ Stats request failed: {e}")
    
    return True

async def main():
    """Main debug function"""
    print("🐛 Starting frame API debug...")
    
    # Test API endpoints first
    if not test_api_endpoints():
        print("❌ API tests failed, skipping WebSocket test")
        return
    
    # Test WebSocket
    print("\n🔌 Testing WebSocket...")
    await test_websocket()
    
    print("\n✅ Debug complete")

if __name__ == "__main__":
    asyncio.run(main())