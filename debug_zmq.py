#!/usr/bin/env python3
"""Debug ZMQ messages to see what's being published"""

import zmq
import msgpack
import time
import signal
import sys

def signal_handler(sig, frame):
    print('\n👋 Received interrupt signal, shutting down...')
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

def debug_zmq_messages():
    """Listen to ZMQ messages and print what we receive"""
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    
    # Connect to the main ZMQ endpoint
    zmq_uri = "ipc:///tmp/mall.zmq"
    socket.connect(zmq_uri)
    
    # Subscribe to all messages
    socket.setsockopt(zmq.SUBSCRIBE, b"")  # Subscribe to everything
    
    print(f"🔌 Connected to {zmq_uri}")
    print("📡 Listening for all messages...")
    print("Press Ctrl+C to stop\n")
    
    message_count = 0
    topics_seen = set()
    
    while True:
        try:
            # Check for messages with timeout
            if socket.poll(timeout=1000):  # 1 second timeout
                parts = socket.recv_multipart(zmq.NOBLOCK)
                if len(parts) >= 2:
                    topic = parts[0].decode()
                    data = msgpack.unpackb(parts[1])
                    
                    topics_seen.add(topic)
                    message_count += 1
                    
                    print(f"📨 Message #{message_count}: {topic}")
                    
                    # Show data summary based on topic type
                    if topic.startswith("frame."):
                        camera_id = topic.split(".", 1)[1]
                        print(f"  📹 Frame from {camera_id}")
                        print(f"      Size: {len(data.get('jpeg_data', b''))} bytes")
                        print(f"      Resolution: {data.get('width')}x{data.get('height')}")
                        print(f"      FPS: {data.get('fps', 0):.1f}")
                        
                    elif topic.startswith("detections."):
                        camera_id = topic.split(".", 1)[1]
                        detections = data.get('detections', [])
                        print(f"  🎯 Detections from {camera_id}: {len(detections)} objects")
                        
                    elif topic.startswith("tracks."):
                        camera_id = topic.split(".", 1)[1]
                        tracks = data.get('tracks', [])
                        print(f"  🏃 Tracks from {camera_id}: {len(tracks)} tracks")
                        
                    elif topic.startswith("coordinates."):
                        camera_id = topic.split(".", 1)[1]
                        positions = data.get('positions', [])
                        print(f"  🗺️ Coordinates from {camera_id}: {len(positions)} positions")
                        
                    else:
                        print(f"  📄 Other data: {type(data)}")
                    
                    # Print summary every 20 messages
                    if message_count % 20 == 0:
                        print(f"\n📊 Summary after {message_count} messages:")
                        print(f"Topics seen: {sorted(topics_seen)}")
                        print()
                        
            else:
                print(".", end="", flush=True)  # Show we're waiting
                
        except zmq.Again:
            continue
        except Exception as e:
            print(f"❌ Error receiving message: {e}")
            continue

if __name__ == "__main__":
    debug_zmq_messages()