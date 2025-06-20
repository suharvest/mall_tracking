#!/usr/bin/env python3
"""Debug ZMQ frame communication"""

import zmq
import time
import msgpack

def main():
    print("🔍 Debugging ZMQ frame communication...")
    
    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    subscriber.connect("ipc:///tmp/mall.zmq")
    subscriber.setsockopt(zmq.SUBSCRIBE, b"frame.")  # Subscribe to frame topics
    subscriber.setsockopt(zmq.RCVTIMEO, 5000)  # 5 second timeout
    
    print("📡 Listening for frame topics...")
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            try:
                # Receive message
                parts = subscriber.recv_multipart(zmq.NOBLOCK)
                
                if len(parts) >= 2:
                    topic, data = parts[0], parts[1]
                    topic_str = topic.decode()
                    
                    frame_count += 1
                    
                    print(f"📥 Frame {frame_count}: Topic={topic_str}, Size={len(data)} bytes")
                    
                    # Try to unpack the data
                    try:
                        frame_data = msgpack.unpackb(data, raw=False, strict_map_key=False)
                        camera_id = frame_data.get('camera_id', 'unknown')
                        timestamp = frame_data.get('timestamp', 0)
                        frame_num = frame_data.get('frame_number', 0)
                        jpeg_size = len(frame_data.get('jpeg_data', b''))
                        
                        print(f"   📊 Camera: {camera_id}, Frame: {frame_num}, JPEG: {jpeg_size}B, TS: {timestamp:.3f}")
                        
                    except Exception as e:
                        print(f"   ❌ Failed to unpack: {e}")
                
                # Report rate every 10 frames
                if frame_count % 10 == 0:
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed
                    print(f"📈 Processed {frame_count} frames in {elapsed:.1f}s ({fps:.1f} FPS)")
                    
            except zmq.Again:
                print("⏳ No frames received in 5 seconds...")
                break
                
            except KeyboardInterrupt:
                break
                
    except Exception as e:
        print(f"❌ Error: {e}")
        
    finally:
        print(f"\n📊 Final stats: {frame_count} frames received")
        subscriber.close()
        context.term()

if __name__ == "__main__":
    main()