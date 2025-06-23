import zmq
import time

context = zmq.Context()
subscriber = context.socket(zmq.SUB)

try:
    subscriber.connect("ipc:///tmp/mall.zmq")
    subscriber.setsockopt(zmq.SUBSCRIBE, b"")
    subscriber.setsockopt(zmq.RCVTIMEO, 3000)
    
    print("Listening for ZMQ messages...")
    
    for i in range(3):
        try:
            parts = subscriber.recv_multipart(zmq.NOBLOCK)
            topic = parts[0].decode() if parts[0] else "empty"
            data_size = len(parts[1]) if len(parts) > 1 else 0
            print(f"Message {i+1}: Topic={topic}, Size={data_size}B")
        except zmq.Again:
            print(f"Attempt {i+1}, no messages...")
            time.sleep(1)
            
except Exception as e:
    print(f"Error: {e}")
    
finally:
    subscriber.close()
    context.term()
SCRIPT_END < /dev/null