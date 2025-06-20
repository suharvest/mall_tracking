# ZMQ Communication Architecture Fix

This document explains the fixes applied to resolve ZMQ communication issues in the mall tracking system.

## Problems Identified

### 1. Port Binding Conflicts
- **Issue**: Multiple modules trying to bind to the same ZMQ address
- **Symptoms**: "Address already in use" errors
- **Root Cause**: ZMQ PUB-SUB pattern allows only one publisher per bound address

### 2. Topic Naming Inconsistencies
- **Issue**: Mismatched topic names between publishers and subscribers
- **Examples**: 
  - Publisher sends `frame.camera_id` but subscriber expects `frames.camera_id`
  - Inconsistent plural/singular naming

### 3. Message Format Problems  
- **Issue**: msgpack unpacking failures and incomplete messages
- **Symptoms**: Warning logs about data unpacking errors
- **Root Cause**: Race conditions and improper error handling

### 4. Complex Multi-Socket Architecture
- **Issue**: Each module tried to create its own publisher socket
- **Problems**: 
  - Binding conflicts
  - Complex fallback logic
  - Unreliable message delivery

## Solution: ZMQ Proxy Architecture

### Overview
Implemented a central ZMQ proxy service that acts as a message broker between all modules.

### Architecture Components

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Publishers    │    │   ZMQ Proxy     │    │  Subscribers    │
│                 │    │                 │    │                 │
│ ┌─────────────┐ │    │ ┌─────────────┐ │    │ ┌─────────────┐ │
│ │ Camera      │─┼────┼→│  Frontend   │ │    │ │ Detection   │ │
│ │ Ingest      │ │    │ │ (XSUB)      │ │    │ │ Module      │ │
│ └─────────────┘ │    │ └─────────────┘ │    │ └─────────────┘ │
│                 │    │       │         │    │                 │
│ ┌─────────────┐ │    │       ▼         │    │ ┌─────────────┐ │
│ │ Detection   │─┼────┼→┌─────────────┐ │    │ │ Tracking    │ │
│ │ Module      │ │    │ │  Backend    │─┼────┼→│ Module      │ │
│ └─────────────┘ │    │ │ (XPUB)      │ │    │ └─────────────┘ │
│                 │    │ └─────────────┘ │    │                 │
│ ┌─────────────┐ │    │                 │    │ ┌─────────────┐ │
│ │ Tracking    │─┼────┤                 │    │ │ API         │ │
│ │ Module      │ │    │                 │    │ │ Gateway     │ │
│ └─────────────┘ │    │                 │    │ └─────────────┘ │
└─────────────────┘    └─────────────────┘    └─────────────────┘

Publishers connect to:     Subscribers connect to:
ipc:///tmp/mall_frontend.zmq    ipc:///tmp/mall_backend.zmq
```

### Key Changes

#### 1. ZMQ Proxy Service (`mall_flow/comm/zmq_proxy.py`)
- **Frontend (XSUB)**: Publishers connect here
- **Backend (XPUB)**: Subscribers connect here  
- **Features**:
  - Message forwarding
  - Statistics tracking
  - Error handling
  - Automatic cleanup

#### 2. Publisher Updates
All publishers now **connect** (not bind) to the frontend:

```python
# Before (caused conflicts)
socket.bind("ipc:///tmp/mall.zmq")

# After (no conflicts)
socket.connect("ipc:///tmp/mall_frontend.zmq")
```

#### 3. Subscriber Updates
All subscribers now **connect** to the backend:

```python
# Before (complex fallback logic)
socket.connect("ipc:///tmp/mall.zmq")
socket.connect("ipc:///tmp/detections.zmq")  # fallback

# After (simple and reliable)
socket.connect("ipc:///tmp/mall_backend.zmq")
```

#### 4. Topic Standardization
Unified topic naming convention:

- **Frames**: `frames.{camera_id}`
- **Detections**: `detections.{camera_id}`
- **Tracks**: `tracks.{camera_id}`
- **Coordinates**: `coordinates.{camera_id}`
- **Analytics**: `analytics.{type}`

### Configuration Updates

Added new environment variables in `configs/system.env`:

```bash
# New ZMQ endpoints
ZMQ_FRONTEND_URI=ipc:///tmp/mall_frontend.zmq  # Publishers connect here
ZMQ_BACKEND_URI=ipc:///tmp/mall_backend.zmq    # Subscribers connect here

# Legacy (kept for compatibility)
ZMQ_URI=ipc:///tmp/mall.zmq
```

## Implementation Details

### Module Updates

#### Camera Ingestor (`mall_flow/ingest/cam_ingest.py`)
- Changed from `bind()` to `connect()` to frontend
- Updated topic from `frame.{id}` to `frames.{id}`
- Simplified error handling

#### Detection Module (`mall_flow/detect/yolo.py`)
- Subscriber connects to backend for frames
- Publisher connects to frontend for detections
- Removed complex binding fallback logic

#### Tracking Module (`mall_flow/track/bytetrack.py`)  
- Subscriber connects to backend for detections
- Publisher connects to frontend for tracks
- Simplified initialization

#### API Gateway (`mall_flow/api/main.py`)
- Single subscriber to backend for all data types
- Simplified data loop
- Better message routing

### Benefits

#### 1. **Eliminates Binding Conflicts**
- Only the proxy binds to sockets
- All modules use connect() - no conflicts possible

#### 2. **Improved Reliability**
- Central message routing
- Better error isolation
- Consistent message delivery

#### 3. **Enhanced Monitoring**
- Centralized statistics
- Message flow visibility
- Debugging capabilities

#### 4. **Simplified Architecture**
- Removed complex fallback logic
- Consistent connection patterns
- Easier to understand and maintain

#### 5. **Better Performance**
- Reduced socket overhead
- Optimized message routing
- Lower memory usage

## Usage

### 1. Start ZMQ Proxy (Required First)
```bash
# Terminal 1: Start the proxy service
python scripts/start_zmq_proxy.py
```

### 2. Start System Components
```bash
# Terminal 2: Camera ingestion
python -m mall_flow.ingest.cam_ingest

# Terminal 3: Detection
python -m mall_flow.detect.yolo

# Terminal 4: Tracking  
python -m mall_flow.track.bytetrack

# Terminal 5: API Gateway
python -m mall_flow.api.main
```

### 3. Test Communication
```bash
# Run comprehensive test
python scripts/test_zmq_communication.py
```

## Verification

The fix addresses all identified issues:

✅ **Port Binding Conflicts**: Eliminated through proxy architecture  
✅ **Topic Mismatches**: Standardized naming convention  
✅ **Message Format Issues**: Improved error handling  
✅ **Synchronization Problems**: Central message broker  

### Test Results
The test script validates:
- All components start successfully
- Messages flow through the proxy
- No binding conflicts occur
- Topic subscriptions work correctly
- Data reaches the API gateway

## Troubleshooting

### Common Issues

1. **Proxy Not Started**
   - **Symptom**: Modules fail to connect
   - **Solution**: Start proxy first with `scripts/start_zmq_proxy.py`

2. **Socket File Permissions**
   - **Symptom**: Permission denied errors
   - **Solution**: Check `/tmp` directory permissions

3. **Stale Socket Files**
   - **Symptom**: Address in use after crash
   - **Solution**: Remove files in `/tmp/mall_*.zmq`

### Debugging

1. **Check Proxy Status**:
   ```bash
   # Look for proxy logs
   tail -f logs/zmq_proxy*.log
   ```

2. **Monitor Message Flow**:
   ```bash
   # Run test with detailed logging
   MALLFLOW_LOGLEVEL=DEBUG python scripts/test_zmq_communication.py
   ```

3. **Verify Socket Files**:
   ```bash
   ls -la /tmp/mall_*.zmq
   ```

## Future Improvements

1. **Redis Integration**: For persistent message queuing
2. **Load Balancing**: Multiple proxy instances
3. **Message Encryption**: Secure communication
4. **Health Monitoring**: Automated recovery
5. **Performance Metrics**: Detailed analytics