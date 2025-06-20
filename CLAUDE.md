# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Common Commands

### Development Setup
```bash
# Install dependencies (recommended)
uv sync

# Activate virtual environment
source .venv/bin/activate

# Or run commands directly with uv
uv run <command>
```

### Code Quality
```bash
# Format code
make format  # or: uv run black mall_flow/ tests/ && uv run isort mall_flow/ tests/

# Lint code
make lint    # or: uv run flake8 mall_flow/ && uv run mypy mall_flow/

# Run tests
make test    # or: uv run pytest tests/ -v

# Complete check (format, lint, test)
make check
```

### Running the System

**IMPORTANT**: Due to ZMQ communication fixes, you must start the ZMQ proxy first before running any other components.

```bash
# STEP 1: Start ZMQ proxy (REQUIRED FIRST)
uv run python scripts/start_zmq_proxy.py

# STEP 2: Test the fixed ZMQ communication
uv run python scripts/test_zmq_communication.py

# STEP 3: Alternative startup methods
python run_all.py                               # Complete system startup (AFTER proxy)
python watchdog.py                              # System with health monitoring (AFTER proxy)

# Individual testing (for debugging, AFTER starting proxy)
uv run python scripts/test_core_pipeline.py    # Core system test
uv run python scripts/test_full_pipeline.py    # Full system test  
uv run python scripts/benchmark.py             # Performance benchmarking

# Manual module startup (AFTER starting proxy)
# Only use for debugging specific modules:
uv run python -m mall_flow.ingest.cam_ingest   # Data ingestion
uv run python -m mall_flow.detect.yolo         # Object detection  
uv run python -m mall_flow.track.bytetrack     # Multi-object tracking
uv run python -m mall_flow.reid.service        # Re-identification
uv run python -m mall_flow.analytics.core      # Analytics engine
uv run python -m mall_flow.api.main            # API gateway
```

### System Monitoring

The `watchdog.py` script provides automatic health monitoring and module recovery:

- **Health Checks**: Monitors CPU, memory, and API responsiveness
- **Auto-Recovery**: Automatically restarts failed modules
- **Sequential Startup**: Ensures proper module initialization order
- **ZMQ Conflict Prevention**: Manages socket lifecycle correctly

**For production use, prefer `watchdog.py` over `run_all.py`.**

## System Architecture

This is a real-time multi-camera people tracking system with the following pipeline:

1. **Data Ingestion** (`mall_flow/ingest/`) - Captures video from RTSP cameras or local files
2. **Object Detection** (`mall_flow/detect/`) - YOLOv8n person detection
3. **Multi-Object Tracking** (`mall_flow/track/`) - ByteTrack algorithm for consistent ID assignment
4. **Re-identification** (`mall_flow/reid/`) - CNN + Faiss HNSW for cross-camera person matching
5. **Coordinate Projection** (`mall_flow/calib/`) - Homography transformation to unified floor coordinates
6. **Analytics** (`mall_flow/analytics/`) - Heatmap generation, trajectory analysis, dwelling detection
7. **API Gateway** (`mall_flow/api/`) - FastAPI with REST endpoints and WebSocket streaming

### Key Architecture Points

- **Message Queue**: ZMQ proxy architecture for inter-module communication:
  - **Frontend**: `ipc:///tmp/mall_frontend.zmq` (publishers connect)
  - **Backend**: `ipc:///tmp/mall_backend.zmq` (subscribers connect)  
  - **Legacy**: `ipc:///tmp/mall.zmq` (kept for compatibility)
  - **Serialization**: msgpack for efficient data transfer
- **Database**: DuckDB for trajectory and analytics data storage  
- **Configuration**: YAML for cameras (`configs/cams.yaml`) and ENV for system settings (`configs/system.env`)
- **Logging**: Centralized logging system with daily rotation in `logs/` directory
- **Device Support**: CPU, CUDA, and Apple Silicon (MPS) for PyTorch inference

### ZMQ Communication Fix

**CRITICAL**: The system now uses a ZMQ proxy architecture to resolve communication conflicts:

- **Problem**: Multiple modules trying to bind to the same ZMQ address caused "Address already in use" errors
- **Solution**: Central ZMQ proxy (`mall_flow/comm/zmq_proxy.py`) acts as message broker
- **Benefits**: 
  - Eliminates binding conflicts
  - Improved message reliability  
  - Better error isolation
  - Enhanced monitoring capabilities

**See `docs/zmq_architecture_fix.md` for detailed technical documentation.**

## 调试工具和诊断

系统包含多个调试和测试工具，用于诊断不同层面的问题：

### ZMQ通信调试
- `debug_zmq.py` - 监听所有ZMQ消息流，显示话题统计和消息内容，用于诊断模块间通信问题
- `test_citic_detection.py` - 测试CITIC特定视频的检测功能

### 系统监控
- `watchdog.py` - 系统健康监控，自动重启失败模块，生产环境推荐
- `run_all.py` - 统一启动脚本，正确序列化启动各模块，避免ZMQ冲突

### 性能测试
- `scripts/test_core_pipeline.py` - 核心管道测试（推荐首次运行）
- `scripts/test_full_pipeline.py` - 完整系统测试  
- `scripts/benchmark.py` - 性能基准测试

### 常见调试命令
```bash
# 监听ZMQ消息流（诊断模块间通信）
uv run python debug_zmq.py

# 检查API和系统状态
curl "http://127.0.0.1:8000/healthz" | jq
curl "http://127.0.0.1:8000/api/stats" | jq

# 检查具体摄像头数据流
curl "http://127.0.0.1:8000/api/cameras/HallWide/frame" | jq
curl "http://127.0.0.1:8000/api/cameras/HallWide/detections" | jq

# 检查系统进程状态
ps aux | grep "mall_flow"

# 实时查看模块日志
tail -f logs/ingest.log    # 数据采集日志
tail -f logs/detect.log    # 检测模块日志  
tail -f logs/track.log     # 跟踪模块日志
tail -f logs/api.log       # API网关日志

# 检查ZMQ socket文件
ls -la /tmp/mall.zmq
lsof /tmp/mall.zmq

# 检查系统配置
cat configs/system.env | grep -E "(CONFIDENCE|THRESHOLD)"
```

### 常见问题诊断

1. **ZMQ通信失败** - 使用 `debug_zmq.py` 检查消息流
2. **检测不工作** - 检查YOLO置信度阈值 (`configs/system.env`)
3. **前端无视频** - 检查数据采集模块和API帧端点
4. **模块启动失败** - 使用 `run_all.py` 或 `watchdog.py` 统一启动

### Critical Data Flow

Each module publishes/subscribes to specific ZMQ topics:
- `frames.<camera_id>` - Raw video frames (JPEG encoded)
- `detections.<camera_id>` - YOLO detection results
- `tracks.<camera_id>` - ByteTrack tracking results  
- `coordinates.all` - Transformed world coordinates
- `analytics.results` - Analysis results (heatmaps, metrics)

### Configuration Structure

- `configs/cams.yaml` - Camera definitions with RTSP URLs, homography matrices, FPS settings
- `configs/system.env` - Environment variables for device selection, thresholds, performance tuning
- `configs/homography/` - Camera calibration matrices for coordinate transformation

### Testing Strategy

The system provides layered testing:
- `scripts/test_core_pipeline.py` - Basic ingestion→detection→tracking→API flow
- `scripts/test_full_pipeline.py` - Complete system including ReID and analytics
- `scripts/benchmark.py` - Performance measurement across all modules

Always run core pipeline test first to verify basic functionality before attempting full system test.

### Video Data Requirements

The system expects video files in `data/` directory:
- `data/reid0.mp4` - north_gate camera
- `data/reid1.mp4` - east_aisle camera  
- `data/reid2.mp4` - west_aisle camera
- `data/reid3.mp4` - south_exit camera

Or configure RTSP URLs in `configs/cams.yaml` for live camera feeds.