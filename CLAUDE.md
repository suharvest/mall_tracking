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

**IMPORTANT: Always use the unified startup script to avoid ZMQ conflicts and ensure proper module sequencing.**

```bash
# Complete system startup (RECOMMENDED)
python run_all.py

# System with automatic health monitoring and recovery (PRODUCTION)
python watchdog.py

# Alternative: Individual testing (for debugging only)
uv run python scripts/test_core_pipeline.py    # Core system test
uv run python scripts/test_full_pipeline.py    # Full system test  
uv run python scripts/benchmark.py             # Performance benchmarking

# Manual module startup (NOT RECOMMENDED - use run_all.py instead)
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

- **Message Queue**: ZMQ (ipc:///tmp/mall.zmq) for inter-module communication with msgpack serialization
- **Database**: DuckDB for trajectory and analytics data storage  
- **Configuration**: YAML for cameras (`configs/cams.yaml`) and ENV for system settings (`configs/system.env`)
- **Logging**: Centralized logging system with daily rotation in `logs/` directory
- **Device Support**: CPU, CUDA, and Apple Silicon (MPS) for PyTorch inference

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