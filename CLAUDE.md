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

**ZMQ架构**: 使用ZMQ代理架构，由中央代理转发所有模块间的消息

```bash
# 推荐启动方法 (按正确顺序启动所有模块)
python run_all.py                               # 完整系统启动 (推荐)
python watchdog.py                              # 带健康监控的系统启动

# 系统测试
uv run python scripts/test_core_pipeline.py    # 核心管道测试 (推荐首次运行)
uv run python scripts/test_full_pipeline.py    # 完整系统测试  
uv run python scripts/benchmark.py             # 性能基准测试

# 手动模块启动 (调试用，必须按顺序)
# 1. 首先启动ZMQ代理 (必须首先启动)
uv run python -m mall_flow.comm.zmq_proxy     # ZMQ代理服务

# 2. 然后启动其他模块 (任意顺序)
uv run python -m mall_flow.ingest.cam_ingest   # 数据采集
uv run python -m mall_flow.detect.yolo         # 目标检测  
uv run python -m mall_flow.reid.service        # 重识别
uv run python -m mall_flow.calib.project       # 坐标变换
uv run python -m mall_flow.api.main            # API网关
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
2. **Object Detection & Tracking** (`mall_flow/detect/`) - YOLOv8n person detection + ByteTrack
3. **Re-identification** (`mall_flow/reid/`) - CNN + Faiss HNSW for cross-camera person matching (PLANNED)
4. **Coordinate Projection** (`mall_flow/calib/`) - Homography transformation to unified floor coordinates (PLANNED)
5. **Analytics** (`mall_flow/analytics/`) - Heatmap generation, trajectory analysis, dwelling detection (PLANNED)
6. **API Gateway** (`mall_flow/api/`) - FastAPI with REST endpoints and WebSocket streaming

### Key Architecture Points

- **Message Queue**: **ZMQ代理架构** (中央代理转发消息):
  - **Frontend**: `ipc:///tmp/mall_frontend.zmq` - 所有发布者连接的端点
  - **Backend**: `ipc:///tmp/mall_backend.zmq` - 所有订阅者连接的端点
  - **Serialization**: msgpack with binary-safe encoding (`use_bin_type=True`)
  - **Pattern**: 发布者CONNECT到frontend，订阅者CONNECT到backend
- **Database**: DuckDB for trajectory and analytics data storage  
- **Configuration**: YAML for cameras (`configs/cams.yaml`) and ENV for system settings (`configs/system.env`)
- **Logging**: Centralized logging system with daily rotation in `logs/` directory
- **Device Support**: CPU, CUDA, and Apple Silicon (MPS) for PyTorch inference

### 🔧 ZMQ通讯架构 (ZMQ代理模式)

**架构原则**: 使用中央ZMQ代理架构，确保可靠的消息转发和模块解耦

#### 核心设计
```
发布者模块 → [Frontend] ZMQ代理 [Backend] → 订阅者模块
```

#### ZMQ代理服务 (`mall_flow/comm/zmq_proxy.py`)
- **Frontend Socket**: XSUB, BIND到 `ipc:///tmp/mall_frontend.zmq`
- **Backend Socket**: XPUB, BIND到 `ipc:///tmp/mall_backend.zmq`
- **作用**: 接收所有发布者的消息，转发给所有订阅者

#### 模块连接模式
1. **数据采集模块** (`cam_ingest.py`):
   - 模式: PUB socket CONNECT 到 `ipc:///tmp/mall_frontend.zmq`
   - 发布: `frames.<camera_id>` 主题

2. **检测与追踪模块** (`yolo.py`):
   - 订阅: SUB socket CONNECT 到 `ipc:///tmp/mall_backend.zmq`，订阅 `frames.*`
   - 发布: PUB socket CONNECT 到 `ipc:///tmp/mall_frontend.zmq`，发布 `tracks.<camera_id>` 主题

3. **重识别模块** (`reid/service.py`):
   - 订阅: SUB socket CONNECT 到 `ipc:///tmp/mall_backend.zmq`，订阅 `tracks.*`
   - 发布: PUB socket CONNECT 到 `ipc:///tmp/mall_frontend.zmq`，发布重识别结果

4. **坐标变换模块** (`calib/project.py`):
   - 订阅: SUB socket CONNECT 到 `ipc:///tmp/mall_backend.zmq`，订阅 `tracks.*`
   - 发布: PUB socket CONNECT 到 `ipc:///tmp/mall_frontend.zmq`，发布 `coordinates.*`

5. **API网关** (`api/main.py`):
   - 订阅: SUB socket CONNECT 到 `ipc:///tmp/mall_backend.zmq`，订阅所有主题

#### 关键架构点
- **BIND vs CONNECT**: 只有ZMQ代理使用BIND，所有其他模块使用CONNECT
- **zmq_utils.py**: 统一的连接管理，确保正确的端点连接
- **msgpack编码**: 使用 `msgpack.packb(data, use_bin_type=True)` 处理二进制数据
- **错误处理**: 在解包时使用 `raw=False, strict_map_key=False` 参数

#### 启动顺序 (关键)
1. **ZMQ代理服务** (必须首先启动，BIND端点)
2. **其他模块** (任意顺序，都CONNECT到代理)
3. **API网关** (可以最后启动)

**重要**: 必须先启动ZMQ代理，否则其他模块无法连接！使用 `run_all.py` 可确保正确的启动顺序。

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
tail -f logs/api.log       # API网关日志

# 检查ZMQ socket文件
ls -la /tmp/mall_*.zmq
lsof /tmp/mall_frontend.zmq
lsof /tmp/mall_backend.zmq

# 检查系统配置
cat configs/system.env | grep -E "(CONFIDENCE|THRESHOLD)"
```

### 常见问题诊断

1. **ZMQ通信失败** - 确保ZMQ代理先启动，使用 `debug_zmq.py` 检查消息流
2. **检测不工作** - 检查YOLO置信度阈值 (`configs/system.env`)
3. **前端无视频** - 检查数据采集模块和API帧端点，确认API网关接收到消息
4. **模块启动失败** - 使用 `run_all.py` 统一启动，确保ZMQ代理先启动
5. **API网关无数据** - 检查API统计 `/api/stats` 中的 `total_messages_received` 是否为0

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