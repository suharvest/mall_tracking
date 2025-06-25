# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 🛡️ 系统稳定性增强 (2025-06-25 更新)

### 重要修复: ReID服务崩溃问题
ReID模块曾经频繁出现SIGSEGV崩溃 (exit code -11)，已通过以下措施修复：

**1. 内存保护机制**
- 自动PyTorch CUDA缓存清理
- 定期垃圾回收和帧缓存过期清理  
- 内存不足检测和恢复

**2. 异常保护**
- 特征提取输入验证和数值稳定性检查
- Faiss索引边界检查和搜索结果验证
- 信号处理器实现优雅关闭

**3. 错误恢复**
- 连续错误监控和自动组件重置
- 渐进式延迟和优雅降级策略

**关键修复文件**: `mall_flow/reid/service.py`
**启动建议**: 生产环境使用 `python watchdog.py`，开发环境使用 `python run_all.py`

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
python watchdog.py                              # 带健康监控的系统启动 (生产环境推荐)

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
uv run python -m mall_flow.fusion.service      # 数据融合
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
3. **Re-identification** (`mall_flow/reid/`) - CNN + Faiss HNSW for cross-camera person matching
4. **Coordinate Projection** (`mall_flow/calib/`) - Homography transformation to unified floor coordinates
5. **Data Fusion** (`mall_flow/fusion/`) - Re-ID based track association and Kalman filtering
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
   - 订阅: SUB socket CONNECT 到 `ipc:///tmp/mall_backend.zmq`，订阅 `tracks.*` 和 `frames.*`
   - 发布: PUB socket CONNECT 到 `ipc:///tmp/mall_frontend.zmq`，发布 `reid.<camera_id>`

4. **坐标变换模块** (`calib/project.py`):
   - 订阅: SUB socket CONNECT 到 `ipc:///tmp/mall_backend.zmq`，订阅 `reid.*`
   - 发布: PUB socket CONNECT 到 `ipc:///tmp/mall_frontend.zmq`，发布 `projection.<camera_id>`

5. **数据融合模块** (`fusion/service.py`):
    - 订阅: SUB socket CONNECT 到 `ipc:///tmp/mall_backend.zmq`，订阅 `projection.*`
    - 发布: PUB socket CONNECT 到 `ipc:///tmp/mall_frontend.zmq`，发布 `fusion.global_tracks`

6. **API网关** (`api/main.py`):
   - 订阅: SUB socket CONNECT 到 `ipc:///tmp/mall_backend.zmq`，订阅 `fusion.global_tracks`

#### 关键架构点
- **BIND vs CONNECT**: 只有ZMQ代理使用BIND，所有其他模块使用CONNECT
- **zmq_utils.py**: 统一的连接管理，确保正确的端点连接
- **msgpack编码**: 使用 `msgpack.packb(data, use_bin_type=True)` 处理二进制数据
- **错误处理**: 在解包时使用 `raw=False, strict_map_key=False` 参数

#### 启动顺序 (关键)
1. **ZMQ代理服务** (必须首先启动，BIND端点)
2. **数据采集 & 检测模块**
3. **重识别模块**
4. **坐标变换模块**
5. **数据融合模块**
6. **API网关** (可以最后启动)

**重要**: 必须先启动ZMQ代理，否则其他模块无法连接！使用 `run_all.py` 或 `watchdog.py` 可确保正确的启动顺序。

## 测试与调试框架

系统已重新组织测试和调试工具，提供完整的诊断和验证能力：

### 测试框架 (tests/)
- **单元测试** (`tests/unit/`): 模块级功能测试
- **集成测试** (`tests/integration/`): 端到端流水线测试
- **独立测试** (`tests/standalone/`): 特定功能验证脚本
- **性能测试** (`tests/performance/`): 基准测试和性能分析

推荐测试顺序：
1. `tests/integration/test_core_pipeline.py` - 核心流水线测试（首次推荐）
2. `tests/integration/test_zmq_communication.py` - ZMQ通信验证
3. `tests/integration/test_full_pipeline.py` - 完整系统测试

### 调试工具 (debug/)
- **ZMQ通信调试**: `debug/debug_zmq.py`, `debug/debug_zmq_messages.py`
- **ReID模块调试**: `debug/debug_reid_detailed.py`, `debug/debug_reid_crash.py`
- **检测模块调试**: `debug/debug_detection.py`, `debug/debug_detection_loop.py`
- **空间融合调试**: `debug/debug_spatial_association.py`
- **系统监控**: `debug/monitor_frontend.py`, `debug/monitor_id_stability.py`
- **历史日志**: `debug/logs/` - 各种调试和系统运行日志

### 系统启动脚本
- `watchdog.py` - 生产环境监控启动（推荐）
- `run_all.py` - 开发环境统一启动

### 常见调试命令
```bash
# 监听ZMQ消息流（诊断模块间通信）
uv run python debug/debug_zmq.py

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

### 关键调试教训 (Key Debugging Lessons)

-   **`AttributeError` due to Config Access**: `detect` 模块曾因使用 `config_manager.config` (用于文件配置) 而非 `config_manager.env_config` (用于环境变量) 访问配置而崩溃。**教训**: 必须严格区分不同配置源的访问API。

-   **ZMQ Proxy Message Framing**: ZMQ的 `XPUB/XSUB` 代理模式会在消息前自动添加一个"订阅"帧，将一个`[topic, data]`消息变为`[subscription, topic, data]`。这会导致期望固定部分数量的消费者出现 `ValueError`。**教训**: ZMQ消费者必须编写得足够健壮，能够处理可变数量的消息部分，例如使用 `*_, topic, data = message_parts` 来安全地解包。

-   **Numpy Serialization `TypeError`**: `msgpack` 库无法直接序列化 `numpy.float32` 等Numpy原生数值类型。**教训**: 在通过ZMQ发送数据前，所有包含Numpy对象的字典或列表都必须被"净化"，将Numpy数值转换为标准的Python `float` 或 `int`。

-   **`KeyError` in Re-ID Service**: `reid` 服务曾因`tracks`数据比对应的`frames`数据先到达，导致查找帧数据时出现 `KeyError: 'jpeg_data'`。**教训**: 对于需要关联多个异步ZMQ主题的服务，必须实现一个内部缓存（例如基于时间戳的字典）。当一条数据到达时，先在缓存中查找其关联数据；如果未找到，则将当前数据存入缓存，等待其伙伴数据到达。

-   **ZMQ Socket Thread Safety**: 在`cam_ingest.py`中，多个摄像头线程并发访问同一个ZMQ发布者socket实例导致了 `AssertionError` 崩溃。**教训**: ZMQ socket实例本身不是线程安全的。如果多个线程需要通过同一个socket发送消息，必须使用 `threading.Lock` 来保护socket的访问。

-   **Frontend Blob vs. JSON**: 前端JS代码曾使用 `response.json()` 来处理从视频API返回的响应，但后端实际发送的是原始图像数据 (`image/jpeg`)。这导致了 `SyntaxError: Unexpected token`。**教训**: `fetch` API必须根据 `Content-Type` 使用正确的响应解析方法，对于图像应使用 `response.blob()`。

-   **Canvas Overlay for Bounding Boxes**: 在视频上绘制边界框的正确且高效的方式是在HTML中，将`<canvas>`元素绝对定位在`<video>`元素之上。**教训**: 视频播放和覆盖层（如边界框、标签）的渲染应在独立的循环中进行，并通过共享状态（如最新的边界框坐标）来同步，这样可以获得最佳性能并避免逻辑混淆。

### Critical Data Flow

Each module publishes/subscribes to specific ZMQ topics:
- `frames.<camera_id>` - Raw video frames (JPEG encoded)
- `detections.<camera_id>` - YOLO detection results
- `tracks.<camera_id>` - ByteTrack tracking results
- `reid.<camera_id>` - Re-identification results (with global_id)
- `projection.<camera_id>` - Projected world coordinates
- `fusion.global_tracks` - Final fused trajectory data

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

---

# PROJECT MEMORY - Mall Flow 系统关键信息

## 多摄像头融合系统 (核心新增功能)

### 融合算法架构
```
观测输入 → 时间对齐 → 空间关联 → 位置融合 → 时空约束 → 全局轨迹
```

### 关键模块位置
- **融合核心**: `mall_flow/fusion/core.py` - MultiCameraFusion类
- **空间关联**: `mall_flow/fusion/spatial.py` - Hungarian算法 + 重叠区域
- **位置融合**: `mall_flow/fusion/position.py` - 加权卡尔曼滤波
- **时空约束**: `mall_flow/fusion/constraints.py` - 速度/加速度/区域转换验证
- **轨迹管理**: `mall_flow/fusion/tracks.py` - 全局轨迹生命周期
- **融合服务**: `mall_flow/fusion/service.py` - ZMQ服务包装

### 启动顺序 (已更新)
```
1. ZMQ代理 (mall_flow.comm.zmq_proxy)
2. 数据采集 (mall_flow.ingest.cam_ingest)  
3. 目标检测 (mall_flow.detect.yolo)
4. 多摄像头融合 (mall_flow.fusion.service)  ← 新增
5. 重识别 (mall_flow.reid.service)
6. 坐标变换 (mall_flow.calib.project)
7. API网关 (mall_flow.api.main)
```

### 关键修复记录
1. **空间关联bug**: Hungarian算法自匹配问题 - 修复方法: `np.fill_diagonal(cost_matrix, 1e6)`
2. **时空约束警告**: 区分时间倒流和同时刻观测 - 修复: `dt < 0` vs `dt == 0`

### CITIC数据集配置
- **摄像头**: HallWide, HallSeg, PC, PF, Showroom (5个)
- **重叠区域**: hall_overlap, corridor_overlap, showroom_entrance (3个)
- **数据路径**: `../citic-mtmc-dataset/capture1/`

### 性能指标 (已测试)
- 融合延迟: ~19.5ms
- 吞吐量: ~51.2次/秒
- 空间关联准确率: 测试全通过
- 系统内存使用: 70.4% (32GB系统)

### 测试与调试目录结构
```
tests/
├── unit/          # 单元测试 (test_fusion.py)
├── integration/   # 集成测试 (test_core_pipeline.py)
└── performance/   # 性能测试

debug/             # 调试脚本和日志
├── debug_spatial_association.py
├── debug_zmq.py
└── *.log          # 调试日志

logs/              # 系统日志(按日期归档)
└── YYYY-MM-DD/
```

### ZMQ消息主题 (已更新)
- `frames.<camera_id>` - 原始视频帧
- `detections.<camera_id>` - YOLO检测结果
- `tracks.<camera_id>` - ByteTrack追踪结果
- `reid.<camera_id>` - Re-identification results (with global_id)
- `projection.<camera_id>` - Projected world coordinates
- `fusion.global_tracks` - Final fused trajectory data

### 关键测试命令
```bash
# 融合模块测试
uv run python tests/unit/test_fusion.py

# 空间关联调试
uv run python debug/debug_spatial_association.py

# 完整系统测试
python run_all.py

# 系统健康检查
curl "http://127.0.0.1:8000/healthz"
```

### 常见问题解决方案

#### 融合相关问题
1. **空间关联失败**: 检查重叠区域配置，使用debug脚本验证
2. **时空约束警告**: 正常现象，测试环境时间戳问题
3. **轨迹ID冲突**: 检查全局轨迹管理器状态
4. **性能瓶颈**: 调整融合间隔，检查观测缓冲区大小

#### 配置文件关键点
- `configs/cameras_enhanced.yaml`: 摄像头详细配置，包含标定参数
- `configs/floor_layout.yaml`: 楼层布局，重叠区域定义 (关键)
- `configs/homography/*.json`: 单应性变换矩阵 (9个文件)

### 架构设计原则
1. **模块解耦**: ZMQ代理实现松耦合通信
2. **容错设计**: 单模块故障不影响整体系统
3. **实时性**: 流式处理，低延迟设计 (<20ms融合)
4. **可扩展性**: 支持动态添加摄像头和算法
5. **可观测性**: 完整的日志和调试工具链

## 前端地图可视化系统 (2025-06-23 新增)

### 🗺️ 核心功能已完成
- ✅ **楼层平面图集成**: 真实CITIC楼层图作为地图背景
- ✅ **实时轨迹渲染**: 平滑动画显示人员移动轨迹
- ✅ **摄像头视野显示**: 可视化摄像头覆盖区域和位置
- ✅ **重叠区域高亮**: 多摄像头融合区域特殊标注
- ✅ **区域类型标注**: 大厅、走廊、展厅等功能区域分类
- ✅ **交互式控制**: 图层开关，参数调节，数据清除

### 技术实现要点
- **坐标系统**: 世界坐标 → 画布坐标的精确缩放转换
- **多层渲染**: 背景图像 + Canvas叠加 + 摄像头覆盖层
- **实时更新**: WebSocket数据流 + requestAnimationFrame渲染循环
- **性能优化**: 轨迹点限制，内存清理，平滑插值

### 关键文件位置
- **前端模板**: `mall_flow/api/templates/index.html` - 地图HTML结构
- **样式文件**: `mall_flow/api/static/css/main.css` - 地图可视化样式
- **JavaScript**: `mall_flow/api/static/js/main.js` - 地图渲染逻辑
- **地图资源**: `mall_flow/api/static/images/citic_map_765x405_cps.png`
- **布局配置**: `configs/floor_layout.yaml` - 楼层布局和区域定义
- **摄像头配置**: `configs/cameras_enhanced.yaml` - 包含visibility_polygon

### 前端功能特性
```javascript
// 地图显示选项
- showCameraViews: 摄像头视野开关
- showZoneAnnotations: 区域标注开关  
- showOverlapRegions: 重叠区域开关
- showTrajectoryLines: 轨迹线开关
- maxTrajectoryLength: 轨迹历史长度控制
```

### 可视化层级结构
```
1. 地图背景图像 (最底层)
2. 区域标注 (大厅、走廊等)
3. 摄像头视野范围 (可切换)
4. 重叠区域高亮 (融合关键区域)
5. 历史轨迹线 (平滑路径)
6. 当前人员位置 (实时圆点 + ID标签)
```

### API端点支持
- `GET /api/floor-layout` - 获取楼层布局配置
- `GET /api/cameras` - 获取摄像头配置 (含视野多边形)
- `GET /static/images/citic_map_765x405_cps.png` - 地图图像资源
- `WebSocket /ws` - 实时轨迹数据流

### 图例与交互
- **颜色编码**: 不同区域类型使用标准化颜色方案
- **虚线样式**: 重叠区域使用橙红色虚线边框特殊标识
- **动态标签**: 摄像头位置和区域名称实时显示
- **平滑动画**: 轨迹移动使用线性插值避免跳跃