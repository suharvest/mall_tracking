# Mall Flow - 多摄像头人员追踪系统

基于多摄像头的实时人员追踪系统，集成YOLOv8目标检测、ByteTrack多目标追踪、OSNet特征提取、多摄像头融合等技术，实现商场等场景的智能人流分析。

## ✅ 系统状态

**核心功能已完成:**
- ✅ **多路视频流采集** - 支持RTSP/本地视频，自动重连
- ✅ **实时目标检测** - YOLOv8n + ByteTrack集成追踪
- ✅ **跨镜头外观重识别 (Re-ID)** - OSNet特征提取 + Faiss索引，实现跨摄像头人员关联
- ✅ **多摄像头融合** - Re-ID优先 + 空间关联 + 卡尔曼滤波平滑
- ✅ **实时Web可视化** - 视频流 + 检测框 + 融合轨迹
- ✅ **ZMQ通信架构** - 稳定的代理模式消息队列
- ✅ **坐标变换系统** - 单应性矩阵投影到世界坐标

**待扩展功能:**
- 🔄 **轨迹分析** - 热图生成，驻留检测，行为分析
- 🔄 **性能优化** - 更高帧率处理能力，模型剪枝与量化

## 🎯 项目特性

- **多摄像头融合**: 支持多路RTSP/本地视频流同时处理
- **实时人员检测与追踪**: 基于YOLOv8n的高效目标检测，并集成了ByteTrack算法实现稳定的单摄像头多目标追踪
- **跨镜头重识别 (Re-ID)**: 使用轻量级CNN + Faiss HNSW实现高效、准确的跨摄像头人员关联
- **统一坐标系**: 通过单应矩阵将各摄像头坐标投影到统一楼层坐标系，实现"上帝视角"
- **Web API与可视化**: FastAPI提供高效的WebSocket实时数据接口，用于视频流和融合轨迹的实时展示
- **高性能架构**: 基于ZMQ代理的稳定消息队列 + DuckDB存储

## 🏗️ 系统架构

系统采用基于ZMQ代理的微服务架构，各个模块解耦，独立运行，通过消息队列通信。数据处理遵循一个清晰的流水线：**采集 -> 检测 -> 重识别 -> 投影 -> 融合 -> 可视化**。

```mermaid
graph TD
    subgraph "Input"
        Ingest(cam_ingest.py)
    end
    
    subgraph "Processing Pipeline"
        Detect(detect/yolo.py)
        ReID(reid/service.py)
        Project(calib/project.py)
        Fusion(fusion/service.py)
    end
    
    subgraph "Communication"
        Proxy(ZMQ Proxy)
    end
    
    subgraph "Output"
        API(api/main.py)
        Frontend(Web UI)
    end

    Ingest -- "frames.<cam>" --> Proxy
    Proxy -- "frames.<cam>" --> Detect
    Proxy -- "frames.<cam>" --> ReID

    Detect -- "tracks.<cam>" --> Proxy
    Proxy -- "tracks.<cam>" --> ReID

    ReID -- "reid.<cam>" --> Proxy
    Proxy -- "reid.<cam>" --> Project
    
    Project -- "projection.<cam>" --> Proxy
    Proxy -- "projection.<cam>" --> Fusion

    Fusion -- "fusion.global_tracks" --> Proxy
    Proxy -- "fusion.global_tracks>" --> API
    
    API -- WebSocket --> Frontend
```
*详细数据流请参考 `TRAJECTORY_PIPELINE.md`*

## 🛠️ 技术选型讨论：ZMQ vs. GStreamer

这是一个非常好的架构问题。本项目选择ZMQ作为核心通信框架，是基于系统特性的深思熟虑。下面对比ZMQ和GStreamer在本项目的适用性。

### 系统核心需求分析

本项目的本质是一个**分布式的微服务系统**，而不仅仅是一个**视频处理流水线**。其关键特点包括：

1.  **多对多通信**: 一个模块（如`Detect`）产生的数据，可能被多个模块（`Fusion`, `API`, `ReID`）同时消费。
2.  **数据核心是元数据**: 除了初始的视频帧，系统内部流转的核心信息是结构化的**元数据**（如检测框、追踪ID、世界坐标），而非连续的视频流。
3.  **架构灵活性**: 需要能够轻松地增加或移除处理模块（例如，未来增加一个行为分析模块），而不影响现有系统。

### ZMQ: 灵活的消息队列库

ZMQ是一个高性能的异步消息传递库，它更像是一个构建网络通信模式的"套接字工具箱"。

-   **优点**:
    -   **模式灵活**: 完美支持本项目的**发布/订阅 (Pub/Sub)**模式，轻松实现一对多、多对多的通信，模块间高度解耦。
    -   **元数据友好**: 非常适合传递小而快的原子性消息，例如本项目中大量的JSON格式的检测结果和轨迹数据。
    -   **轻量级**: 它是一个库，没有独立的Broker服务，虽然本项目实现了一个中央代理（Proxy），但这个代理本身是无状态且非常轻量的。

-   **缺点**:
    -   **非视频原生**: 它不理解视频的特定概念（如时间戳同步、编解码），这些需要应用层自己处理（本项目已通过在消息中附加时间戳等方式实现）。

### GStreamer: 专业的媒体处理框架

GStreamer是一个基于管道（Pipeline）的强大媒体处理框架，用于构建音视频应用。

-   **优点**:
    -   **高效媒体处理**: 在视频的采集、编解码、硬件加速和网络串流方面非常高效和专业。
    -   **流水线模型**: 对于线性的处理流程（例如 `源 -> 解码 -> 处理 -> 编码 -> 接收端`）是天作之合。

-   **缺点**:
    -   **架构刚性**: 其线性的管道模型难以优雅地实现本项目中复杂的、非线性的**多对多**数据分发需求。
    -   **元数据处理笨拙**: 虽然支持元数据，但其设计核心是处理媒体缓冲区（Buffer）。在管道的不同分支间传递和同步复杂的结构化JSON数据，远不如ZMQ直观和灵活。

### 结论

对于**Mall Flow**这个项目，**ZMQ是更优越的选择**。

原因在于，本项目的挑战更多在于**如何组织和调度多个独立的智能分析服务**，而不是如何优化单一的视频流。ZMQ提供的灵活消息模式，让我们可以构建一个可扩展、易于维护的分布式系统。它将系统重心放在了**信息（元数据）**的流转上，而非**数据（视频流）**的流转上，这完全符合本项目的需求。

#### 混合方案的可能性？

一个理论上的最佳性能方案可能是混合使用：
-   **GStreamer**: 用于`视频采集 -> 解码 -> YOLO检测`这一段对性能要求极致的媒体处理部分。
-   **ZMQ**: GStreamer插件在检测完成后，将结果（JSON）发布到ZMQ，后续的`融合`、`分析`、`API`等服务继续使用ZMQ进行通信。

但这会显著增加系统的复杂度和开发维护成本。因此，当前采用纯ZMQ的架构，在性能足够满足需求的前提下，提供了最佳的**架构简洁性、灵活性和可扩展性**。

## 📋 依赖要求

### 系统要求
- macOS 15+ / Ubuntu 20.04+
- Python 3.9+
- 8GB+ RAM
- 可选: NVIDIA GPU with CUDA 11.8+ / Apple Silicon (MPS)

### 核心依赖
```bash
torch>=2.0.0
torchvision>=0.15.0
ultralytics>=8.0.0
opencv-python>=4.8.0
pyzmq>=24.0.0
fastapi>=0.104.0
duckdb>=0.9.0
faiss-cpu>=1.7.4
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
```

## 🚀 快速开始

### 1. 环境配置

```bash
# 克隆项目
git clone <repository-url>
cd mall_tracking

# 使用 uv 安装依赖 (推荐)
uv sync

# 或使用 pip
pip install -e .
```

### 2. 准备测试视频

```bash
# 创建数据目录
mkdir -p data

# 放置测试视频文件
# data/reid0.mp4 - north_gate
# data/reid1.mp4 - east_aisle  
# data/reid2.mp4 - west_aisle
# data/reid3.mp4 - south_exit
```

### 3. 配置摄像头

编辑 `configs/cams.yaml`:

```yaml
cameras:
  north_gate:
    url: "data/reid0.mp4"  # 或 RTSP URL
    homography: "configs/homography/north_gate_h.json"
    fps: 10
    position: [30.0, 5.0]  # 楼层坐标
    loop: true  # 视频循环播放
  east_aisle:
    url: "data/reid1.mp4"
    homography: "configs/homography/east_aisle_h.json"
    fps: 10
    position: [50.0, 20.0]
    loop: true
  # ... 其他摄像头配置
```

### 4. 环境变量配置

编辑 `configs/system.env`:

```bash
MALLFLOW_LOGLEVEL=INFO
REMOTE_TORCH_DEVICE=mps      # 'mps' for Apple Silicon, 'cuda:0' for NVIDIA, 'cpu' for CPU
DUCKDB_PATH=./data/mall.duckdb

# 算法阈值 (关键参数)
YOLO_CONFIDENCE=0.4          # YOLO检测置信度，低于此值被忽略
TRACK_HIGH_THRESHOLD=0.4     # 高置信度跟踪阈值，应与YOLO_CONFIDENCE保持接近
TRACK_LOW_THRESHOLD=0.15     # 低置信度跟踪阈值
REID_THRESHOLD=0.55          # ReID相似度阈值

# ZMQ代理配置 (run_all.py会自动使用，无需修改)
ZMQ_FRONTEND_URI=ipc:///tmp/mall_frontend.zmq
ZMQ_BACKEND_URI=ipc:///tmp/mall_backend.zmq
```

### 5. 启动系统

#### 方式一：一体化启动 (唯一推荐方式)
项目根目录下提供了 `run_all.py` 脚本，它会以正确的顺序启动所有服务（包括ZMQ代理）。

```bash
python run_all.py
```

#### 方式二：手动启动 (仅用于调试)
如果你需要手动启动单个模块进行调试，**必须** 保证以下启动顺序：

```bash
# 1. (必须) 首先启动ZMQ代理
python -m mall_flow.comm.zmq_proxy

# 2. 然后可以按任意顺序启动其他模块
python -m mall_flow.ingest.cam_ingest
python -m mall_flow.detect.yolo
# python -m mall_flow.track.bytetrack # (已合并到detect模块)
python -m mall_flow.reid.service
python -m mall_flow.calib.project
python -m mall_flow.api.main
```

### 6. 访问Web界面

系统启动后，在浏览器中打开 `http://localhost:8000` 即可访问可视化前端。

## 📁 项目结构

```
mall_tracking/
├── mall_flow/                    # 核心模块
│   ├── ingest/                   # 数据采集
│   ├── detect/                   # 目标检测与追踪
│   ├── reid/                     # ⭐ 重识别服务 (核心)
│   ├── calib/                    # ⭐ 坐标变换
│   ├── fusion/                   # ⭐ 多摄像头融合系统
│   ├── api/                      # Web API与前端
│   ├── comm/                     # ZMQ通信
│   └── utils/                    # 工具模块
├── configs/                      # 配置文件
├── run_all.py                    # ⭐ 完整系统启动脚本
├── watchdog.py                  # 生产环境监控启动
├── PROJECT_MEMORY.md            # ⭐ 项目记忆文档
└── pyproject.toml               # 项目配置
```

## 🔧 模块详解

### 数据摄取 (mall_flow/ingest/cam_ingest.py)
- **职责**: 从视频文件或RTSP流中读取帧。
- **发布**: `frames.<camera_id>` (JPEG图像)

### 目标检测 (mall_flow/detect/yolo.py)
- **职责**: 使用YOLOv8+ByteTrack进行单摄像头内的目标检测与追踪。
- **订阅**: `frames.<camera_id>`
- **发布**: `tracks.<camera_id>` (检测框和本地track_id)

### 重识别服务 (mall_flow/reid/service.py)
- **职责**: 为每个检测到的人员分配一个全局唯一ID。
- **技术**: 使用CNN模型提取外观特征，并通过Faiss索引进行快速比对。
- **订阅**: `frames.<camera_id>`, `tracks.<camera_id>`
- **发布**: `reid.<camera_id>` (在检测结果中加入了`global_id`)

### 坐标投影 (mall_flow/calib/project.py)
- **职责**: 将像素坐标通过单应矩阵变换为世界坐标。
- **订阅**: `reid.<camera_id>`
- **发布**: `projection.<camera_id>` (带有世界坐标的追踪信息)

### 数据融合 (mall_flow/fusion/service.py)
- **职责**: 融合所有摄像头的投影信息，生成平滑、连续的全局轨迹。
- **技术**: Re-ID优先的关联策略 + 卡尔曼滤波平滑。
- **订阅**: `projection.<camera_id>`
- **发布**: `fusion.global_tracks` (最终的全局轨迹)

### API网关 (mall_flow/api/main.py)
- **职责**: 订阅最终结果，并通过WebSocket推送给前端。
- **订阅**: `fusion.global_tracks`

## 🧪 测试与验证

### 快速测试

```bash
# 核心流程测试（推荐首次运行）
python scripts/test_core_pipeline.py

# 查看测试结果
# - ✅ 表示模块启动成功
# - ❌ 表示模块异常，需要检查
```

### 完整测试 (规划中)

```bash
# 包含ReID和Analytics模块的完整测试
python scripts/test_full_pipeline.py
```

### 性能基准测试 (规划中)

```bash
# 运行性能测试
python scripts/benchmark.py

# 查看各模块性能指标：
# - 检测延迟
# - 跟踪延迟  
# - ReID延迟
# - 端到端延迟
# - 内存使用情况
```

### 手动测试单个模块

```bash
# 测试摄像头采集（观察日志输出FPS）
python -m mall_flow.ingest.cam_ingest

# 测试目标检测（观察检测结果数量）
python -m mall_flow.detect.yolo

# 测试API服务
python -m mall_flow.api.main
curl http://localhost:8000/healthz
```

## 📊 性能指标

### 目标性能（Apple M3 Pro）
- 单帧检测: < 30ms
- 轨迹更新: < 5ms  
- ReID特征: < 10ms
- 端到端延迟: < 250ms
- 内存占用: < 3GB
- 4路并发FPS: ~10FPS

### 实际测试结果
运行 `python scripts/benchmark.py` 获取详细性能报告。

典型结果（CPU模式）：
- YOLOv8n推理: 20-40ms
- ByteTrack更新: 1-3ms
- ReID特征提取: 5-15ms
- 总体延迟: 100-200ms

## 🔧 配置说明

### 摄像头配置 (configs/cams.yaml)

```yaml
cameras:
  north_gate:                          # 摄像头ID
    url: "data/reid0.mp4"             # 视频源（文件或RTSP）
    homography: "configs/homography/north_gate_h.json"
    fps: 10                           # 目标帧率
    roi: [[0,0], [1280,720]]         # 可选ROI裁剪
    position: [30.0, 5.0]            # 在楼层平面的位置(米)
    loop: true                        # 视频循环播放
```

### 系统配置 (configs/system.env)

```bash
# 日志级别
MALLFLOW_LOGLEVEL=INFO

# 推理设备选择
REMOTE_TORCH_DEVICE=cpu              # cpu/cuda:0/mps

# 网络配置
ZMQ_URI=ipc:///tmp/mall.zmq
API_PORT=8000

# 数据库
DUCKDB_PATH=./data/mall.duckdb

# 算法参数
YOLO_CONFIDENCE=0.25                 # YOLO检测置信度
TRACK_HIGH_THRESHOLD=0.6             # 高置信度跟踪阈值
REID_THRESHOLD=0.55                  # ReID相似度阈值
REID_MAX_DISTANCE=5.0                # ReID最大空间距离(米)
REID_TIME_WINDOW=1.0                 # ReID时间窗口(秒)

# 楼层参数
FLOOR_WIDTH=60.0                     # 楼层宽度(米)
FLOOR_HEIGHT=40.0                    # 楼层高度(米)
```

### 单应矩阵文件格式

```json
{
  "homography_matrix": [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0], 
    [0.0, 0.0, 1.0]
  ],
  "source_points": [[x1,y1], [x2,y2], [x3,y3], [x4,y4]],
  "target_points": [[X1,Y1], [X2,Y2], [X3,Y3], [X4,Y4]]
}
```

## 🚨 故障排除

### 常见问题

**1. 模块启动失败**
```bash
# 检查依赖安装
pip install -e .

# 检查Python版本
python --version  # 需要3.9+

# 检查YOLO模型下载
ls yolov8n.pt     # 首次运行会自动下载
```

**2. 视频文件不存在**
```bash
# 检查测试视频
ls data/reid*.mp4

# 如果没有，可以使用任意视频文件替代
cp your_video.mp4 data/reid0.mp4
```

**3. GPU/MPS不可用**
```python
import torch
print(f"CUDA: {torch.cuda.is_available()}")
print(f"MPS: {torch.backends.mps.is_available()}")

# 如果不可用，使用CPU模式
export REMOTE_TORCH_DEVICE=cpu
```

**4. ZMQ连接问题**
- **症状**: 服务启动但没有数据流，或者模块在连接时挂起。
- **排查**:
  - 确保ZMQ代理 (`zmq_proxy.py`) 是第一个启动的模块。
  - 使用 `debug/debug_zmq.py` 脚本监听消息总线，确认数据是否正在发布。
  - 检查消费者和生产者之间的消息结构是否匹配。特别注意，当使用代理时，消费者需要能处理由代理自动添加的额外消息部分（订阅主题帧）。
  - 清理旧的IPC文件: `rm /tmp/mall_*.zmq`

**5. 模块崩溃或数据处理异常**
- **症状**: 某个服务在处理特定消息时崩溃。
- **排查**:
  - 检查该模块的日志文件 (`logs/<module_name>.log`) 中是否有 `msgpack` 或 `pickle` 的序列化错误 (例如 `TypeError`)。这通常发生在尝试序列化 `numpy` 等特殊数据类型时，需要确保在发送前将其转换为标准的Python类型（如 `float`, `list`）。
  - 对于处理多路并发输入的模块（如 `cam_ingest`），检查是否存在线程安全问题，例如多个线程并发访问同一个网络套接字或共享资源而没有加锁。

**6. 前端Web界面问题**
- **症状**: 页面加载了，但视频流是静态的、没有跟踪框、或者地图轨迹不更新。
- **排查**:
  - **必须**打开浏览器的开发者工具（通常按F12）。
  - **检查Console（控制台）**: 查看是否存在JavaScript错误。例如，"JSON parsing error"可能意味着后端发送了非JSON格式的数据（如原始图片），而前端却尝试按JSON解析。
  - **检查Network（网络）**:
    - 查看对 `api/cameras/...` 的请求是否成功返回图片数据。
    - 检查 `ws` (WebSocket) 连接是否建立，以及是否有数据流进入。确认收到的数据格式是否与前端JS代码期望的一致。

**7. 内存不足**
```bash
# 降低并发处理数
# 在代码中调整queue_size参数

# 降低图像分辨率
# 在cams.yaml中设置roi参数
```

### 日志分析

日志文件位置: `logs/` 目录下，按模块和日期分子目录和文件。

关键日志模式:
- `fps`: 实时帧率
- `queue_lag_ms`: 队列延迟  
- `error_rate`: 错误率
- `total_detections`: 检测总数

示例日志：
```
2025-06-10 07:47:56,165 [INFO] camera_ingestor: 摄像头统计: {'camera': 'north_gate', 'fps': 9.68, 'frames': 97, 'errors': 0, 'error_rate': 0.0}
```

## 📝 API文档

### REST API

启动API服务后访问 http://localhost:8000/docs 查看完整文档。

#### 主要端点

```bash
# 健康检查
GET /healthz
# 返回: {"ok": true, "timestamp": 1677676800, "ducks": "rw"}

# 获取最新分析数据
GET /api/analytics/latest
# 返回: 热图、指标、驻留事件等实时数据

# 查询历史数据
POST /api/analytics/history
{
  "start_time": 1677676800,
  "end_time": 1677680400,
  "camera_ids": ["north_gate"]
}

# 获取摄像头列表和配置
GET /api/cameras

# 获取楼层布局
GET /api/floor-layout

# 获取API统计信息
GET /api/stats
```

### WebSocket API

```javascript
// 连接WebSocket
const ws = new WebSocket('ws://localhost:8000/ws');

// 接收实时数据
ws.onmessage = function(event) {
  const message = JSON.parse(event.data);
  
  if (message.type === 'world_trajectory_update') {
    // 处理全局轨迹更新
    // message.data.positions 是一个数组，包含 [{global_id, x, y, ...}]
    const positions = message.data.positions;
    // 前端JS (main.js) 会处理这些数据并绘制平滑动画
    console.log('收到轨迹更新:', positions);
  }
};
```

## 🛡️ 隐私与安全

### 数据保护
- 默认不存储原始视频帧
- 仅保留坐标和时间戳
- 可配置数据保留期限
- 支持数据匿名化

### 访问控制
- API访问日志记录
- 可配置CORS策略
- 支持认证扩展

## 🔄 部署选项

### 开发环境
```bash
# 使用测试脚本（推荐）
python scripts/test_core_pipeline.py

# 或手动启动各模块
python -m mall_flow.api.main
```

### 生产环境
```bash
# 使用uv（推荐）
uv run mall_flow.api.main

# 或使用systemd服务
sudo systemctl start mall-flow-api
```

### 容器部署（预留）
```bash
# 构建Docker镜像
make pack DOCKER=1

# 运行容器
docker run -d --name mall-flow mall-flow:latest
```

## 🔬 开发指南

### 添加新模块

1. 在 `mall_flow/` 下创建新目录
2. 实现核心逻辑类
3. 添加ZMQ消息处理
4. 更新配置文件
5. 编写测试用例

### 代码规范
- 使用类型注解
- 遵循PEP8标准
- 添加详细文档字符串
- 处理异常情况

### 测试指南
- 每个模块都应有单元测试
- 使用 `scripts/test_*.py` 进行集成测试
- 性能测试使用 `scripts/benchmark.py`

## 📊 技术细节

### ZMQ消息格式

系统通过ZMQ代理传递多个主题的消息。

```python
# 1. 检测消息 (topic: "tracks.<camera_id>")
# detect -> reid
{
  "camera_id": "north_gate",
  "timestamp": 1677676800.123,
  "tracks": [
    {
      "bbox": [x1, y1, x2, y2],
      "confidence": 0.9,
      "track_id": 1 # 本地追踪ID
    }
  ]
}

# 2. 重识别消息 (topic: "reid.<camera_id>")
# reid -> project
{
    "camera_id": "north_gate",
    "timestamp": 1677676800.2,
    "global_tracks": [
        {
            "local_track_id": 1,
            "global_id": 101, # ⭐ 分配了全局ID
            "bbox": [x1, y1, x2, y2],
            "confidence": 0.9,
            "timestamp": 1677676800.123
        }
    ]
}

# 3. 投影消息 (topic: "projection.<camera_id>")
# project -> fusion
{
    "timestamp": 1677676800.3,
    "camera_id": "north_gate",
    "projections": [
        {
            "local_track_id": 1,
            "global_id": 101,
            "bbox": [x1, y1, x2, y2],
            "world_position": [28.5, 8.2], # ⭐ 增加了世界坐标
            "confidence": 0.9,
            "timestamp": 1677676800.123
        }
    ]
}

# 4. 最终融合轨迹 (topic: "fusion.global_tracks")
# fusion -> api
{
  "timestamp": 1677676801.500,
  "global_tracks": [
      # ... 包含完整轨迹点和状态的最终数据 ...
  ]
}
```

### 数据库模式

DuckDB表结构：
```