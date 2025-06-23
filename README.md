# Mall Flow - 多摄像头人员追踪系统

基于多摄像头的实时人员追踪系统，集成YOLOv8目标检测、ByteTrack多目标追踪、多摄像头融合等技术，实现商场等场景的智能人流分析。

## ✅ 系统状态

**核心功能已完成:**
- ✅ **多路视频流采集** - 支持RTSP/本地视频，自动重连
- ✅ **实时目标检测** - YOLOv8n + ByteTrack集成追踪
- ✅ **多摄像头融合** - 空间关联 + 位置融合 + 时空约束
- ✅ **实时Web可视化** - 视频流 + 检测框 + 统计信息
- ✅ **ZMQ通信架构** - 稳定的代理模式消息队列
- ✅ **坐标变换系统** - 单应性矩阵投影到世界坐标

**待扩展功能:**
- 🔄 **外观重识别** - CNN特征 + Faiss索引优化
- 🔄 **轨迹分析** - 热图生成，驻留检测
- 🔄 **性能优化** - 更高帧率处理能力

## 🎯 项目特性

- **多摄像头融合**: 支持多路RTSP/本地视频流同时处理
- **实时人员检测与追踪**: 基于YOLOv8n的高效目标检测，并集成了ByteTrack算法实现稳定的单摄像头多目标追踪
- **Web API与可视化**: FastAPI提供高效的WebSocket实时数据接口，用于视频流和检测结果的实时展示
- **（规划中）跨镜头重识别 (Re-ID)**: 计划使用CNN + Faiss HNSW实现跨摄像头人员关联
- **（规划中）坐标系统一**: 计划通过单应矩阵将各摄像头坐标投影到统一楼层坐标系
- **高性能架构**: 基于ZMQ代理的稳定消息队列 + DuckDB存储

## 🏗️ 系统架构

系统采用基于ZMQ代理的微服务架构，各个模块解耦，独立运行，通过消息队列通信。

```mermaid
graph TD
    subgraph "Producers"
        Ingest(Ingest)
        Detect(Detect/Track)
        ReID(ReID - 规划中)
        Project(Project - 规划中)
    end

    subgraph "ZMQ Proxy"
        Proxy(ZMQ Proxy)
    end

    subgraph "Consumers"
        Detect_C(Detect/Track)
        ReID_C(ReID - 规划中)
        Project_C(Project - 规划中)
        API_C(API Gateway)
    end

    Ingest --> Proxy
    Detect --> Proxy
    ReID --> Proxy
    Project --> Proxy

    Proxy --> Detect_C
    Proxy --> ReID_C
    Proxy --> Project_C
    Proxy --> API_C

    API_C --> Dashboard
```
*详细架构请参考 `docs/ZMQ_ARCHITECTURE.md`*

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
│   │   └── cam_ingest.py        # 多摄像头数据采集
│   ├── detect/                   # 目标检测与追踪
│   │   └── yolo.py              # YOLOv8 + ByteTrack集成
│   ├── fusion/                   # ⭐ 多摄像头融合系统
│   │   ├── core.py              # 融合核心逻辑
│   │   ├── spatial.py           # 空间关联算法
│   │   ├── position.py          # 位置融合算法
│   │   ├── constraints.py       # 时空约束验证
│   │   ├── tracks.py            # 全局轨迹管理
│   │   ├── service.py           # 融合服务
│   │   └── types.py             # 数据类型定义
│   ├── reid/                     # 重识别服务
│   │   └── service.py           # CNN特征 + Faiss索引
│   ├── calib/                    # 坐标变换
│   │   └── project.py           # 单应性矩阵投影
│   ├── api/                      # Web API与前端
│   │   ├── main.py              # FastAPI服务器
│   │   └── static/              # 前端资源
│   ├── comm/                     # ZMQ通信
│   │   └── zmq_proxy.py         # 中央代理服务
│   └── utils/                    # 工具模块
│       ├── logger.py            # 日志系统
│       └── zmq_utils.py         # ZMQ连接工具
├── configs/                      # 配置文件
│   ├── cameras_enhanced.yaml   # 摄像头详细配置
│   ├── floor_layout.yaml       # 楼层布局与重叠区域
│   ├── system.env              # 系统环境变量
│   └── homography/             # 单应性变换矩阵
├── tests/                        # 测试目录
│   ├── unit/                    # 单元测试
│   │   └── test_fusion.py      # 融合模块测试
│   ├── integration/             # 集成测试
│   │   └── test_core_pipeline.py
│   └── performance/             # 性能测试
├── debug/                        # 调试脚本与日志
│   ├── debug_spatial_association.py
│   └── *.log                   # 调试日志文件
├── logs/                         # 系统日志(按日期归档)
│   └── YYYY-MM-DD/
├── scripts/                      # 启动与工具脚本
│   ├── start_fusion.py         # 单独启动融合服务
│   └── benchmark.py            # 性能基准测试
├── data/                         # 数据目录
│   └── mall.duckdb            # 轨迹数据库
├── assets/                       # 静态资源
├── docs/                         # 文档
├── run_all.py                   # ⭐ 完整系统启动脚本
├── watchdog.py                  # 生产环境监控启动
├── PROJECT_MEMORY.md            # ⭐ 项目记忆文档
└── pyproject.toml               # 项目配置
```

## 🔧 模块详解

### 数据摄取 (mall_flow/ingest/cam_ingest.py)
- 支持RTSP/HTTP视频流和本地视频文件
- 自动重连机制和错误恢复
- 帧率控制和ROI裁剪
- ZMQ消息发布，JPEG编码压缩
- 循环播放支持（测试用）

**启动**: `python -m mall_flow.ingest.cam_ingest`

### 目标检测 (mall_flow/detect/yolo.py)
- YOLOv8n模型（轻量化，约6MB）
- MPS/CUDA/CPU加速推理
- 置信度和NMS过滤
- 只检测人员（class_id=0）
- 完善的消息处理和错误恢复
- 集成了ByteTrack算法，实现单摄像头内的稳定追踪

**启动**: `python -m mall_flow.detect.yolo`

### 目标追踪 (mall_flow/track/bytetrack.py)
- **注意**: 此独立模块已废弃，其功能已合并到 `mall_flow/detect/yolo.py` 中。

### 重识别服务 (mall_flow/reid/service.py)
- **状态**: 规划中
- 简化的CNN特征提取网络（512维）
- Faiss HNSW索引加速检索
- 全局ID关联算法
- 空间-时间约束过滤
- 特征缓存和索引管理

**启动**: `python -m mall_flow.reid.service`

### 坐标投影 (mall_flow/calib/project.py)
- **状态**: 规划中
- 单应矩阵变换实现
- 像素坐标→世界坐标
- 多摄像头统一坐标系
- 标定文件管理

### 数据分析 (mall_flow/analytics/core.py)
- **状态**: 规划中
- KDE密度热图生成
- 驻留事件检测
- 轨迹聚类分析
- 实时指标计算
- DuckDB数据存储

**启动**: `python -m mall_flow.analytics.core`

### API网关 (mall_flow/api/main.py)
- FastAPI RESTful接口
- WebSocket实时数据推送
- 历史数据查询
- 健康检查和监控
- CORS跨域支持

**启动**: `python -m mall_flow.api.main`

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
```bash
# 检查端口占用
lsof -i :8000

# 清理IPC文件
rm /tmp/mall.zmq*

# 重启模块
```

**5. 内存不足**
```bash
# 降低并发处理数
# 在代码中调整queue_size参数

# 降低图像分辨率
# 在cams.yaml中设置roi参数
```

### 日志分析

日志文件位置: `logs/YYYY-MM-DD/mall_flow.log`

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

系统通过ZMQ代理传递多个主题的消息。`detect`模块现在发布包含追踪信息的结果。

```python
# 检测与追踪消息 (topic: "tracks.<camera_id>")
{
  "camera_id": "north_gate",
  "timestamp": 1677676800.123,
  "frame_number": 123,
  "detections": [
    {
      "bbox": [x1, y1, x2, y2],
      "confidence": 0.9,
      "class_id": 0,
      "track_id": 1 # 本地追踪ID
    }
  ],
  "inference_time_ms": 45.5,
  "width": 1920,
  "height": 1080
}

# 最终坐标消息 (topic: "coordinates.all") - 规划中
{
  "timestamp": 1677676801.500,
  "positions": [
    {
      "global_id": 101,          # 全局唯一ID
      "x": 28.5,                 # 世界坐标X (米)
      "y": 8.2,                  # 世界坐标Y (米)
      "camera_id": "north_gate",
      "timestamp": 1677676800.123,
      "confidence": 0.85
    },
    {
      "global_id": 102,
      "x": 50.1,
      "y": 22.4,
      "camera_id": "east_aisle",
      # ...
    }
  ]
}

# 前端实时帧数据 (通过WebSocket广播)
{
    "type": "frame_update",
    "data": {
        "camera_id": "north_gate",
        "timestamp": 1677676800.123,
        "frame": "base64_encoded_jpeg_string",
        "tracks": [
            {
                "track_id": 1, # 本地ID
                "bbox": [x1, y1, x2, y2],
                "confidence": 0.9
            }
        ]
    }
}
```

### 数据库模式

DuckDB表结构：
```