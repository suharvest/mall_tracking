# Mall Flow - 多摄像头人员追踪系统 (V2 - 异步流水线)

> **合规与资产范围说明（Commercial vs Research Archive）**
> - 本仓库代码采用 **MIT** 许可，三层模型/素材许可清单详见 [LICENSES.md](LICENSES.md) 与 `configs/models_manifest.json` / `configs/demo_sources.csv`。
> - 商用方案与默认容器演示（`docker-compose.jetson.yml` / `docker-compose.rk.yml`）使用 **Apache-2.0 YOLOX-Tiny + Intel OpenVINO `person-reidentification-retail-0287`（经项目负责人批准接入，可通过 `REID_BACKEND=histogram` 切换回零权重 MIT 外观直方图回退）**、`configs/cameras_demo.yaml`（CC0 演示片）与原创 MIT 底图 `configs/floor_layout_demo.yaml`（`mall_flow/api/static/images/demo_floor_plan.png`）。
> - **默认离线演示透明说明 / Offline Demo Disclosure**：默认离线演示（`configs/cameras_demo.yaml` 与 `configs/demo_sources.csv`）由单一 **CC0 1.0** 公共领域广角实拍（Wikimedia Commons `File:DiagonalCrosswalkYongeDundas.webm`）按 **45%–50%** 物理视场重叠切分为 3 路同步虚拟子摄像头（`demo_overlap_{west,center,east}.mp4`）并配精确 2D 投影单应矩阵，用于在无 RTSP 现场设备时开箱演示真实跨镜融合与连续合并轨迹；生产部署请替换为实际多机位 RTSP 流与现场标定参数。（*The default offline demo splits a single CC0 wide-angle clip into 3 spatially overlapping virtual sub-cameras with exact projective homographies to demonstrate real multi-camera ID merging and continuous trajectories out of the box; replace with live multi-angle RTSP cameras and site calibration for production deployments.*）
> - 仓库中保留的旧版 CITIC 资产（`mall_flow/api/static/images/floor_plan.png`、`configs/floor_layout.yaml`、`configs/homography/{HallWide,HallSeg,PC,PF,Showroom}_h.json`、`eval/datasets/citic_calibrated_bench.json`）衍生自 `GTEC-UDC/citic-mtmc-dataset`（**CC BY-NC-SA 4.0**），**仅作非商用研究与基准归档保留，不包含在商用方案的默认演示部署中**。

基于多摄像头的实时人员追踪系统，采用**单进程异步流水线架构**，集成YOLOv8目标检测、ByteTrack多目标追踪、OSNet特征提取、多摄像头融合等技术，实现商场等场景的智能人流分析。

## ✅ 系统状态 (V2架构)

**核心功能已完成:**
- ✅ **异步视频流采集** - 支持RTSP/本地视频，使用PyAV进行高效解码。
- ✅ **实时目标检测** - YOLOv8n + ByteTrack集成追踪。
- ✅ **跨镜头外观重识别 (Re-ID)** - OSNet特征提取 + 异步融合服务。
- ✅ **多摄像头融合** - 基于位置和特征的关联 + 卡尔曼滤波平滑。
- ✅ **实时Web可视化** - FastAPI + WebSocket，实现视频流、检测框和融合轨迹的实时展示。
- ✅ **单进程高性能** - 基于 `asyncio` 和内存队列，无ZMQ/多进程开销，延迟更低。
- ✅ **坐标变换系统** - 单应性矩阵投影到世界坐标。
- ✅ **前端地图可视化** - 实时轨迹地图 + 摄像头视野覆盖 + 交互控制。

**待扩展功能:**
- 🔄 **轨迹分析** - 热图生成，驻留检测，行为分析。
- 🔄 **性能优化** - 模型剪枝与量化。

## 🎯 项目特性

- **高性能异步架构**: 采用单进程、事件驱动的异步模型，显著降低了模块间通信延迟。
- **多摄像头融合**: 支持多路RTSP/本地视频流同时处理。
- **实时人员检测与追踪**: 基于YOLOv8n的高效目标检测，并集成了ByteTrack算法实现稳定的单摄像头多目标追踪。
- **跨镜头重识别 (Re-ID)**: 使用轻量级CNN + 优化的关联算法，实现高效、准确的跨摄像头人员关联。
- **统一坐标系**: 通过单应矩阵将各摄像头坐标投影到统一楼层坐标系，实现"上帝视角"。
- **Web API与可视化**: FastAPI提供高效的WebSocket实时数据接口，用于视频流和融合轨迹的实时展示。
- **实时地图可视化**: 楼层平面图 + 轨迹渲染 + 摄像头视野显示 + 交互式控制。

## 🏗️ 系统架构 (V2 - 异步流水线)

系统采用单进程异步流水线模型，所有模块作为协程运行，通过 `asyncio.Queue` 在内存中高效地传递数据。这种设计消除了多进程和ZMQ的开销，使得数据处理更直接、延迟更低。

```mermaid
graph TD
    subgraph "Async Pipeline (run_pipeline.py)"
        A[Frame Generators] -- FramePacket --> B(Frame Queue);
        B -- FramePacket --> C[Detection Worker];
        C -- DetectionPacket --> D(Detection Queue);
        D -- DetectionPacket --> E[Re-ID Feature Worker];
        E -- DetectionWithFeature --> F(Feature Queue);
        F -- DetectionWithFeature --> G[Fusion Worker];
        G -- GlobalTrackUpdate --> H(Fusion Queue);
    end

    subgraph "API Gateway (FastAPI)"
        I[API & WebSocket Server]
        H -- GlobalTrackUpdate --> I;
        A -- Caches Latest Frames --> I;
        C -- Caches Latest Detections --> I;
    end
    
    subgraph "Frontend"
      J((Web UI))
    end

    I -- Trajectory (WebSocket) --> J;
    J -- Request Frame (HTTP) --> I;
    I -- Frame Data (JPEG) --> J;
    J -- Request Detections (HTTP) --> I;
    I -- Detections with GlobalID --> J;

```
*该架构在 `run_pipeline.py` 中实现。*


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
fastapi>=0.104.0
uvicorn>=0.20.0
av>=11.0.0  # PyAV for video decoding
numpy>=1.24.0
# ZMQ and other dependencies may be required for legacy scripts
```

## 🚀 快速开始

### 1. 环境配置

```bash
# 克隆项目
git clone <repository-url>
cd mall_tracking

# 使用 uv 安装依赖 (推荐)
uv sync

# 或使用 pip (如果uv.lock有更新，建议重新生成)
# pip install -r requirements.txt
```

### 2. 准备测试视频

将CITIC数据集或您自己的视频文件放置在 `citic-mtmc-dataset/capture1/` 目录下。

### 3. 配置摄像头

编辑 `configs/cameras_enhanced.yaml`:

```yaml
cameras:
  HallWide:
    url: "../citic-mtmc-dataset/capture1/HallWide.mp4" # 或 RTSP URL
    homography_path: "configs/homography/HallWide_h.json"
    fps: 10
    position: [12.0, 1.5, 3.0] # 楼层坐标
    # ... 其他摄像头
```

### 4. 环境变量配置

编辑 `configs/system.env`:

```bash
MALLFLOW_LOGLEVEL=INFO
REMOTE_TORCH_DEVICE=mps      # 'mps' for Apple Silicon, 'cuda:0' for NVIDIA, 'cpu' for CPU

# 算法阈值 (关键参数)
YOLO_CONFIDENCE=0.3          # YOLO检测置信度
REID_THRESHOLD=0.75          # ReID相似度阈值 (V2架构下要求更高)
```

### 5. 启动系统

**直接运行异步流水线 (推荐):**

```bash
python run_pipeline.py
```

该脚本会启动包含所有数据处理环节和API服务的单进程应用。

### 6. 访问Web界面

系统启动后，在浏览器中打开 `http://localhost:8000` 即可访问可视化前端。

## 📁 项目结构 (V2核心)

```
mall_tracking/
├── run_pipeline.py               # ⭐ V2架构: 异步流水线主启动脚本
├── mall_flow/                    # 核心模块
│   ├── api/async_main.py         # FastAPI应用和API网关
│   ├── ingest/async_cam_ingest.py # V2: 异步摄像头采集逻辑
│   ├── detect/async_yolo.py      # V2: 异步YOLO检测逻辑
│   ├── reid/torchreid_extractor.py # V2: OSNet特征提取器
│   ├── fusion/async_service.py   # V2: 异步融合服务
│   └── utils/                    # 工具模块
├── configs/                      # 配置文件
│   ├── cameras_enhanced.yaml     # V2: 主要摄像头配置文件
│   └── system.env                # 系统环境变量
├── CLAUDE.md                     # ⭐ 项目记忆文档 (包含关键信息)
└── pyproject.toml                # 项目配置
```

## 🔧 模块详解 (V2架构)

### 帧生成器 (`run_pipeline.py`)
- **职责**: 从视频文件或RTSP流中异步读取帧，使用PyAV解码。
- **输出**: `FramePacket` 到帧队列。

### 检测工作器 (`run_pipeline.py`)
- **职责**: 使用YOLOv8+ByteTrack进行单摄像头内的目标检测与追踪，并投影坐标。
- **输入**: `FramePacket` 从帧队列。
- **输出**: `DetectionPacket` (包含世界坐标) 到检测队列。

### Re-ID特征提取工作器 (`run_pipeline.py`)
- **职责**: 为每个检测到的人员裁剪图像并提取外观特征。
- **输入**: `DetectionPacket` 从检测队列。
- **输出**: `DetectionWithFeature` 到特征队列。

### 融合工作器 (`run_pipeline.py`)
- **职责**: 融合所有摄像头的观测数据，分配全局ID，生成平滑、连续的全局轨迹。
- **技术**: 基于位置和特征的关联策略 + 卡尔曼滤波平滑。
- **输入**: `DetectionWithFeature` 从特征队列。
- **输出**: `GlobalTrackUpdate` 到融合队列。

### API网关 (`mall_flow/api/async_main.py`)
- **职责**: 作为流水线的一部分运行，处理HTTP请求并通过WebSocket将最终结果推送给前端。
- **输入**: 从流水线的各个阶段缓存数据，并从融合队列获取实时轨迹。


## 🚨 故障排除 (V2架构)

### 常见问题

**1. 模块启动失败**
- 检查 `uv sync` 是否成功安装了所有依赖，特别是`av`。
- 检查Python版本 (`python --version`)，需要3.9+。

**2. 视频文件不存在**
- 检查 `configs/cameras_enhanced.yaml` 中的 `url` 路径是否正确。

**3. GPU/MPS不可用**
- 检查 `REMOTE_TORCH_DEVICE` 环境变量。
- 运行 `python -c "import torch; print(torch.backends.mps.is_available())"` 进行检查。

**4. 前端Web界面问题**
- **必须**打开浏览器的开发者工具（通常按F12）。
- **检查Console（控制台）**: 查看是否存在JavaScript错误。
- **检查Network（网络）**: 
    - 查看对 `/api/cameras/.../frame` 和 `/api/cameras/.../detections` 的请求是否成功返回数据。
    - 检查 `ws` (WebSocket) 连接是否建立。

**5. 性能问题**
- 适当降低 `configs/cameras_enhanced.yaml` 中摄像头的 `fps`。
- 如果使用CPU，性能会显著低于GPU/MPS。

---
(旧版ZMQ架构信息已省略)
