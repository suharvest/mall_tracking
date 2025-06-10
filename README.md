# Mall Flow Tracking System

基于多摄像头的商场人流追踪系统，采用 YOLOv8 + ByteTrack + ReID 技术栈实现实时人员检测、追踪和重识别。

## 🎯 项目特性

- **多摄像头融合**: 支持4路720p RTSP/本地视频流同时处理
- **实时人员检测**: 基于YOLOv8n的高效目标检测
- **智能轨迹追踪**: ByteTrack算法实现稳定的多目标追踪
- **跨镜头重识别**: 简化ReID网络 + Faiss HNSW实现跨摄像头人员关联
- **坐标系统一**: 单应矩阵投影到统一楼层坐标系
- **实时分析**: 人流热图、驻留分析、轨迹统计
- **Web API**: FastAPI + WebSocket实时数据接口
- **高性能架构**: ZMQ消息队列 + DuckDB存储

## 🏗️ 系统架构

```mermaid
flowchart LR
  subgraph Ingestion
    A[RTSP Camera ×4] -->|H264 TCP| B(Frame-Grab)
    B -->|ZMQ| C(Frame-Queue)
  end

  subgraph Perception
    C --> D[YOLOv8n Detector]
    D --> E[ByteTrack Tracker]
    E -->|ZMQ| F[ReID Service - Simple CNN + Faiss HNSW]
  end

  subgraph Analytics
    F --> G[Homography Projection]
    G --> H[Trajectory Store - DuckDB]
    H --> I[Heatmap & Flow Engine]
  end

  subgraph Presentation
    I --> J[FastAPI Gateway]
    J --> K[[Dashboard API]]
  end
```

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
REMOTE_TORCH_DEVICE=cpu  # 或 cuda:0, mps
ZMQ_URI=ipc:///tmp/mall.zmq
DUCKDB_PATH=./data/mall.duckdb
REID_THRESHOLD=0.55
REID_MAX_DISTANCE=5.0
REID_TIME_WINDOW=1.0
```

### 5. 启动系统

#### 方式一：启动单个模块
```bash
# 启动数据采集
python -m mall_flow.ingest.cam_ingest

# 启动目标检测
python -m mall_flow.detect.yolo

# 启动目标追踪  
python -m mall_flow.track.bytetrack

# 启动ReID服务
python -m mall_flow.reid.service

# 启动分析服务
python -m mall_flow.analytics.core

# 启动API网关
python -m mall_flow.api.main
```

#### 方式二：运行测试脚本
```bash
# 核心流程测试（推荐）
python scripts/test_core_pipeline.py

# 完整系统测试
python scripts/test_full_pipeline.py
```

### 6. 访问API

启动后可以访问：
- API文档: http://localhost:8000/docs
- 健康检查: http://localhost:8000/healthz
- 摄像头状态: http://localhost:8000/api/cameras
- 实时数据: http://localhost:8000/api/analytics/latest
- WebSocket: ws://localhost:8000/ws

## 📁 项目结构

```
mall_tracking/
├── mall_flow/                    # 主包
│   ├── __init__.py
│   ├── __main__.py              # 主入口（预留）
│   ├── ingest/                   # 数据摄取
│   │   ├── __init__.py
│   │   └── cam_ingest.py        # 摄像头数据采集
│   ├── detect/                   # 目标检测
│   │   ├── __init__.py
│   │   └── yolo.py              # YOLOv8检测器
│   ├── track/                    # 目标追踪
│   │   ├── __init__.py
│   │   └── bytetrack.py         # ByteTrack追踪器
│   ├── reid/                     # 重识别
│   │   ├── __init__.py
│   │   └── service.py           # 简化ReID + Faiss服务
│   ├── calib/                    # 标定与投影
│   │   ├── __init__.py
│   │   └── project.py           # 坐标变换
│   ├── analytics/                # 数据分析
│   │   ├── __init__.py
│   │   └── core.py              # 热图、轨迹分析
│   ├── api/                      # API网关
│   │   ├── __init__.py
│   │   └── main.py              # FastAPI服务
│   └── utils/                    # 工具模块
│       ├── __init__.py
│       ├── config.py            # 配置管理
│       ├── logger.py            # 日志系统
│       └── timing.py            # 性能测量
├── configs/                      # 配置文件
│   ├── cams.yaml               # 摄像头配置
│   ├── system.env              # 环境变量
│   └── homography/             # 单应矩阵文件
│       ├── north_gate_h.json
│       ├── east_aisle_h.json
│       ├── west_aisle_h.json
│       └── south_exit_h.json
├── scripts/                      # 测试脚本
│   ├── test_core_pipeline.py   # 核心流程测试
│   ├── test_full_pipeline.py   # 完整系统测试
│   └── benchmark.py            # 性能基准测试
├── data/                         # 数据目录
│   └── mall.duckdb            # DuckDB数据库
├── logs/                         # 日志目录
├── pyproject.toml               # 项目配置
├── README.md                    # 项目说明
├── DEVELOPER_GUIDE.md          # 开发指南
├── ARCHITECTURE_COMPARISON.md  # 架构对比
├── LICENSE                      # 许可证
└── Makefile                     # 构建脚本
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

**启动**: `python -m mall_flow.detect.yolo`

### 目标追踪 (mall_flow/track/bytetrack.py)
- ByteTrack算法，IoU匹配
- 轨迹生命周期管理
- 多摄像头独立跟踪
- 低置信度目标恢复机制

**启动**: `python -m mall_flow.track.bytetrack`

### 重识别服务 (mall_flow/reid/service.py)
- 简化的CNN特征提取网络（512维）
- Faiss HNSW索引加速检索
- 全局ID关联算法
- 空间-时间约束过滤
- 特征缓存和索引管理

**启动**: `python -m mall_flow.reid.service`

### 坐标投影 (mall_flow/calib/project.py)
- 单应矩阵变换实现
- 像素坐标→世界坐标
- 多摄像头统一坐标系
- 标定文件管理

### 数据分析 (mall_flow/analytics/core.py)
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

### 完整测试

```bash
# 包含ReID和Analytics模块的完整测试
python scripts/test_full_pipeline.py
```

### 性能基准测试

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
  const data = JSON.parse(event.data);
  
  if (data.type === 'analytics_update') {
    // 处理实时分析数据
    console.log('热图数据:', data.data.heatmaps);
    console.log('实时指标:', data.data.metrics);
    console.log('驻留事件:', data.data.residence_events);
  } else if (data.type === 'initial_data') {
    // 处理初始数据
    console.log('初始数据:', data.data);
  }
};

// 发送心跳
setInterval(() => {
  ws.send(JSON.stringify({type: 'ping'}));
}, 30000);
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

```python
# 帧数据消息 (topic: "frame.{camera_id}")
{
  "camera_id": "north_gate",
  "timestamp": 1677676800.123,
  "frame_number": 1234,
  "jpeg_data": b"...",  # JPEG编码的图像数据
  "width": 1280,
  "height": 720,
  "fps": 9.8
}

# 检测结果消息 (topic: "detections.{camera_id}")
{
  "camera_id": "north_gate", 
  "timestamp": 1677676800.123,
  "frame_number": 1234,
  "detections": [
    {
      "bbox": [x1, y1, x2, y2],
      "confidence": 0.85,
      "class_id": 0,
      "class_name": "person"
    }
  ]
}

# 跟踪结果消息 (topic: "tracks.{camera_id}")
{
  "camera_id": "north_gate",
  "timestamp": 1677676800.123,
  "tracks": [
    {
      "track_id": 1,
      "bbox": [x1, y1, x2, y2],
      "confidence": 0.85,
      "timestamp": 1677676800.123
    }
  ]
}
```

### 数据库模式

DuckDB表结构：
```sql
-- 位置数据表
CREATE TABLE positions (
  global_id INTEGER,
  x FLOAT,
  y FLOAT, 
  camera_id VARCHAR,
  timestamp TIMESTAMP,
  confidence FLOAT
);

-- 轨迹段表
CREATE TABLE trajectory_segments (
  global_id INTEGER,
  start_time TIMESTAMP,
  end_time TIMESTAMP,
  duration FLOAT,
  distance FLOAT,
  velocity FLOAT,
  cameras VARCHAR[]
);
```

## 🤝 贡献指南

1. Fork 项目
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

### 代码审查清单
- [ ] 代码遵循项目规范
- [ ] 添加了适当的测试
- [ ] 更新了相关文档
- [ ] 通过了所有测试

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 📞 支持与反馈

- 问题报告: [GitHub Issues](../../issues)
- 功能请求: [GitHub Discussions](../../discussions)
- 技术文档: [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md)

---

**注意**: 本系统为Demo版本，主要用于技术验证和原型开发。生产环境部署前请进行充分的测试、优化和安全评估。

## 🏆 致谢

感谢以下开源项目：
- [YOLOv8](https://github.com/ultralytics/ultralytics) - 目标检测
- [ByteTrack](https://github.com/ifzhang/ByteTrack) - 多目标跟踪  
- [Faiss](https://github.com/facebookresearch/faiss) - 相似性搜索
- [FastAPI](https://github.com/tiangolo/fastapi) - Web框架
- [DuckDB](https://github.com/duckdb/duckdb) - 数据库
