# Mall Flow Tracking System

基于多摄像头的商场人流追踪系统，采用 YOLOv8 + ByteTrack + OSNet 技术栈实现实时人员检测、追踪和重识别。

## 🎯 项目特性

- **多摄像头融合**: 支持4路720p RTSP视频流同时处理
- **实时人员检测**: 基于YOLOv8n的高效目标检测
- **智能轨迹追踪**: ByteTrack算法实现稳定的多目标追踪
- **跨镜头重识别**: OSNet + Faiss HNSW实现跨摄像头人员关联
- **坐标系统一**: 单应矩阵投影到统一楼层坐标系
- **实时分析**: 人流热图、驻留分析、轨迹统计
- **Web Dashboard**: FastAPI + WebSocket实时数据展示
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
    E -->|gRPC| F[ReID Service - OSNet + Faiss HNSW]
  end

  subgraph Analytics
    F --> G[Homography Projection]
    G --> H[Trajectory Store - DuckDB]
    H --> I[Heatmap & Flow Engine]
  end

  subgraph Presentation
    I --> J[FastAPI Gateway]
    J --> K[[Vue Dashboard]]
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
zmq>=24.0.0
fastapi>=0.104.0
duckdb>=0.9.0
faiss-cpu>=1.7.4  # 或 faiss-gpu
torchreid>=1.4.0
```

## 🚀 快速开始

### 1. 环境配置

```bash
# 克隆项目
git clone <repository-url>
cd mall_tracking

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate  # Windows

# 安装依赖
pip install -e .

# 或使用 uv (推荐)
uv sync
```

### 2. 配置摄像头

编辑 `configs/cams.yaml`:

```yaml
cameras:
  north_gate:
    url: "rtsp://admin:password@10.0.0.11:554/stream1"
    homography: "configs/homography/north_gate_h.json"
    fps: 10
    position: [30.0, 5.0]  # 楼层坐标
```

### 3. 环境变量配置

编辑 `configs/system.env`:

```bash
MALLFLOW_LOGLEVEL=INFO
REMOTE_TORCH_DEVICE=cpu  # 或 cuda:0, mps
ZMQ_URI=ipc:///tmp/mall.zmq
DUCKDB_PATH=./data/mall.duckdb
```

### 4. 启动系统

```bash
# 启动完整系统
python -m mall_flow run

# 或启动单个模块
python -m mall_flow detect    # 仅检测模块
python -m mall_flow api       # 仅API网关
```

### 5. 访问Dashboard

打开浏览器访问：
- API文档: http://localhost:8000/docs
- 健康检查: http://localhost:8000/healthz
- WebSocket: ws://localhost:8000/ws

## 📁 项目结构

```
mall_tracking/
├── mall_flow/                 # 主包
│   ├── ingest/               # 数据摄取
│   │   └── cam_ingest.py    # 摄像头数据采集
│   ├── detect/               # 目标检测
│   │   └── yolo.py          # YOLOv8检测器
│   ├── track/                # 目标追踪
│   │   └── bytetrack.py     # ByteTrack追踪器
│   ├── reid/                 # 重识别
│   │   └── service.py       # OSNet + Faiss服务
│   ├── calib/                # 标定与投影
│   │   └── project.py       # 坐标变换
│   ├── analytics/            # 数据分析
│   │   └── core.py          # 热图、轨迹分析
│   ├── api/                  # API网关
│   │   └── main.py          # FastAPI服务
│   ├── utils/                # 工具模块
│   └── __main__.py           # 主入口
├── configs/                  # 配置文件
│   ├── cams.yaml            # 摄像头配置
│   ├── system.env           # 环境变量
│   └── homography/          # 单应矩阵文件
├── scripts/                  # 工具脚本
│   └── benchmark.py         # 性能测试
├── data/                     # 数据目录
├── logs/                     # 日志目录
└── pyproject.toml           # 项目配置
```

## 🔧 模块详解

### 数据摄取 (Ingest)
- 支持RTSP/HTTP视频流
- FFmpeg硬件解码加速
- 帧率控制和ROI裁剪
- ZMQ消息发布

### 目标检测 (Detection)
- YOLOv8n模型（轻量化）
- MPS/CUDA加速推理
- 置信度过滤
- 边界框输出

### 目标追踪 (Tracking)
- ByteTrack算法
- IoU匹配策略
- 轨迹生命周期管理
- 丢失目标恢复

### 重识别 (ReID)
- OSNet特征提取
- 512维特征向量
- Faiss HNSW近似搜索
- 空间-时间约束

### 坐标投影 (Projection)
- 单应矩阵变换
- 像素坐标→世界坐标
- 多摄像头统一坐标系
- 畸变校正支持

### 数据分析 (Analytics)
- KDE密度热图
- 驻留事件检测
- 轨迹聚类分析
- 实时指标计算

### API网关 (Gateway)
- RESTful API
- WebSocket实时推送
- 历史数据查询
- 跨域支持

## 🧪 测试与验证

### 性能基准测试

```bash
# 完整基准测试
python scripts/benchmark.py --iterations 100

# 单模块测试
python scripts/benchmark.py --module detect --iterations 50

# 保存结果
python scripts/benchmark.py --output benchmark_results.json
```

### 系统健康检查

```bash
# 检查API状态
curl http://localhost:8000/healthz

# 检查摄像头连接
curl http://localhost:8000/api/cameras

# 获取实时指标
curl http://localhost:8000/api/analytics/latest
```

## 📊 性能指标

### 目标性能（M3 Pro）
- 单帧检测: < 30ms
- 轨迹更新: < 5ms  
- ReID特征: < 10ms
- 端到端延迟: < 250ms
- 内存占用: < 3GB

### 实际测试结果
运行 `python scripts/benchmark.py` 获取详细性能报告。

## 🔧 配置说明

### 摄像头配置 (cams.yaml)

```yaml
cameras:
  camera_id:
    url: "rtsp://..."           # RTSP流地址
    homography: "path/to/h.json" # 单应矩阵文件
    fps: 10                      # 目标帧率
    roi: [[x1,y1], [x2,y2]]     # 感兴趣区域
    position: [x, y]             # 摄像头在楼层的位置
    rotation: 0.0                # 摄像头旋转角度
```

### 系统配置 (system.env)

```bash
# 日志级别
MALLFLOW_LOGLEVEL=INFO

# 推理设备
REMOTE_TORCH_DEVICE=cpu  # cpu/cuda:0/mps

# 网络配置
ZMQ_URI=ipc:///tmp/mall.zmq
GRPC_PORT=50051
API_PORT=8000

# 数据库
DUCKDB_PATH=./data/mall.duckdb

# 算法参数
YOLO_CONFIDENCE=0.25
TRACK_HIGH_THRESHOLD=0.6
REID_THRESHOLD=0.55

# 楼层参数
FLOOR_WIDTH=60.0
FLOOR_HEIGHT=40.0
```

## 🚨 故障排除

### 常见问题

**1. 摄像头连接失败**
```bash
# 检查RTSP连接
ffmpeg -i "rtsp://..." -t 10 test.mp4

# 检查网络连通性
ping camera_ip
```

**2. GPU/MPS不可用**
```python
import torch
print(f"CUDA: {torch.cuda.is_available()}")
print(f"MPS: {torch.backends.mps.is_available()}")
```

**3. 内存不足**
```bash
# 减少并发处理
export MAX_QUEUE_SIZE=50

# 降低图像分辨率
# 在cams.yaml中设置roi参数
```

**4. ZMQ连接问题**
```bash
# 检查端口占用
lsof -i :50051

# 清理IPC文件
rm /tmp/mall.zmq*
```

### 日志分析

日志文件位置: `logs/YYYY-MM-DD/`

关键日志模式:
- `fps`: 实时帧率
- `queue_lag_ms`: 队列延迟
- `error_rate`: 错误率
- `memory_mb`: 内存使用

## 📝 API文档

### REST API

```bash
# 获取最新分析数据
GET /api/analytics/latest

# 查询历史数据
POST /api/analytics/history
{
  "start_time": 1677676800,
  "end_time": 1677680400,
  "camera_ids": ["north_gate"]
}

# 获取摄像头列表
GET /api/cameras

# 获取楼层布局
GET /api/floor-layout
```

### WebSocket API

```javascript
const ws = new WebSocket('ws://localhost:8000/ws');

ws.onmessage = function(event) {
  const data = JSON.parse(event.data);
  
  if (data.type === 'analytics_update') {
    // 处理实时分析数据
    updateHeatmap(data.data.heatmaps);
    updateMetrics(data.data.metrics);
  }
};

// 发送心跳
ws.send(JSON.stringify({type: 'ping'}));
```

## 🛡️ 隐私与安全

### 数据保护
- 默认不存储原始视频帧
- 仅保留坐标和时间戳
- 30天数据自动清理
- 可配置数据脱敏

### 访问控制
- API访问日志
- 可配置CORS策略
- 支持身份验证扩展

## 🔄 部署选项

### 开发环境
```bash
python -m mall_flow run
```

### 生产环境
```bash
# 使用uv
uv run mall_flow run

# 或创建服务
systemctl start mall-flow
```

### Docker部署 (可选)
```bash
make pack DOCKER=1
docker run -d --name mall-flow mall-flow:latest
```

## 🤝 贡献指南

1. Fork项目
2. 创建功能分支
3. 提交更改
4. 运行测试
5. 创建Pull Request

### 代码规范
- 使用black格式化
- 遵循PEP8
- 添加类型注解
- 编写单元测试

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 📞 支持

- 文档: [Wiki](wiki)
- 问题报告: [Issues](issues)
- 讨论: [Discussions](discussions)

---

**注意**: 本系统为Demo版本，生产部署前请进行充分测试和安全评估。
