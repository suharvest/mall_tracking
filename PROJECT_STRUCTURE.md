# Mall Flow - 项目结构总览 (V2 - 异步流水线)

## 📁 目录结构

```
mall_tracking/
├── 🚀 run_pipeline.py               # V2: 异步流水线主启动脚本
├── 📦 mall_flow/                    # 核心模块包
│   ├── 🎥 ingest/                   # 数据采集
│   │   └── async_cam_ingest.py     # 异步摄像头采集逻辑
│   ├── 🔍 detect/                   # 目标检测与追踪
│   │   ├── yolo.py                 # YOLOv8检测器 + ByteTrack
│   │   └── async_yolo.py           # 异步检测逻辑
│   ├── ⭐ fusion/                   # 多摄像头融合系统
│   │   ├── async_service.py        # 异步融合服务
│   │   └── kalman_filter.py        # 卡尔曼滤波器
│   ├── 🔄 reid/                     # 重识别服务
│   │   └── torchreid_extractor.py  # OSNet特征提取器
│   ├── 📐 calib/                    # 坐标变换
│   │   └── projector.py            # 单应性投影
│   ├── 🌐 api/                      # Web API与前端
│   │   ├── async_main.py           # FastAPI应用
│   │   ├── static/                 # CSS, JS, Images
│   │   └── templates/              # HTML模板
│   └── 🛠️ utils/                    # 工具模块
│       ├── config.py               # 配置管理
│       └── logger.py               # 日志系统
├── ⚙️ configs/                      # 配置文件
│   ├── cameras_enhanced.yaml       # 摄像头配置
│   ├── floor_layout.yaml           # 楼层布局
│   ├── system.env                  # 系统环境变量
│   └── homography/                 # 单应性矩阵
├── 🎯 models/                       # 模型文件
│   ├── reid/                       # ReID模型权重
│   └── yolov8*.pt                  # YOLO模型
├── 🧪 tests/                        # 测试
│   ├── unit/                       # 单元测试
│   ├── integration/                # 集成测试
│   ├── standalone/                 # 独立测试脚本
│   └── performance/                # 性能测试
├── 🐛 debug/                        # 调试工具
├── 📋 logs/                         # 系统日志
├── 📊 data/                         # 数据文件
├── 📝 docs/                         # 文档
│   ├── FRONTEND_DATA_FLOW.md       # 前端数据流文档
│   └── FRONTEND_API_REFERENCE.md   # API参考文档
├── 🧠 CLAUDE.md                     # 项目指南
├── 📝 README.md                     # 项目说明
└── 📦 pyproject.toml                # 项目配置
```

## 🔄 数据流向 (异步流水线)

```
FramePacket → [Frame Queue] → DetectionPacket → [Detection Queue] → DetectionWithFeature → [Feature Queue] → GlobalTrackUpdate → [Fusion Queue] → API Gateway
```

## 📡 关键模块与文件

| 路径 | 作用 |
|---|---|
| `run_pipeline.py` | **系统核心**。启动并管理整个异步流水线。 |
| `mall_flow/api/async_main.py` | **API网关**。FastAPI应用，HTTP/WebSocket服务。 |
| `mall_flow/detect/yolo.py` | `YOLODetector`类，YOLOv8 + ByteTrack。 |
| `mall_flow/reid/torchreid_extractor.py` | `TorchReidExtractor`类，OSNet特征提取。 |
| `mall_flow/fusion/async_service.py` | `AsyncFusionCore`，全局ID分配和轨迹管理。 |
| `mall_flow/calib/projector.py` | 像素→世界坐标投影。 |
| `configs/cameras_enhanced.yaml` | 摄像头URL、FPS、单应性矩阵路径。 |
| `configs/system.env` | 推理设备、日志级别、算法阈值。 |
| `configs/floor_layout.yaml` | 地图尺寸、区域、摄像头视野。 |
