# Mall Flow - 项目结构总览 (V2 - 异步流水线)

## 📁 目录结构

```
mall_tracking/
├── 📦 mall_flow/                    # 核心模块包
│   ├── 🎥 ingest/                   # 数据采集
│   │   └── async_cam_ingest.py     # V2: 异步摄像头采集逻辑
│   ├── 🔍 detect/                   # 目标检测与追踪
│   │   ├── yolo.py                 # 核心YOLOv8检测器类
│   │   └── async_yolo.py           # V2: 异步YOLO检测逻辑
│   ├── ⭐ fusion/                   # 多摄像头融合系统
│   │   ├── async_service.py        # V2: 异步融合服务
│   │   ├── kalman_filter.py        # 卡尔曼滤波器
│   │   └── simple_fusion.py        # (旧)简单融合逻辑
│   ├── 🔄 reid/                     # 重识别服务
│   │   └── extractor.py            # V2: 特征提取器
│   ├── 📐 calib/                    # 坐标变换
│   │   └── projector.py            # 坐标投影工具类
│   ├── 🌐 api/                      # Web API与前端
│   │   ├── async_main.py           # V2: FastAPI应用和API网关
│   │   ├── static/                 # 前端静态资源 (CSS, JS, Images)
│   │   └── templates/index.html    # 主页模板
│   └── 🛠️ utils/                    # 工具模块
│       ├── config.py               # 配置管理
│       ├── logger.py               # 日志系统
│       └── timing.py               # 性能计时
├── ⚙️ configs/                      # 配置文件
│   ├── cameras_enhanced.yaml       # V2: 摄像头详细配置
│   ├── floor_layout.yaml           # 楼层布局与重叠区域
│   ├── system.env                  # 系统环境变量
│   └── homography/                 # 单应性变换矩阵
├── 🧪 tests/                        # 测试框架
│   ├── integration/test_async_pipeline.py # V2: 异步流水线集成测试
│   └── ... (其他旧测试)
├── 🐛 debug/                        # 调试工具
│   └── ...
├── 📋 logs/                         # 系统日志
│   └── mall_flow.log               # V2: 单一日志文件
├── 🚀 run_pipeline.py               # ⭐ V2: 异步流水线主启动脚本
├── 👁️ watchdog.py                   # (旧) 生产环境监控启动
├── 🎬 run_all.py                    # (旧) ZMQ架构启动脚本
├── 🧠 CLAUDE.md                     # ⭐ 项目记忆文档
├── 📝 README.md                     # 项目说明
├── 📦 pyproject.toml                # 项目配置
└── 🔒 uv.lock                       # 依赖锁定文件
```

## 🔄 数据流向 (V2 - 异步流水线)

数据在`run_pipeline.py`内部的`asyncio.Queue`中流动：

```
FramePacket → [Frame Queue] → DetectionPacket → [Detection Queue] → DetectionWithFeature → [Feature Queue] → GlobalTrackUpdate → [Fusion Queue] → API Gateway
```

## 📡 关键模块与文件 (V2架构)

| 路径 | 作用 |
|---|---|
| `run_pipeline.py` | **系统核心**。启动并管理整个异步流水线，包含所有工作器(采集、检测、ReID、融合)和API服务。 |
| `mall_flow/api/async_main.py` | **API网关**。提供FastAPI应用，处理HTTP请求和WebSocket连接，为前端提供数据。 |
| `mall_flow/ingest/async_cam_ingest.py` | 包含使用PyAV的异步**帧生成器**逻辑。 |
| `mall_flow/detect/yolo.py` | 定义了`YOLODetector`类，封装了YOLOv8模型和ByteTrack。 |
| `mall_flow/reid/extractor.py` | 定义了`FeatureExtractor`类，用于从图像中提取ReID特征。 |
| `mall_flow/fusion/async_service.py`| **融合核心**。实现了`AsyncFusionCore`，负责关联观测、分配全局ID和管理轨迹。|
| `mall_flow/calib/projector.py` | **坐标投影**。提供了将像素坐标转换为世界坐标的工具类。 |
| `configs/cameras_enhanced.yaml` | **摄像头配置**。定义了每个摄像头的URL、FPS、单应性矩阵路径等。 |
| `configs/system.env` | **系统配置**。定义了推理设备、日志级别和算法阈值。 |
| `configs/floor_layout.yaml` | **地图布局**。定义了地图的尺寸、区域、摄像头视野等多边形信息。 |

---
(旧版ZMQ架构信息已省略)