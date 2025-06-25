# Mall Flow 测试框架

## 目录结构

```
tests/
├── README.md                    # 测试框架说明 (本文件)
├── unit/                        # 单元测试
│   ├── test_fusion.py          # 多摄像头融合模块测试
│   └── test_reid.py            # ReID模块测试
├── integration/                 # 集成测试
│   ├── test_core_pipeline.py   # 核心流水线测试 (推荐)
│   ├── test_full_pipeline.py   # 完整系统测试
│   ├── test_zmq_communication.py # ZMQ通信测试
│   ├── test_zmq_debug.py       # ZMQ调试工具
│   └── test_zmq_flow.py        # ZMQ消息流测试
├── standalone/                  # 独立测试脚本
│   ├── test_detect_*.py        # 检测模块测试
│   ├── test_reid_*.py          # ReID各种测试脚本
│   ├── test_api_*.py           # API相关测试
│   ├── test_calib_refactor.py  # Calib模块重构测试
│   ├── test_detect_refactor.py # Detect模块重构测试
│   ├── test_reid_refactor.py   # ReID模块重构测试
│   ├── check_*.py              # 系统检查脚本
│   └── test_*.py               # 其他独立测试
└── performance/                 # 性能测试
    └── benchmark.py            # 基准测试工具
```

## 测试类型说明

### 1. 单元测试 (unit/)
- **test_fusion.py**: 多摄像头融合算法测试，包括空间关联、位置融合等
- **test_reid.py**: ReID模块的特征提取、相似度计算等测试

### 2. 集成测试 (integration/)
- **test_core_pipeline.py**: 🌟 **推荐首次运行** - 测试核心数据流水线
- **test_full_pipeline.py**: 完整系统端到端测试
- **test_zmq_*.py**: ZMQ通信架构的各种测试

### 3. 独立测试 (standalone/)
- **test_detect_*.py**: 检测模块各种测试，包括重构验证
- **test_reid_*.py**: ReID模块的各种专项测试，包括重构验证
- **test_calib_refactor.py**: Calib模块重构后的功能验证
- **test_api_*.py**: API网关和WebSocket测试
- **check_*.py**: 系统状态检查工具

### 4. 性能测试 (performance/)
- **benchmark.py**: 系统性能基准测试工具，支持单模块和端到端测试

## 使用方法

### 快速测试 (推荐)
```bash
# 核心流水线测试 - 首次运行推荐
python tests/integration/test_core_pipeline.py

# 检查ZMQ通信
python tests/integration/test_zmq_communication.py
```

### 模块独立测试
```bash
# 检测模块测试
python tests/standalone/test_detect_minimal.py

# ReID连接测试
python tests/standalone/test_reid_zmq.py

# API连接测试
python tests/standalone/test_api_reid_connection.py

# 重构验证测试
python tests/standalone/test_detect_refactor.py
python tests/standalone/test_reid_refactor.py
python tests/standalone/test_calib_refactor.py
```

### 性能测试
```bash
# 基准测试 - 所有模块
python tests/performance/benchmark.py --module all --iterations 50

# 基准测试 - 单个模块
python tests/performance/benchmark.py --module detect --iterations 30
python tests/performance/benchmark.py --module reid --iterations 30
python tests/performance/benchmark.py --module projection --iterations 30
```

### 完整系统测试
```bash
# 完整端到端测试
python tests/integration/test_full_pipeline.py
```

## 测试环境要求

1. **系统启动**: 大部分测试需要系统运行 (`python run_all.py` 或 `python watchdog.py`)
2. **ZMQ代理**: 确保ZMQ代理服务首先启动
3. **视频数据**: 需要 `data/reid*.mp4` 测试视频文件

## 故障排除

- **ZMQ连接失败**: 检查ZMQ代理是否启动，清理旧socket文件 `rm /tmp/mall_*.zmq`
- **模型加载失败**: 检查YOLO模型文件是否存在 (`yolov8n.pt`)
- **导入错误**: 确保在项目根目录执行，或测试脚本已正确设置Python路径

## 测试编写规范

1. **路径处理**: 使用相对路径，动态计算项目根目录
2. **配置获取**: 优先使用环境变量，提供合理默认值
3. **错误处理**: 提供详细的错误信息和调试输出
4. **资源清理**: 测试结束后正确关闭ZMQ socket和其他资源