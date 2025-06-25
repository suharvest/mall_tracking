# Mall Flow - 项目结构总览

## 📁 目录结构

```
mall_tracking/
├── 📦 mall_flow/                    # 核心模块包
│   ├── 🎥 ingest/                   # 数据采集
│   │   └── cam_ingest.py           # 多摄像头数据采集
│   ├── 🔍 detect/                   # 目标检测与追踪
│   │   └── yolo.py                 # YOLOv8 + ByteTrack集成
│   ├── ⭐ fusion/                   # 多摄像头融合系统
│   │   ├── core.py                 # 融合核心逻辑
│   │   ├── spatial.py              # 空间关联算法
│   │   ├── position.py             # 位置融合算法
│   │   ├── constraints.py          # 时空约束验证
│   │   ├── tracks.py               # 全局轨迹管理
│   │   ├── service.py              # 融合服务
│   │   ├── appearance.py           # 外观融合(预留)
│   │   └── types.py                # 数据类型定义
│   ├── 🔄 reid/                     # 重识别服务
│   │   └── service.py              # CNN特征 + Faiss索引
│   ├── 📐 calib/                    # 坐标变换
│   │   └── project.py              # 单应性矩阵投影
│   ├── 📊 analytics/                # 数据分析(预留)
│   │   └── core.py                 # 热图生成,驻留检测
│   ├── 🌐 api/                      # Web API与前端
│   │   ├── main.py                 # FastAPI服务器
│   │   ├── static/                 # 前端静态资源
│   │   │   ├── css/main.css        # 样式文件
│   │   │   ├── js/main.js          # 前端JavaScript
│   │   │   └── images/             # 图片资源
│   │   └── templates/index.html    # 主页模板
│   ├── 📡 comm/                     # ZMQ通信
│   │   └── zmq_proxy.py            # 中央代理服务
│   └── 🛠️ utils/                    # 工具模块
│       ├── __init__.py
│       ├── config.py               # 配置管理
│       ├── logger.py               # 日志系统
│       ├── timing.py               # 性能计时
│       └── zmq_utils.py            # ZMQ连接工具
├── ⚙️ configs/                      # 配置文件
│   ├── cameras_enhanced.yaml       # 摄像头详细配置
│   ├── cams.yaml                   # 摄像头简化配置
│   ├── floor_layout.yaml           # 楼层布局与重叠区域
│   ├── system.env                  # 系统环境变量
│   ├── bytetrack_custom.yaml       # ByteTrack配置
│   └── homography/                 # 单应性变换矩阵
│       ├── HallWide_h.json         # CITIC-HallWide摄像头
│       ├── HallSeg_h.json          # CITIC-HallSeg摄像头
│       ├── PC_h.json               # CITIC-PC摄像头
│       ├── PF_h.json               # CITIC-PF摄像头
│       ├── Showroom_h.json         # CITIC-Showroom摄像头
│       └── *.json                  # 其他摄像头标定文件
├── 🧪 tests/                        # 测试框架
│   ├── README.md                   # 测试文档说明
│   ├── unit/                       # 单元测试
│   │   ├── test_fusion.py          # 融合模块测试
│   │   └── test_reid.py            # ReID模块测试
│   ├── integration/                # 集成测试
│   │   ├── test_core_pipeline.py   # 核心管道测试
│   │   ├── test_zmq_communication.py # ZMQ通信测试
│   │   ├── test_full_pipeline.py   # 完整系统测试
│   │   └── test_zmq_*.py           # ZMQ调试和流测试
│   ├── standalone/                 # 独立测试脚本 (50+个)
│   │   ├── test_detect_*.py        # 检测模块测试
│   │   ├── test_reid_*.py          # ReID各种测试 (15+个)
│   │   ├── test_calib_refactor.py  # Calib重构验证
│   │   ├── test_detect_refactor.py # Detect重构验证  
│   │   ├── test_reid_refactor.py   # ReID重构验证
│   │   ├── test_api_*.py           # API测试
│   │   ├── check_*.py              # 系统检查工具
│   │   └── test_*.py               # 其他功能测试
│   └── performance/                # 性能测试
│       └── benchmark.py            # 基准测试工具(重构后)
├── 🐛 debug/                        # 调试工具
│   ├── README.md                   # 调试文档说明
│   ├── debug_spatial_association.py # 空间关联调试
│   ├── debug_zmq.py                # ZMQ消息监听
│   ├── debug_zmq_messages.py       # ZMQ消息详细调试
│   ├── debug_reid_detailed.py      # ReID详细调试
│   ├── debug_reid_crash.py         # ReID崩溃调试
│   ├── debug_detection.py          # 检测模块调试
│   ├── debug_detection_loop.py     # 检测循环调试
│   ├── monitor_frontend.py         # 前端监控
│   ├── monitor_id_stability.py     # ID稳定性监控
│   └── logs/                       # 调试日志存档
│       └── *.log                   # 历史调试日志
├── 📋 logs/                         # 系统日志(按日期归档)
│   └── YYYY-MM-DD/                 # 日期目录
│       └── mall_flow.log           # 系统日志
├── 🚀 scripts/                      # 启动与工具脚本
│   ├── start_fusion.py             # 单独启动融合服务
│   ├── start_zmq_proxy.py          # 单独启动ZMQ代理
│   └── benchmark.py                # 性能基准测试
├── 💾 data/                         # 数据目录
│   ├── mall.duckdb                 # 轨迹数据库
│   ├── reid*.mp4                   # 测试视频文件
│   └── backup/                     # 备份文件
├── 🎨 assets/                       # 静态资源
│   └── citic_map_765x405_cps.png   # CITIC楼层平面图
├── 📚 docs/                         # 文档
│   └── ZMQ_ARCHITECTURE.md         # ZMQ架构文档
├── 🎬 run_all.py                    # ⭐ 完整系统启动脚本
├── 👁️ watchdog.py                   # 生产环境监控启动
├── 🧠 CLAUDE.md                     # ⭐ 项目记忆文档(包含关键信息)
├── 📝 README.md                     # 项目说明
├── 📋 todo.txt                      # 开发计划与状态
├── 📦 pyproject.toml                # 项目配置
├── 🔒 uv.lock                       # 依赖锁定文件
└── 🛠️ Makefile                      # 构建脚本
```

## 🔄 数据流向

```
📹 摄像头 → 🎥 ingest → 🔍 detect → ⭐ fusion → 🔄 reid → 📐 calib → 🌐 api → 👥 用户
               ↓           ↓           ↓         ↓         ↓         ↓
          frames.*    tracks.*   global_tracks  reid.*  coords.*  websocket
```

## 📡 ZMQ消息主题

| 主题模式 | 发布者 | 订阅者 | 内容 |
|---------|--------|--------|------|
| `frames.<camera_id>` | ingest | detect | 原始视频帧(JPEG) |
| `tracks.<camera_id>` | detect | fusion,reid,calib,api | 检测+追踪结果 |
| `fusion.global_tracks` | fusion | reid,api | 全局融合轨迹 |
| `reid.associations` | reid | api | 重识别关联结果 |
| `coordinates.all` | calib | api | 世界坐标位置 |

## 🎯 关键配置文件

### 系统配置
- **`configs/system.env`** - 系统环境变量,阈值参数
- **`configs/cameras_enhanced.yaml`** - 摄像头详细配置,标定参数
- **`configs/floor_layout.yaml`** - 楼层布局,重叠区域定义

### 算法配置  
- **`configs/homography/*.json`** - 单应性变换矩阵
- **`configs/bytetrack_custom.yaml`** - 追踪算法参数

## 🚀 启动方式

### 完整系统启动
```bash
python run_all.py        # 开发环境(推荐)
python watchdog.py       # 生产环境(带监控)
```

### 模块顺序 (手动调试)
```bash
1. python -m mall_flow.comm.zmq_proxy      # 必须首先启动
2. python -m mall_flow.ingest.cam_ingest   # 数据采集
3. python -m mall_flow.detect.yolo         # 目标检测
4. python -m mall_flow.fusion.service      # 多摄像头融合⭐
5. python -m mall_flow.reid.service        # 重识别
6. python -m mall_flow.calib.project       # 坐标变换
7. python -m mall_flow.api.main            # Web API
```

## 🧪 测试与调试

### 测试运行
```bash
# 核心管道测试 (推荐首次运行)
python tests/integration/test_core_pipeline.py

# 单元测试
python tests/unit/test_fusion.py

# 完整系统测试
python tests/integration/test_full_pipeline.py

# 性能基准测试
python tests/performance/benchmark.py --module all --iterations 50

# 独立模块测试
python tests/standalone/test_detect_minimal.py
python tests/standalone/test_reid_zmq.py

# 重构验证测试
python tests/standalone/test_detect_refactor.py
python tests/standalone/test_reid_refactor.py  
python tests/standalone/test_calib_refactor.py
```

### 调试工具
```bash
# ZMQ通信调试
python debug/debug_zmq.py                    # 消息流监听
python debug/debug_zmq_messages.py          # 详细消息分析

# 模块调试
python debug/debug_reid_detailed.py         # ReID模块详细调试
python debug/debug_detection.py             # 检测模块调试
python debug/debug_spatial_association.py   # 空间关联调试

# 系统监控
python debug/monitor_frontend.py            # 前端状态监控
python debug/monitor_id_stability.py        # ID稳定性监控
```

## 📊 性能指标

- **融合延迟**: ~19.5ms
- **处理吞吐量**: ~51.2次/秒  
- **内存使用**: ~70% (32GB系统)
- **支持摄像头**: 5个同时处理
- **重叠区域**: 3个融合区域

## 🎨 前端功能

- **多路视频流**: 实时显示5路摄像头
- **检测框渲染**: 实时目标检测结果
- **统计信息**: 系统状态,性能指标
- **健康监控**: API状态检查

## 🔧 关键修复记录

1. **空间关联bug**: Hungarian算法自匹配 → `np.fill_diagonal(cost_matrix, 1e6)`
2. **时空约束警告**: 同时刻观测处理 → 区分`dt < 0`和`dt == 0`
3. **项目结构整理**: 文件分类 → tests/, debug/, logs/目录规范
4. **测试脚本路径修复**: 动态项目根目录计算，解决import错误
5. **文档更新**: 反映前端轮询和当前性能指标

## 📈 开发进度

- ✅ **核心架构** (100%) - ZMQ通信,检测追踪,Web API
- ✅ **多摄像头融合** (100%) - 空间关联,位置融合,时空约束  
- ✅ **重识别系统** (100%) - CNN特征提取,Faiss索引,全局ID分配
- ✅ **前端地图可视化** (100%) - 楼层平面图,实时轨迹,摄像头视野
- ✅ **系统稳定性** (100%) - 内存保护,错误恢复,Watchdog监控
- ✅ **测试框架** (100%) - 单元测试,集成测试,调试工具
- 📋 **高级分析** (0%) - 热图生成,驻留检测,行为分析