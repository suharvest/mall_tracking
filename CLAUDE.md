# CLAUDE.md - V2 Async Pipeline

This file provides guidance to Claude Code when working with code in this repository. It reflects the **V2 Single-Process Async Pipeline architecture**.

## 🚀 V2 Architecture: Async Pipeline (run_pipeline.py)

The system has been refactored from a multi-process ZMQ architecture to a **single-process, non-blocking asynchronous pipeline**. This significantly reduces complexity and inter-process communication overhead, leading to lower latency.

### Core Concepts
- **Main Script**: `run_pipeline.py` is the single entry point. It launches all components.
- **Concurrency**: Based on `asyncio` for cooperative multitasking. All I/O operations (video decoding, web server) are non-blocking.
- **Data Flow**: Data objects (e.g., `FramePacket`, `DetectionPacket`) are passed between workers via `asyncio.Queue` for in-memory, high-speed communication.
- **Workers**: Each processing stage (detection, ReID, fusion) runs as a dedicated `asyncio.Task` (coroutine).

### V2 Pipeline Diagram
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
        G -- Caches ID Mappings --> I;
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

### Key Files in V2 Architecture

| Path | Role in V2 |
|---|---|
| `run_pipeline.py` | **System Core**. Launches and manages the entire async pipeline, including all workers and the API server. |
| `mall_flow/api/async_main.py` | **API Gateway**. The FastAPI app, handling HTTP requests and WebSocket connections. It gets data directly from shared pipeline caches. |
| `mall_flow/detect/yolo.py` | Defines `YOLODetector` class, used by the Detection Worker. |
| `mall_flow/reid/extractor.py` | Defines `FeatureExtractor` class, used by the Re-ID Worker. |
| `mall_flow/fusion/async_service.py`| **Fusion Core**. `AsyncFusionCore` handles track association, global ID management, and Kalman filtering. |
| `mall_flow/calib/projector.py` | **Coordinate Projection**. A utility class used by the Detection Worker to add world coordinates. |
| `configs/cameras_enhanced.yaml` | **Primary Camera Config**. Defines video source, FPS, homography, etc. |
| `configs/system.env` | **System Config**. Inference device, log level, algorithm thresholds. |

### Running the System

```bash
# The primary and recommended way to run the new architecture
python run_pipeline.py
```
*Legacy scripts like `run_all.py` and `watchdog.py` are for the old ZMQ architecture and should not be used.*

---

## 🔧 Debugging & Troubleshooting in V2

### Common Commands
```bash
# Check API and system status
curl "http://127.0.0.1:8000/healthz" | jq
curl "http://127.0.0.1:8000/api/stats" | jq

# Check specific camera data stream
# Frame endpoint returns a JPEG image
curl "http://127.0.0.1:8000/api/cameras/HallWide/frame" --output frame.jpg
# Detections endpoint returns JSON
curl "http://127.0.0.1:8000/api/cameras/HallWide/detections" | jq

# Real-time logging
tail -f logs/mall_flow.log
```

### Common Problems & Solutions

1.  **Bounding Boxes Not Showing**:
    - **Cause**: The data packet sent from one worker to the next is missing the `bbox` field. This most recently happened in the `reid_feature_worker` in `run_pipeline.py`.
    - **Solution**: Ensure that when a worker creates a new data packet, it **copies all fields** from the input packet before adding its own results (e.g., `detection.copy()`). Also, ensure the API (`async_main.py`) returns `frame_width` and `frame_height` at the top level of the JSON response for the detections endpoint.

2.  **ID Instability (ID Drift)**:
    - **Cause**: The fusion logic is too sensitive to `local_track_id` changes from ByteTrack, or it doesn't correctly re-acquire a track after a brief disappearance.
    - **Solution**: In `mall_flow/fusion/async_service.py`:
        - The `_calculate_association_score` function should heavily weigh spatial distance and feature similarity, giving a bonus for `local_track_id` consistency but not failing if it changes.
        - The `_create_new_track` function should have robust logic to check if a "new" detection is spatially and temporally very close to a recently deleted track, and if so, "reuse" the old `global_id`.

3.  **No Data on Frontend**:
    - **Cause**: An exception in one of the async workers can halt the pipeline flow. The API server might still be running, but no new data reaches it.
    - **Solution**: Check `logs/mall_flow.log` for tracebacks. An error in any worker (e.g., `detection_worker`) will break the chain.

4.  **Low Performance / High Latency**:
    - **Cause**: A worker is taking too long, causing `asyncio.Queue` to fill up and drop frames. This could be due to running on CPU, high-resolution video, or high FPS.
    - **Solution**:
        - Ensure `REMOTE_TORCH_DEVICE` is set correctly in `configs/system.env`.
        - Lower the `fps` for cameras in `configs/cameras_enhanced.yaml`.
        - Check log messages for queue size warnings.

### Critical Data Flow & Dataclasses
The pipeline relies on a set of dataclasses defined in `run_pipeline.py` to pass information. A bug is often a field being dropped from one dataclass to the next.

- `FramePacket`: `{camera_id, timestamp, frame, width, height, ...}`
- `DetectionPacket`: `{camera_id, timestamp, frame, detections: [{local_track_id, bbox, world_position, ...}], ...}`
- `DetectionWithFeature`: `{camera_id, timestamp, detections: [{local_track_id, bbox, world_position, feature, ...}], ...}`
- `GlobalTrackUpdate`: `{timestamp, global_tracks: [{global_id, world_position, ...}], id_mapping, ...}`

**Debugging Golden Rule**: If data is missing downstream, trace the field back upstream through each worker in `run_pipeline.py` to see where it was dropped.

---
*(Legacy ZMQ architecture information has been removed to avoid confusion)*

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

## 前端数据链路与可视化系统 (2025-06-25 更新)

**详细文档**: `docs/FRONTEND_DATA_FLOW.md` - 前端架构完整技术文档

### 🗺️ 核心功能已完成
- ✅ **多路视频流**: 5路摄像头实时视频 + 检测框叠加
- ✅ **楼层平面图集成**: 真实CITIC楼层图作为地图背景
- ✅ **实时轨迹渲染**: 平滑动画显示人员移动轨迹
- ✅ **摄像头视野显示**: 可视化摄像头覆盖区域和位置
- ✅ **重叠区域高亮**: 多摄像头融合区域特殊标注
- ✅ **区域类型标注**: 大厅、走廊、展厅等功能区域分类
- ✅ **交互式控制**: 图层开关，参数调节，数据清除
- ✅ **系统监控**: 实时统计、健康状态、性能指标

### 🔄 混合数据获取架构
```
后端ZMQ消息流 → FastAPI网关 → 前端展示层
       ↓             ↓           ↓
  实时数据处理  → HTTP/WebSocket → 混合渲染策略
```

#### 数据流频率策略
- **WebSocket**: 实时轨迹数据推送 (高频)
- **视频帧**: HTTP轮询，2 FPS (500ms间隔)
- **检测框**: HTTP轮询，1 FPS (1000ms间隔)  
- **系统统计**: HTTP定时，10秒间隔

### 📡 关键API端点

#### 实时数据端点
- `WebSocket /ws` - 轨迹更新、系统状态实时推送
- `GET /api/cameras/{id}/frame` - JPEG视频帧 (2 FPS)
- `GET /api/cameras/{id}/detections` - 检测框数据 (1 FPS)
- `GET /api/stats` - 系统性能统计 (10s间隔)

#### 配置数据端点 (启动时加载)
- `GET /api/floor-layout` - 楼层布局配置
- `GET /api/cameras` - 摄像头配置 (含视野多边形)
- `GET /static/images/citic_map_765x405_cps.png` - 地图资源

### 🎨 Canvas多层渲染系统

#### 视频流 + 检测框叠加
```html
<div class="video-container">
  <img class="video-stream" src="/api/cameras/HallWide/frame" />
  <canvas class="detection-overlay"></canvas>  <!-- 检测框叠加 -->
</div>
```

#### 地图可视化层级 (从底到顶)
```
1. 地图背景图像 (CITIC楼层图 765×405)
2. 区域标注 (大厅、走廊、展厅等)
3. 摄像头视野范围 (半透明多边形，可切换)
4. 重叠区域高亮 (融合关键区域，虚线边框)
5. 历史轨迹线 (平滑路径，50点历史)
6. 当前人员位置 (实时圆点 + 全局ID标签)
```

### 🔧 性能优化与内存管理

#### 数据管理策略
- **轨迹历史**: 最大50点，滑动窗口管理
- **总跟踪限制**: 最大100人，LRU清理
- **清理超时**: 30秒无更新自动清理
- **渲染频率**: 60 FPS Canvas渲染循环

#### 错误处理机制
- **WebSocket重连**: 指数退避，最多5次重试
- **HTTP请求重试**: 3次重试，1秒间隔
- **数据验证**: 完整的JSON格式验证
- **优雅降级**: 连接失败时切换到轮询模式

### 📊 实时数据格式

#### WebSocket消息格式
```json
{
  "type": "trajectory_update",
  "timestamp": 1750820000.0,
  "data": {
    "global_tracks": [
      {
        "global_id": 1001,
        "world_position": {"x": 245.6, "y": 123.8},
        "velocity": {"vx": 0.5, "vy": -0.2},
        "cameras": ["HallWide", "HallSeg"],
        "confidence": 0.87
      }
    ]
  }
}
```

#### 检测数据格式
```json
{
  "camera_id": "HallWide",
  "global_tracks": [
    {
      "global_id": 1001,
      "bbox": [320, 240, 380, 360],  // [x1,y1,x2,y2]
      "confidence": 0.87,
      "world_position": {"x": 245.6, "y": 123.8}
    }
  ],
  "frame_info": {"width": 1280, "height": 720}
}
```

### 🗺️ 坐标转换系统
```javascript
// 世界坐标 (1000×800) → Canvas坐标 (765×405)
function worldToCanvas(worldX, worldY) {
  return {
    x: (worldX / 1000) * 765,
    y: (worldY / 800) * 405
  };
}
```

### 关键文件位置
- **前端模板**: `mall_flow/api/templates/index.html` - 主页HTML结构
- **样式文件**: `mall_flow/api/static/css/main.css` - 完整CSS样式
- **JavaScript**: `mall_flow/api/static/js/main.js` - 前端核心逻辑 (1500+ 行)
- **地图资源**: `mall_flow/api/static/images/citic_map_765x405_cps.png`
- **布局配置**: `configs/floor_layout.yaml` - 楼层布局和区域定义
- **摄像头配置**: `configs/cameras_enhanced.yaml` - 包含visibility_polygon