# 数据流与轨迹生成说明文档

本文档详细说明了在 **Mall Flow** 系统中，从原始摄像头视频帧到最终在前端地图上呈现统一轨迹的完整数据处理流程、各模块职责以及数据格式约定。

## 1. 核心流程概览

系统通过一系列解耦的微服务，将多路独立的视频流最终融合成一个统一的、由人物外观特征（Re-ID）关联的"上帝视角"轨迹图。

```mermaid
sequenceDiagram
    participant D as Detect<br>(yolo.py)
    participant R as ReID<br>(reid/service.py)
    participant P as Projection<br>(calib/project.py)
    participant Z as ZMQ Proxy
    participant FS as Fusion Service<br>(fusion/service.py)
    participant FC as Fusion Core<br>(fusion/core.py)
    participant A as API Gateway<br>(api/main.py)
    participant F as Frontend<br>(main.js)

    D->>+Z: PUB('tracks.cam1', TracksData)<br>PUB('frames.cam1', FrameData)
    Z-->>-R: SUB('tracks.*', 'frames.*')

    Note right of R: 1. Extract Appearance Feature<br>2. Assign Global ID
    R->>+Z: PUB('reid.cam1', ReIDData)
    Z-->>-P: SUB('reid.*')
    
    Note right of P: 3. Coordinate Projection
    P->>+Z: PUB('projection.cam1', ProjectedData)
    Z-->>-FS: SUB('projection.*')

    Note right of FS: 4. Receive & Parse Data
    FS->>+FC: process_observations(Observations)
    Note over FC: 5. Core Fusion Algorithm<br/>- Re-ID Match (Primary)<br/>- Direct/Spatial Match
    FC-->>-FS: FusedTracks

    FS->>+Z: PUB('fusion.global_tracks', FusedData)
    Z-->>-A: SUB('fusion.global_tracks')

    Note right of A: 6. Data Caching & API
    A->>F: WebSocket: world_trajectory_update
    A->>F: HTTP: /api/cameras/{id}/frame (500ms)
    A->>F: HTTP: /api/cameras/{id}/detections (1000ms)

    Note right of F: 7. Mixed Data Strategy<br/>WebSocket + HTTP Polling<br/>Canvas Rendering
```

## 2. 模块职责与处理步骤详解

### 步骤 1: 目标检测

-   **模块**: `detect` (`mall_flow/detect/yolo.py`)
-   **输入**: 原始视频帧 (通过 `ingest` 模块发布)。
-   **处理**:
    1.  使用**YOLOv8**进行目标检测。
    2.  利用**ByteTrack**分配临时的、摄像头内唯一的`track_id`。
-   **输出**:
    -   `tracks.<camera_id>`: 包含检测框和`track_id`的追踪数据。
    -   `frames.<camera_id>`: 包含原始JPEG图像帧的数据 (为Re-ID提供图像)。

### 步骤 2: 重识别 (Re-ID)

-   **模块**: `reid` (`mall_flow/reid/service.py`)
-   **输入**: `tracks.<camera_id>` 和 `frames.<camera_id>`。
-   **处理**:
    1.  **解耦与缓存**: 服务同时订阅`frames.*`和`tracks.*`主题。为了解决数据到达的异步性问题，服务内部维护一个基于时间戳的**帧缓存**。
    2.  **数据关联**: 当收到`tracks`消息后，它会使用消息中的时间戳从缓存中查找对应的视频帧。
    3.  **特征提取**: 成功关联后，根据检测框（bbox）从帧图像中裁剪出人员，并使用**OSNet**模型提取其外观特征向量。
    4.  **全局ID分配**:
        -   将特征向量与**Faiss**索引库中的已知特征进行比对。
        -   如果找到足够相似的特征，则关联到已有的`global_id`。
        -   如果没有找到匹配，则为其分配一个新的`global_id`，并将其特征存入索引库。
-   **输出**: 通过ZMQ以`reid.<camera_id>`为主题，发布已包含`global_id`的追踪数据。


### 步骤 3: 坐标投影

-   **模块**: `projection` (`mall_flow/calib/project.py`)
-   **输入**: 来自`reid`模块的`reid.<camera_id>`数据。
-   **处理**:
    1.  根据`camera_id`查找对应的单应性矩阵。
    2.  将每个检测框的**底部中心点**从像素坐标投影为二维的**世界坐标**。
    3.  将`global_id`等信息透传下去。
-   **输出**: 通过ZMQ以`projection.<camera_id>`为主题，发布带有世界坐标的投影结果。

### 步骤 4: 核心融合

-   **模块**: `fusion` (`mall_flow/fusion/service.py` 和 `mall_flow/fusion/core.py`)
-   **输入**: 来自`projection`模块的`projection.<camera_id>`数据。
-   **处理**:
    1.  `service.py`订阅并解析投影数据。
    2.  `core.py`的`_find_or_create_track`方法执行**Re-ID优先**的关联策略：
        -   **1. Re-ID匹配 (最高优先级)**: 直接使用消息中携带的`global_id`来查找并更新对应的全局轨迹。这是实现跨摄像头无缝追踪的关键。
        -   **2. 直接匹配**: 作为回退，如果某条轨迹因故没有`global_id`，则尝试通过`(camera_id, local_track_id)`进行关联。
        -   **3. 空间匹配**: 作为最后的手段，通过计算空间距离来关联。
    3.  **卡尔曼滤波**平滑并更新轨迹状态。
-   **输出**: 一个包含所有被更新或新建的全局轨迹的列表。

### 步骤 5: API网关处理

-   **模块**: `api` (`mall_flow/api/main.py`)
-   **输入**: 来自`fusion`模块的`fusion.global_tracks`数据。
-   **处理**:
    1.  **ZMQ订阅**: API网关订阅融合模块的全局轨迹数据。
    2.  **数据缓存**: 将最新的轨迹数据存储在内存中，提供HTTP API访问。
    3.  **REST API**: 提供轨迹查询、摄像头状态、系统统计等HTTP端点。
    4.  **WebSocket广播**: 实时推送轨迹更新给连接的前端客户端。
-   **输出**: 
    - HTTP REST API端点
    - WebSocket实时数据流

### 步骤 6: 前端数据获取与渲染

-   **模块**: Frontend (`mall_flow/api/static/js/main.js`)
-   **数据获取策略**: **混合模式** - WebSocket + HTTP轮询
-   **处理**:
    1.  **WebSocket连接**: 接收实时轨迹更新数据
    2.  **HTTP轮询**: 补充获取视频帧和检测数据
        - 视频帧: `GET /api/cameras/{camera_id}/frame` (每500ms)
        - 检测数据: `GET /api/cameras/{camera_id}/detections` (每1000ms)
        - 轨迹数据: `GET /api/trajectory/latest` (备用)
    3.  **地图渲染**: 在楼层平面图上绘制实时轨迹和人员位置
    4.  **视频叠加**: 在摄像头视频流上叠加检测框和ID标签
-   **输出**: 
    - 实时地图轨迹可视化
    - 多路视频流检测框叠加

## 3. 模块间数据格式约定

#### 消息 1: `detect` -> `reid`
-   **ZMQ 主题**: `tracks.<camera_id>`
-   **格式**: (同之前 `detect` -> `fusion` 的格式)

#### 消息 2: `reid` -> `projection`
-   **ZMQ 主题**: `reid.<camera_id>`
-   **格式**: `msgpack` 序列化的 Python 字典
```python
{
    "camera_id": "PC",
    "timestamp": 1677676801.0,
    "global_tracks": [
        {
            "local_track_id": 81,
            "global_id": 101,
            "bbox": (1159.2, 99.5, 1238.3, 346.6),
            "confidence": 0.81,
            "timestamp": 1677676801.0
        },
        # ... more tracks with global_id
    ]
}
```

#### 消息 3: `projection` -> `fusion`
-   **ZMQ 主题**: `projection.<camera_id>`
-   **格式**: `msgpack` 序列化的 Python 字典
```python
{
    "timestamp": 1677676801.1,
    "camera_id": "PC",
    "projections": [
        {
            "local_track_id": 81,
            "global_id": 101,
            "bbox": (1159.2, 99.5, 1238.3, 346.6),
            "world_position": (15.3, 8.7),
            "confidence": 0.81,
            "timestamp": 1677676801.0
        },
        # ... more projections
    ]
}
```

#### 消息 4: `fusion` -> `api`
-   **ZMQ 主题**: `fusion.global_tracks`
-   **格式**: `msgpack` 序列化的 Python 字典
```python
{
    "timestamp": 1677676801.2,
    "global_tracks": [
        {
            "global_id": 101,
            "state": {
                "x": 15.3,
                "y": 8.7,
                "vx": 0.2,
                "vy": -0.1
            },
            "trajectory": {
                "1677676801.0": [15.1, 8.8],
                "1677676801.1": [15.2, 8.75],
                "1677676801.2": [15.3, 8.7]
            },
            "cameras": ["PC", "HallWide"],
            "confidence": 0.81,
            "last_update": 1677676801.2,
            "status": "active"
        }
        # ... more global tracks
    ]
}
```

#### 消息 5: `api` -> `frontend` (WebSocket)
-   **协议**: WebSocket
-   **消息类型**: `world_trajectory_update`
-   **格式**: JSON字符串
```javascript
{
    "type": "world_trajectory_update",
    "timestamp": 1677676801.3,
    "data": {
        "positions": [
            {
                "global_id": 101,
                "x": 15.3,
                "y": 8.7,
                "confidence": 0.81,
                "cameras": ["PC", "HallWide"],
                "last_seen": 1677676801.2
            }
            // ... more positions
        ]
    }
}
```

## 3.1. 前端HTTP轮询数据格式

**1. 视频帧获取**: `GET /api/cameras/{camera_id}/frame`
```
Content-Type: image/jpeg
Content-Length: <bytes>

<JPEG binary data>
```

**2. 检测数据获取**: `GET /api/cameras/{camera_id}/detections`
```json
{
    "camera_id": "PC",
    "timestamp": 1677676801.0,
    "detections": [
        {
            "bbox": [1159.2, 99.5, 1238.3, 346.6],
            "confidence": 0.81,
            "global_id": 101,
            "local_track_id": 81
        }
    ]
}
```

**3. 轨迹数据获取**: `GET /api/trajectory/latest`
```json
{
    "timestamp": 1677676801.2,
    "tracks": [
        {
            "global_id": 101,
            "position": [15.3, 8.7],
            "velocity": [0.2, -0.1],
            "confidence": 0.81,
            "cameras": ["PC", "HallWide"]
        }
    ]
}
```

## 4. 关键算法与配置

### 坐标投影

(配置方式不变，依然是强制使用`homography_path`)

### 轨迹关联与平滑

-   **核心方法**: `_find_or_create_track` in `mall_flow/fusion/core.py`
-   **关联策略**:
    1.  **Re-ID 优先**: 融合算法现在将`global_id`作为最主要的关联依据。只要观测数据中带有有效的`global_id`，系统就会将其匹配到对应的全局轨迹上，这极大地提升了跨摄像头（特别是无重叠区域的摄像头）追踪的准确性。
    2.  **直接/空间匹配作为补充**: 仅在`global_id`缺失或无效的罕见情况下，才会回退到使用旧的直接匹配或空间距离匹配策略。
    3.  **卡尔曼滤波**: 继续用于平滑轨迹，提供更优的视觉效果和状态估计。

## 5. 前端数据获取策略详解

### 5.1 混合数据获取模式

系统采用 **WebSocket + HTTP轮询** 的混合模式，确保数据的实时性和可靠性：

#### WebSocket 主要职责
- **轨迹数据**: 接收融合后的全局轨迹更新 (`world_trajectory_update`)
- **系统状态**: 接收系统健康状态和统计信息
- **实时性**: 提供低延迟的轨迹位置更新

#### HTTP轮询 补充职责
- **视频帧**: 每500ms获取最新的摄像头画面 (`/api/cameras/{id}/frame`)
- **检测数据**: 每1000ms获取检测框信息 (`/api/cameras/{id}/detections`)
- **备用轨迹**: 当WebSocket异常时的轨迹数据备份 (`/api/trajectory/latest`)

### 5.2 轮询频率优化

```javascript
// 前端轮询配置 (main.js)
const POLLING_INTERVALS = {
    videoFrames: 500,      // 视频帧更新 - 2 FPS
    detections: 1000,      // 检测数据 - 1 Hz
    trajectories: 2000,    // 轨迹备用 - 0.5 Hz
    statistics: 10000      // 系统统计 - 0.1 Hz
};
```

**优化原则**:
- **视频流**: 降低到2 FPS，保证流畅度的同时减少服务器负载
- **检测数据**: 1 Hz足够显示检测框，避免过度请求
- **轨迹数据**: WebSocket为主，HTTP轮询仅作备用
- **并发控制**: 限制同时进行的HTTP请求数量

### 5.3 前端渲染流程

```mermaid
graph TD
    A[WebSocket连接] --> B[接收轨迹数据]
    C[HTTP轮询] --> D[获取视频帧]
    C --> E[获取检测数据]
    
    B --> F[更新轨迹位置]
    D --> G[更新视频画面]
    E --> H[绘制检测框]
    
    F --> I[地图Canvas渲染]
    G --> J[视频Element更新]
    H --> K[叠加Canvas绘制]
    
    I --> L[实时地图可视化]
    J --> L
    K --> L
```

## 6. 系统性能优化

### 6.1 数据流优化

**ZMQ消息队列优化**:
- 使用代理模式减少模块间直接连接
- 启用消息合并 (`conflate=True`) 丢弃过期帧数据
- 二进制序列化 (`msgpack`) 减少传输开销

**API网关优化**:
- 内存缓存最新数据，减少ZMQ查询
- HTTP响应压缩和缓存头设置
- 并发连接限制和请求频率控制

### 6.2 前端性能优化

**渲染优化**:
- Canvas分层: 地图背景、轨迹线、实时位置分别渲染
- 轨迹点限制: 最多50个历史点，自动清理过期数据
- 动画插值: 平滑的位置过渡，避免跳跃式移动

**内存管理**:
- 定期清理不活跃轨迹 (30秒超时)
- 限制同时跟踪的最大人数 (100人)
- 图像对象复用，避免频繁创建销毁

**网络优化**:
- 请求去重: 避免同一资源的重复请求
- 错误重试: 指数退避算法处理网络异常
- 连接保活: WebSocket心跳检测和自动重连

## 7. 故障恢复与容错

### 7.1 模块级容错

**ZMQ通信**:
- 连接超时和重试机制
- 消息队列溢出处理
- 模块崩溃自动重启 (`watchdog.py`)

**数据处理**:
- 无效数据过滤和异常处理
- 时间戳同步和数据关联容错
- 内存泄漏检测和自动清理

### 7.2 前端容错

**网络异常**:
- WebSocket断线自动重连
- HTTP请求失败重试
- 降级策略: WebSocket失效时纯HTTP轮询

**数据异常**:
- 无效轨迹数据过滤
- 图像加载失败占位符
- 渲染异常恢复机制

### 7.3 监控与诊断

**实时监控**:
- API统计端点 (`/api/stats`) 显示消息吞吐量
- 前端性能指标 (FPS、延迟、错误率)
- 系统健康检查 (`/healthz`) 验证各模块状态

**调试工具**:
- ZMQ消息监听 (`debug/debug_zmq.py`)
- 前端状态监控 (`debug/monitor_frontend.py`)
- 详细日志记录和历史分析