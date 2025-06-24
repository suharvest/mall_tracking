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

    Note right of A: 6. Receive Fused Tracks
    A->>F: WebSocket Broadcast<br/>(world_trajectory_update)

    Note right of F: 7. Render Trajectory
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

### 步骤 5: 广播与渲染

-   (流程不变) `fusion`服务发布最终结果, `api`网关通过WebSocket广播给前端渲染。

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

## 4. 关键算法与配置

### 坐标投影

(配置方式不变，依然是强制使用`homography_path`)

### 轨迹关联与平滑

-   **核心方法**: `_find_or_create_track` in `mall_flow/fusion/core.py`
-   **关联策略**:
    1.  **Re-ID 优先**: 融合算法现在将`global_id`作为最主要的关联依据。只要观测数据中带有有效的`global_id`，系统就会将其匹配到对应的全局轨迹上，这极大地提升了跨摄像头（特别是无重叠区域的摄像头）追踪的准确性。
    2.  **直接/空间匹配作为补充**: 仅在`global_id`缺失或无效的罕见情况下，才会回退到使用旧的直接匹配或空间距离匹配策略。
    3.  **卡尔曼滤波**: 继续用于平滑轨迹，提供更优的视觉效果和状态估计。 