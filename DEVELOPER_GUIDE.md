# Mall Flow Tracking System - Developer Guide

本文档为开发者提供 `Mall Flow Tracking System` 的深入技术细节，包括系统内部的数据流、接口规范、模块交互和核心数据结构。

## 1. 核心数据流与接口

系统采用 **ZMQ** 作为核心消息总线，用于解耦各处理模块；采用 **gRPC** 实现高性能的 ReID 服务调用。

### 1.1 数据流图 (Mermaid)

```mermaid
graph TD
    subgraph "ZMQ (ipc:///tmp/mall.zmq)"
        A[Frame Ingestion] -- "Topic: frames.<camera_id>" --> B(YOLO Detector)
        B -- "Topic: detections.<camera_id>" --> C(ByteTrack Tracker)
        C -- "Topic: tracks.<camera_id>" --> E(Coordinate Transform)
        E -- "Topic: coordinates.all" --> F(Analytics Engine)
        F -- "Topic: analytics.results" --> G(API Gateway)
    end

    subgraph "gRPC (localhost:50051)"
        C -- "gRPC: /mallflow.ReID/Identify" --> D[ReID Service]
        D -- "gRPC Response" --> C
    end

    subgraph "HTTP/WebSocket"
        G -- "WebSocket: /ws" --> H[[Vue Dashboard]]
        G -- "REST API: /api/*" --> I((External Clients))
    end
```

### 1.2 接口技术栈

| 接口类型 | 技术 | 用途 |
|---|---|---|
| **消息队列** | ZMQ (PUB/SUB) | 模块间异步通信，传递帧、检测、追踪数据 |
| **RPC** | gRPC | 同步、高性能的 ReID 特征匹配服务 |
| **Web API** | FastAPI | 对外提供 RESTful API 和 WebSocket 服务 |
| **数据序列化** | `msgpack` | 用于 ZMQ 消息体，高效、紧凑 |
| **数据库** | DuckDB | 存储和查询历史轨迹、事件数据 |

---

## 2. ZMQ 接口详解

所有 ZMQ 消息都通过 `msgpack` 序列化。

### 2.1 `frames.<camera_id>`

- **发布者**: `ingest.cam_ingest`
- **订阅者**: `detect.yolo`
- **描述**: 原始视频帧数据。

**消息体 (Payload):**
```python
{
    "camera_id": "north_gate",
    "timestamp": 1677676800.123,
    "frame_id": 12345,
    "frame": b"...",  # JPEG编码的图像字节流
    "height": 720,
    "width": 1280
}
```

### 2.2 `detections.<camera_id>`

- **发布者**: `detect.yolo`
- **订阅者**: `track.bytetrack`
- **描述**: 单帧内的目标检测结果。

**消息体 (Payload):**
```python
{
    "camera_id": "north_gate",
    "timestamp": 1677676800.123,
    "frame_id": 12345,
    "detections": [
        {
            "bbox": [x1, y1, x2, y2],  # 像素坐标
            "confidence": 0.85,
            "class_id": 0,  # 0 for person
            "class_name": "person"
        },
        # ... more detections
    ]
}
```

### 2.3 `tracks.<camera_id>`

- **发布者**: `track.bytetrack`
- **订阅者**: `calib.project`
- **描述**: 经过追踪和 ReID 后的轨迹信息。

**消息体 (Payload):**
```python
{
    "camera_id": "north_gate",
    "timestamp": 1677676800.123,
    "frame_id": 12345,
    "tracks": [
        {
            "track_id": 12,          # ByteTrack 本地ID
            "bbox": [x1, y1, x2, y2],
            "confidence": 0.82,
            "class_id": 0,
            "global_id": 101,        # ReID 全局ID (可能为None)
            "feature": b"..."       # OSNet 特征向量 (可选)
        },
        # ... more tracks
    ]
}
```

### 2.4 `coordinates.all`

- **发布者**: `calib.project`
- **订阅者**: `analytics.core`
- **描述**: 转换到世界坐标系后的所有人员位置。

**消息体 (Payload):**
```python
{
    "timestamp": 1677676800.123,
    "positions": [
        {
            "global_id": 101,
            "camera_id": "north_gate",
            "timestamp": 1677676800.123,
            "x": 30.5,  # 世界坐标 (米)
            "y": 8.2,   # 世界坐标 (米)
            "confidence": 0.82
        },
        # ... more positions
    ]
}
```

### 2.5 `analytics.results`

- **发布者**: `analytics.core`
- **订阅者**: `api.main`
- **描述**: 聚合后的分析指标和热图数据。

**消息体 (Payload):**
```python
{
    "timestamp": 1677676800.500,
    "metrics": {
        "total_people": 15,
        "active_tracks": 12,
        "avg_velocity": 1.2, # m/s
        "cross_camera_tracks": 3
    },
    "hotspots": [{"x": 30.5, "y": 8.2, "density": 0.9}],
    "residence_events": [...],
    "heatmaps": {
        "density": "base64_encoded_png",
        "residence": "base64_encoded_png"
    }
}
```

---

## 3. gRPC 接口详解 (`reid.service`)

ReID 服务用于对新的轨迹进行身份识别，或为已有的轨迹确认身份。

**服务定义 (`proto/reid.proto`):**
```protobuf
syntax = "proto3";

package mallflow;

service ReID {
  // 识别一组轨迹
  rpc Identify(IdentifyRequest) returns (IdentifyResponse);
  // 健康检查
  rpc Health(HealthRequest) returns (HealthResponse);
}

message Tracklet {
  int32 track_id = 1;
  bytes feature = 2; // 512-dim float32 array
}

message IdentifyRequest {
  string camera_id = 1;
  repeated Tracklet tracklets = 2;
}

message IdentifiedTrack {
  int32 track_id = 1;
  int32 global_id = 2;
  float match_confidence = 3;
  bool is_new = 4; // 是否是新分配的ID
}

message IdentifyResponse {
  repeated IdentifiedTrack identified_tracks = 1;
}

message HealthRequest {}

message HealthResponse {
  enum ServingStatus {
    UNKNOWN = 0;
    SERVING = 1;
    NOT_SERVING = 2;
  }
  ServingStatus status = 1;
}
```

- **调用方**: `track.bytetrack`
- **服务端**: `reid.service`
- **流程**:
    1. `ByteTrack` 发现新的 `track_id` 或需要确认身份的轨迹。
    2. 提取该轨迹的 OSNet 特征。
    3. 调用 `Identify` 方法，传入特征向量。
    4. `ReID Service` 在 Faiss HNSW 索引中搜索最相似的 `global_id`。
    5. 如果相似度超过阈值 (`REID_THRESHOLD`)，则返回匹配的 `global_id`。
    6. 否则，分配一个新的 `global_id` 并将其特征向量加入索引库。
    7. 返回 `global_id` 和匹配置信度。

---

## 4. REST API & WebSocket 详解 (`api.main`)

API 网关是系统对外的唯一入口。

### 4.1 REST Endpoints

| Method | Path | 描述 | 主要出参 |
|---|---|---|---|
| `GET` | `/healthz` | 健康检查 | `{"ok": true, "ducks": "rw", ...}` |
| `GET` | `/api/analytics/latest` | 获取最新分析数据 | `AnalyticsData` 模型 |
| `POST` | `/api/analytics/history` | 查询历史数据 | `{"positions": [...], "trajectories": [...]}` |
| `GET` | `/api/cameras` | 获取摄像头配置 | `{"cameras": {...}}` |
| `GET` | `/api/floor-layout` | 获取楼层布局 | `{"width": 60, "height": 40, ...}` |
| `GET` | `/api/stats` | 获取网关统计 | `{"total_messages_received": ...}` |

### 4.2 WebSocket (`/ws`)

- **用途**: 向前端实时推送 `analytics.results` 数据。
- **消息格式**:
    ```json
    {
      "type": "analytics_update", // or "initial_data", "error"
      "data": { ... } // `analytics.results` 的消息体
    }
    ```
- **心跳机制**: 客户端可以发送 `{"type": "ping"}`，服务器会回复 `{"type": "pong"}` 以保持连接。

---

## 5. 模块职责与交互

- **`ingest`**: 负责从RTSP源拉流、解码、抽帧，并将原始帧推送到 `frames.<camera_id>`。
- **`detect`**: 订阅 `frames.*`，对每帧进行YOLOv8推理，将检测框推送到 `detections.<camera_id>`。
- **`track`**: 订阅 `detections.*`，使用ByteTrack更新轨迹。对于新轨迹，调用gRPC `ReID`服务获取`global_id`，然后将带`global_id`的轨迹推送到`tracks.<camera_id>`。
- **`calib`**: 订阅 `tracks.*`，使用单应矩阵将每个轨迹的bbox中心点从像素坐标转换为世界坐标，并将结果推送到 `coordinates.all`。
- **`analytics`**: 订阅 `coordinates.all`，进行热图生成、轨迹分析、驻留事件检测，并将聚合结果推送到 `analytics.results`。同时将详细数据存入DuckDB。
- **`api`**: 订阅 `analytics.results`，缓存最新数据并通过WebSocket广播。同时提供REST API用于查询历史数据和系统配置。
- **`reid`**: gRPC服务，维护全局ID和特征向量的对应关系，响应`track`模块的识别请求。

这份文档应该能帮助开发者快速理解系统的内部工作原理和扩展方向。
