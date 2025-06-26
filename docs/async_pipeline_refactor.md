# 单进程-异步流水线重构方案

> **目标**：将当前的多进程ZMQ架构重构为高性能的单进程异步流水线，以适应未来在边缘设备上的部署需求。
>
> **核心原则**：
> 1.  **性能优先**：专注于提升处理吞吐量和降低端到端延迟。
> 2.  **最小改动**：尽可能复用现有项目结构、配置文件和模块化思想。
> 3.  **前端兼容**：对外暴露的API（WebSocket及HTTP）保持100%兼容，不影响现有前端功能。

---

## 0. 关键性能指标 (目标)

| 指标 | 目标值 | 备注 |
| :--- | :--- | :--- |
| **端到端延迟** | ≤ 80 ms | 从帧采集到API吐出融合结果 |
| **吞吐能力** | 4路 1080p @ 15 FPS | 在Apple Silicon M-series / 边缘GPU上 |
| **CPU占用** | ≤ 400% | 在典型边缘硬件上 |
| **内存占用** | ≤ 4 GB | |

---

## 1. 重构后架构

系统将从多个独立的Python进程+ZMQ通信，重构为单一Python进程内的多任务(`asyncio.Task`)流水线，任务间通过`asyncio.Queue`在内存中直接传递数据。

### 1.1. 异步数据流

```mermaid
graph TD
    subgraph "单一进程: main_pipeline.py"
        direction LR
        A[Ingest (PyAV)<br>cam_ingest.py] -- FramePacket --> AQ(Queue<FramePacket>)
        
        AQ -- FramePacket --> B(Detect Router<br>detect/yolo.py)
        B -- DetectionPacket --> BQ(Queue<DetectionPacket>)
        
        BQ -- DetectionPacket --> C(ReID Extractor<br>reid/extractor.py)
        C -- DetectionWithFeature --> CQ(Queue<DetectionWithFeature>)
        
        CQ -- DetectionWithFeature --> D(Projector<br>calib/project.py)
        D -- ProjectionPacket --> DQ(Queue<ProjectionPacket>)

        DQ -- ProjectionPacket --> E(Fusion Core<br>fusion/core.py)
        E -- GlobalTrackUpdate --> EQ(Queue<GlobalTrackUpdate>)

        EQ -- GlobalTrackUpdate --> F(API Gateway<br>api/main.py)
    end

    subgraph "外部接口"
        F -- WebSocket --> Frontend(Web UI)
        F -- HTTP --> Frontend
    end
```
*`FramePacket`将包含解码后的Numpy数组（如NV12/BGR），不再使用JPEG编码。*

### 1.2. 模块路径映射

重构将发生在现有文件内部，而非创建新目录。

| 原模块 (多进程) | 重构后组件 (async) | 职责变化 |
| :--- | :--- | :--- |
| `run_all.py` | `run_pipeline.py` (新) | 启动单个异步主函数，管理所有任务生命周期。 |
| `mall_flow/ingest/cam_ingest.py` | `async def frame_generator()` | 使用 **PyAV** 硬解视频流，成为一个异步生成器。 |
| `mall_flow/detect/yolo.py` | `async def detection_worker()` | 从帧队列获取数据，支持按摄像头路由到不同YOLO模型，并将结果放入检测队列。 |
| `mall_flow/reid/service.py` | `async def reid_feature_worker()` | 变为一个纯粹的特征提取器，为每个检测框生成外观特征向量。 |
| `mall_flow/calib/project.py` | `def project_to_world()` | 简化为一个同步工具函数，在流水线中被调用。 |
| `mall_flow/fusion/service.py` | `async def fusion_worker()` | 核心融合逻辑，管理Faiss索引和全局轨迹，处理重识别和空间关联。 |
| `mall_flow/api/main.py` | `FastAPI App` | 与流水线运行在同一个`asyncio`事件循环中，从结果队列获取数据服务前端。 |
| `mall_flow/comm/zmq_proxy.py` | (移除) | 进程内通信不再需要ZMQ。 |

---

## 2. 核心技术变更

### 2.1. 去JPEG化与高效解码
- **视频解码**: `mall_flow/ingest` 将从`cv2.VideoCapture`切换到 **PyAV**，可以直接访问硬件解码器（如VideoToolbox on macOS），输出`numpy.ndarray` (NV12或BGR格式)。
- **数据传输**: 在进程内的`asyncio.Queue`中直接传递Numpy数组的引用，完全消除耗时的JPEG编解码开销。

### 2.2. 多YOLO模型调度
- `mall_flow/detect/yolo.py`将实现一个**检测器路由(Detector Router)**。
- 可在`configs/cameras_enhanced.yaml`中为每个摄像头指定使用的模型。
- 不同模型的权重（如YOLOv8n, v8s, v8m）在启动时由不同的`DetWorker`加载，路由根据配置将帧分派给对应的Worker。

```yaml
# configs/cameras_enhanced.yaml 示例
cameras:
  HallWide:
    url: "data/reid0.mp4"
    model_key: "yolov8n" # <--- 新增配置项
    # ... 其他配置
  Showroom:
    url: "data/reid4.mp4"
    model_key: "yolov8s" # <--- 为重点区域使用更精确的模型
    # ... 其他配置
```

### 2.3. Re-ID 流程整合
- Re-ID功能将更紧密地集成到流水线中。
- `reid/service.py`的**特征提取**部分将被重构为一个独立的异步工作节点(`reid_feature_worker`)。
- **Faiss索引**的管理和查询逻辑将移至`fusion_worker`内部，因为它与全局轨迹的生命周期管理紧密相关。

---

## 3. Fusion关联逻辑 (保持并优化)

融合逻辑将维持现有`Re-ID优先`的健壮策略，而不是简化。
对于一个传入的观测数据`obs`：
1.  **Re-ID匹配 (最高优先级)**:
    -   使用`obs`的特征向量在Faiss索引中搜索匹配的`global_id`。
    -   如果`cosine_similarity(obs.feature, existing_track.feature) >= REID_THRESHOLD`，则关联成功。
2.  **直接匹配 (补充)**:
    -   如果`obs`由于某种原因缺失特征，则回退到使用`(camera_id, local_track_id)`进行匹配。
3.  **空间匹配 (兜底)**:
    -   作为最后手段，如果以上都失败，则在一定时空窗口内（`Δt < 1s`, `distance < 2m`）通过世界坐标进行最近邻匹配。
4.  **轨迹创建与更新**:
    -   如果无任何匹配，则创建新的`global_id`。
    -   所有轨迹状态更新继续使用**卡尔曼滤波器**进行平滑。

---

## 4. 前端API兼容性 (重要)

为确保前端无感知切换，重构后的 `mall_flow/api/main.py` 必须严格实现以下 API 契约，与 `FRONTEND_API_REFERENCE.md` 中定义的保持一致。

### 4.1. WebSocket API
-   **端点**: `ws://localhost:8000/ws`
-   **消息格式**: 必须使用 `type: "trajectory_update"`，并包含 `global_tracks` 和 `removed_tracks` 字段，以确保前端能正确渲染和清理轨迹。

    ```json
    {
      "type": "trajectory_update",
      "timestamp": 1750820123.456,
      "data": {
        "global_tracks": [
          {
            "global_id": 1001,
            "world_position": {"x": 245.6, "y": 123.8},
            "velocity": {"vx": 0.5, "vy": -0.2},
            "cameras": ["HallWide", "HallSeg"],
            "confidence": 0.87,
            "last_seen": 1750820123.456
          }
        ],
        "removed_tracks": [999, 1000]
      }
    }
    ```

### 4.2. HTTP API
-   **视频帧**: `GET /api/cameras/{camera_id}/frame`
    -   **行为**: 必须从流水线中获取最新的帧（Numpy数组），**即时编码为JPEG**格式，并作为 `Content-Type: image/jpeg` 响应返回。此点保持不变。

-   **检测数据**: `GET /api/cameras/{camera_id}/detections`
    -   **行为**: 必须返回与现有规范完全一致的丰富JSON结构。

    ```json
    {
      "camera_id": "HallWide",
      "global_tracks": [
        {
          "local_track_id": 5,
          "global_id": 1001,
          "bbox": [320, 240, 380, 360],
          "confidence": 0.87,
          "class_name": "person",
          "world_position": {"x": 245.6, "y": 123.8}
        }
      ],
      "frame_info": { "width": 1280, "height": 720 },
      "timestamp": 1750820123.456
    }
    ```

-   **其他端点**:
    -   `GET /api/stats`: 需继续提供包含 `system_health`, `tracking_metrics`, `camera_status` 的详细统计信息。
    -   `GET /api/cameras` 和 `GET /api/floor-layout`: 需继续提供详细的摄像头和地图布局配置。

---

## 5. 启动与测试

### 5.1. 启动方式
-   旧的`run_all.py`和`watchdog.py`将被一个新的、更简单的`run_pipeline.py`脚本取代。
    ```bash
    # 启动重构后的系统
    python run_pipeline.py
    ```
-   该脚本将负责初始化所有异步任务和队列，并启动FastAPI服务。

### 5.2. 测试策略
-   **单元测试**: `tests/unit/`中的测试需要调整，以适应新的异步函数和类。
-   **集成测试**: `tests/integration/test_core_pipeline.py`将被重写，以端到端的方式验证整个异步流水线的数据正确性。
-   **调试工具**: `debug/`下的一些工具如`debug_zmq_messages.py`将失效，但可以创建新的工具来检查`asyncio.Queue`的内容或监控任务状态。

---

## 6. 后续规划 (重构完成后)

1.  **性能分析与优化**: 使用`cProfile`和`asyncio`调试工具分析瓶颈，特别关注模型推理和数据拷贝。
2.  **Torch-Metal/MPS 加速**: 验证在Apple Silicon上PyTorch模型是否充分利用了MPS。
3.  **边缘部署打包**: 在此单进程模型基础上，使用`Nuitka`或类似工具打包成独立的可执行文件，简化边缘部署。

---
**End of Document**
