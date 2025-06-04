# 商场 IP 摄像头人流追踪 Demo – 详细开发需求说明  
_v2.0 – 2025‑06‑04_

> **本文档目标**  
> * 将 Demo 阶段所需 _所有_ 功能、接口、 corner cases 与测试准则一次性列清，避免后期返工  
> * 采用 Markdown + Mermaid ∕ ASCII 图示，便于后续转 Confluence / Notion  
> * 保持 **无 Docker、本地 uv** 开发模型，同时兼容未来容器化导出  

---

## 0 项目信息

| 项              | 说明 |
|-----------------|------|
| **业务目标**     | 追踪顾客流线、识别驻留热区，为商场租金定价、动线优化提供数据 |
| **Demo 范围**     | 4 路 720p RTSP、10 FPS；单楼层 (≈60 m × 40 m) |
| **硬件**         | 本机 macOS 15 (M3 Pro)、可选一台云 RTX 3060；后期 Jetson Orin Nano / RasPi + Hailo‑8 |
| **实时指标**     | Dashboard 刷新 1 Hz；端到端延迟 < 2 s |
| **代码管理**     | GitHub Private repo，main / dev 双分支；Git Hook 走 pre‑commit |
| **依赖管理**     | **uv** + requirements.lock；CI 用 `uv pip sync` |
| **License 限定** | 仅可引入 MIT / Apache‑2.0 / BSD；禁止 GPL /
AGPL 依赖 |

---

## 1 整体架构

### 1.1 组件视图 (Mermaid)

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

### 1.2 时序图（核心 200 ms Pipeline）

```mermaid
sequenceDiagram
    participant Cam as Camera
    participant Grab as Frame‑Grab
    participant Det as Detector
    participant Trk as Tracker
    participant ID as ReID
    participant Ana as Analytics
    participant API as FastAPI

    Cam->>Grab: RTSP frame (33 ms)
    Grab->>Det: JPEG bytes (ZMQ)
    Det->>Trk: bboxes (8 ms)
    Trk->>ID: local tracks (gRPC)
    ID-->>Ana: global id tracks (10 ms)
    Ana->>API: KPI JSON / WS (20 ms)
    API-->>Browser: Heatmap PNG + metrics
```

---

## 2 模块清单 & 接口

| # | 模块 | 主要职责 | 可执行入口 | 输入 → 输出 | 关键依赖 |
|---|------|---------|-----------|------------|----------|
| 1 | **Frame‑Grab** | FFmpeg 解码、抽帧、推 ZMQ | `python -m ingest.cam_ingest` | RTSP URL → JPEG (msgpack) | opencv / ffmpeg |
| 2 | **Detector** | YOLOv8n‑tiny 推理 | `python -m detect.yolo` | JPEG → bboxes | ultralytics |
| 3 | **Tracker** | ByteTrack IoU‑tracker | `python -m track.bytetrack` | bboxes → local_id | NumPy |
| 4 | **ReID Svc** | 512‑d OSNet 特征 + Faiss HNSW | `python -m reid.service` | local_id → global_id | torchreid / faiss |
| 5 | **Projection** | 单应矩阵投影至楼层平面 | `python -m calib.project` | bbox center → (x,y) m | OpenCV |
| 6 | **Analytics** | KDE 热图、轨迹切段、驻留事件 | `python -m analytics.core` | (x,y,t) → KPI rows | pandas |
| 7 | **Store** | DuckDB 表、Parquet 分区 | `duckdb –listen` | KPI → SQL | duckdb |
| 8 | **Gateway** | REST + WebSocket 服务 | `python -m api.main` | SQL / live msg → HTTP/WS | FastAPI |
| 9 | **Dashboard** | 浏览器端热图、指标 | `npm run dev` | WS → 画布 | Vue3 + ECharts |

---

## 3 配置文件规范

### 3.1 `configs/cams.yaml`

```yaml
north_gate:
  url: rtsp://admin:pwd@10.0.0.11:554/stream1
  homography: configs/north_gate_h.json
  fps: 10
  roi: [[0,0],[1280,720]]   # 可选剪裁 ROI
east_aisle: { ... }
```

### 3.2 `configs/system.env`

```
MALLFLOW_LOGLEVEL=INFO
REMOTE_TORCH_DEVICE=cpu          # or cuda:0
ZMQ_URI=ipc:///tmp/mall.zmq
DUCKDB_PATH=./data/mall.duckdb
```

---

## 4 Corner Cases & 防护措施

| 场景 | 风险 | 解决方案 |
|------|------|----------|
| **摄像头离线 / IP 变动** | 无帧 → 空洞数据 | `cam_ingest` 自动重连；摄像头列表热更新 (watchdog) |
| **NTP 不同步** | 跨摄时间轴错位 | `Frame‑Grab` 时间戳以接收时间为准 + 时差平滑 |
| **强光/背光** | 检测漏检 ↑ | 自动曝光阈值检查；夜间切换 `yolov8n-seg` |
| **大流量遮挡** | ID 漂移 | ByteTrack + ReID 双保险；丢失 > 1 s 重新分配 |
| **帧率突降** | 延迟累积 | 跟踪模块启用 **帧丢弃策略**：“latest only” |
| **ReID 误匹配** | 轨迹跳跃 | HNSW 半径阈值 0.55；加空间门限 (5 m / 1 s) |
| **隐私合规** | 存人脸/原图违规 | 默认只持久化 (x,y,t,global_id)；原始帧仅环形缓冲 30 s |
| **磁盘写满** | DuckDB 写失败 | 日志报警 + Parquet rolling; 同步删除 >30 天旧分区 |
| **MPS 不支持 op prim** | 推理崩溃 | 运行前自检 `torch.compile`; 回退 CPU |

---

## 5 日志与监控

### 5.1 日志格式

```json
{
  "ts": "2025-06-04T10:33:12.071Z",
  "level": "INFO",
  "mod": "detector",
  "cam": "north_gate",
  "fps": 9.8,
  "queue_lag_ms": 12
}
```

* 统一 **JSON Lines**；日志落 `logs/YYYY‑MM‑DD/*.log`  
* Grafana agent 可直接监控 `fps`, `queue_lag_ms`, `error_rate`

### 5.2 健康探针

| 模块 | 端口 | 路径 | 期望返回 |
|------|------|------|---------|
| Gateway | 8000 | `/healthz` | `{"ok":true,"ducks":"rw"}` |
| ReID Svc | 50051 | `/mallflow.Tracker/Health` | `SERVING` |

---

## 6 测试计划

| 层次 | 用例数 | 工具 | 关键点 |
|------|-------|------|-------|
| **单元** | ≥ 100 | pytest | bboxes IOU、HNSW 搜索 |
| **集成** | 12 | pytest‑async / Playwright | WS 订阅、DB 写入 |
| **端到端** | 3×30 min 录像 | `scripts/e2e_eval.py` | 轨迹召回 > 0.9 |
| **性能** | 2 | `scripts/benchmark.py` | MPS vs CPU FPS |


---

## 7 部署与打包

```bash
# 生产 zipapp
make pack            # -> dist/mall_flow.pyz

# 生产 docker (可选)
make pack DOCKER=1   # -> mall-flow:latest
```

| 产物 | 说明 |
|------|------|
| `mall_flow.pyz` | 单文件执行 `python mall_flow.pyz run-gateway` |
| `wheel` | `pip install mall_flow-*.whl` |
| `docker` | 入口 `/entrypoint.sh`，可接受 `--device cuda` |

---

## 8 性能指标 & Benchmark 脚本

| 指标 | 目标 | `scripts/benchmark.py` 输出字段 |
|------|------|--------------------------------|
| 单帧推理时长 | < 30 ms (MPS) | `det_ms`, `trk_ms`, `reid_ms` |
| Pipeline 延迟 | < 250 ms | `end2end_ms` |
| 内存占用 | < 3 GB | `rss_mb` |

