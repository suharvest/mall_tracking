# MallFlow 多平台跨摄像头融合 Reference Design 与实机评测基线

本文档汇总 MallFlow 跨摄像头行人跟踪与空间融合方案的参考架构、硬件平台适配规范、标定评测集精度基线与 4 类边缘部署设备实机稳定性压测数据，用于 SenseCraft Solution 上架及 Seeed Wiki 文档编写。

---

## 1. 系统参考架构（Reference Design）

```
4x RTSP / MP4 视频流
   │
   ▼
[推理后端适配层 mall_flow/backends/] ── 仅负责单帧检测 + Re-ID 特征提取
   ├── PyTorch / Ultralytics (CPU / CUDA / MPS)      → boards/pytorch_cpu.yaml
   ├── NVIDIA TensorRT 10.x FP16 (Jetson Orin)       → boards/jetson_orin.yaml
   └── Rockchip RKNNLite 2.3.x (RK3588 / RK3576)     → boards/rk3588.yaml · boards/rk3576.yaml
   │
   │  统一输出: List[DetectionBox]（原图坐标）+ L2 归一化 Re-ID 向量（或 None）
   ▼
[局部跟踪器 mall_flow/detect/local_tracker.py] ── 零 torch/ultralytics 依赖
   └── 每路独立两阶段 ByteTrack 关联（高分 fuse_score + 低分纯 IoU 延续）
   │
   ▼
[地面标定投影 mall_flow/calib/projector.py]
   └── 单应矩阵投影 + 图像边缘截断质量衰减 + 射线各向异性协方差
   │
   ▼
[跨摄像头融合核心 mall_flow/fusion/async_service.py]
   ├── 马氏距离 χ² 门控 + 外观 Re-ID 余弦相似度联合关联
   ├── Lost 池盲区接力（跨无重叠摄像头基于 Re-ID + 拓扑邻接表恢复全局 ID）
   ├── 周期性聚类合并 + 异维 Re-ID 隔离（128/256/512 维严格互斥）
   └── 单调时钟（实时流水线）/ Unix 时钟（外部服务）显式隔离
   │
   ▼
[FastAPI + WebSocket 实时控制台] ── SenseCraft UI 风格（中/英双语）
```

### 核心工程约束

- **默认路径零破坏**：无参数启动 `python run_pipeline.py` 保持既有 PyTorch/Ultralytics 路径；仅通过 `--backend tensorrt|rknn|auto`、`--board <name>` 或 `INFERENCE_BACKEND` / `BOARD` 环境变量显式启用多平台推理基座（`fail-closed` 启动校验）。
- **几何与后处理单一权威**：TensorRT 与 RKNN 共用 [base.py](../mall_flow/backends/base.py) 中的整数对齐 `letterbox_rgb`、`unletterbox_xyxy`、`finalize_detections`（先裁剪过滤纯 padding 框再执行 NMS）以及 `float64` 范数防溢出的 `sanitize_embedding`。
- **纯配置扩展新板卡**：新增硬件规格只需在 `boards/` 添加 YAML（指定 `backend`、输入尺寸、模型路径与 `reid_dim`），无需改动跟踪与融合核心代码。

---

## 2. 标定 5 场景融合核心精度评测（Synthetic Fusion Benchmark）

评测命令：`python eval/run_benchmark.py --mode calibrated`  
数据集：`eval/datasets/citic_calibrated_bench.json`（60 步 / 327 个 GT 轨迹点，使用真实摄像头单应标定矩阵配合合成轨迹框与预设相似度外观向量，覆盖重叠交接、近距交叉、远距斜视角、边缘截断框与 PC→PF 盲区接力；按 TrackEval Identity / CLEAR 口径评估空间+外观融合核心，而非端到端实景检测+Re-ID）。

| 指标 | Baseline（原始空间最近邻） | Optimized（马氏门控 + Re-ID + 聚类合并） | 变化 |
|---|---:|---:|---|
| **IDF1** | 0.1226 | **0.8411** | +0.7185 |
| **IDP** | 0.0653 | **0.7324** | +0.6671 |
| **IDR** | 1.0000 | **0.9878** | -0.0122 |
| **IDSW（ID 切换次数）** | 0 | **0** | 持平 |
| **Frag（轨迹碎片）** | 0 | **0** | 持平 |
| **预测轨迹数（GT=6）** | 256 | **8** | -96.9% 冗余分裂 |
| **地面定位 RMSE / P95** | 0.1146 / 0.1989 m | **0.1370 / 0.2003 m** | ~20 cm 级定位（P95 0.2003 m） |

---

## 3. 支持设备 4 路真实视频稳定性实测数据（Device Benchmark）

评测命令：`python eval/run_benchmark.py --mode video --seconds 4 --fps 5 --board <board_yaml>`（容器内复现需 `--entrypoint python3` 并挂载 `-v $(pwd)/data:/opt/mall_tracking/data:ro`）  
输入：`data/backup/reid_orig0.mp4` ~ `reid_orig3.mp4`（4 路 1080p@30fps 实景视频，每路采样 20 帧共 **80 帧**，在评测循环中顺序解码与推理）。  
模型：检测为 YOLOv8n（`model_key=yolov8n`，640×640，Jetson 使用 FP16 TensorRT 10.3.0，RK3588/RK3576 使用 FP16 RKNNLite 2.3.2），Re-ID 为 OSNet-x0.5（256×128，512 维）。

| 部署设备 | 推理后端 | 处理帧数 | 有效裁剪 / Re-ID 成功 | 读帧/推理/Re-ID 错误 | 总耗时 | 有效总 FPS | 检测 P50 / P95 | Re-ID P50 | 融合 P95 | 峰值 RSS 内存 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NVIDIA Jetson Orin NX** | `tensorrt` (FP16) | 80 | 114 / 114 (100%) | **0 / 0 / 0** | **4.15 s** | **19.27 FPS** | **11.83** / 27.53 ms | **4.75 ms** | 2.72 ms | 774.4 MB |
| **Radxa Rock 5T (RK3588)** | `rknn` (NPU) | 80 | 86 / 86 (100%) | **0 / 0 / 0** | 6.27 s | **12.76 FPS** | 47.66 / 51.71 ms | **7.61 ms** | 4.71 ms | **602.2 MB** |
| **NVIDIA Jetson Orin Nano Super** | `tensorrt` (FP16) | 80 | 113 / 113 (100%) | **0 / 0 / 0** | 6.29 s | **12.72 FPS** | 24.18 / 32.68 ms | 13.69 ms | 4.09 ms | 725.4 MB |
| **LubanCat (RK3576)** | `rknn` (NPU) | 80 | 86 / 86 (100%) | **0 / 0 / 0** | 8.45 s | **9.47 FPS** | 59.44 / 66.50 ms | 11.04 ms | 7.47 ms | **603.2 MB** |

### 实机选型与部署建议（Wiki / Solution 参考）

1. **4 路多摄实测吞吐与选型参考**：上述数据来自 4 秒离线 MP4 顺序解码+推理+融合基准循环，反映各板卡在零错误、100% Re-ID 提取下的聚合处理吞吐与进程峰值 RSS（实际并发 RTSP 流吞吐与长稳内存需在现场流下另行实测）。按聚合 FPS 对比 4 路 @ 5fps（20.00 FPS）：Orin NX 实测 **19.27 FPS**，Orin Nano Super（**12.72 FPS**）与 RK3588（**12.76 FPS**）可参考按 2–3 路 @ 5fps 或降采样配置，RK3576（**9.47 FPS**）适合 1–2 路轻量场景。
2. **容器部署前置条件**：
   - 使用 [docker-compose.jetson.yml](../docker-compose.jetson.yml) 或 [docker-compose.rk.yml](../docker-compose.rk.yml) 启动前，需在宿主机 `./models/` 准备对应板卡的模型文件，并在 `./configs/cameras_enhanced.yaml` 配置真实 RTSP 流（若回放本地视频，需在 Compose 中额外挂载视频目录如 `- ./data:/opt/mall_tracking/data:ro` 并修改配置中的路径）。
   - RK3576 需显式指定 `BOARD=rk3576 docker compose -f docker-compose.rk.yml up -d`（默认 `BOARD=rk3588`）。
   - API 默认监听 `127.0.0.1:8000`；如需局域网访问，可在部署前显式设置 `API_HOST=0.0.0.0` 并配合防火墙/反向代理鉴权。
3. **内存占用**：TensorRT/RKNN 基座在运行时完全不加载 PyTorch 与 Ultralytics，4 路离线基准进程峰值 RSS 仅 **602–774 MB**。
4. **Jetson TensorRT 注意事项**：
   - `.engine` 需在目标 Jetson 本机与当前 TensorRT 版本下构建（不具备跨版本/跨架构可移植性）；自动构建脚本要求 ONNX 为**静态输入尺寸**（检测 `1x3x640x640`、Re-ID `1x3x256x128`）。
   - 若系统 Python 中 `numpy>=2.0` 与系统 `cv2`（针对 NumPy 1.x 编译）冲突，建议使用独立 `uv venv --system-site-packages` 并固定 `numpy<2`。
5. **Rockchip RKNN 注意事项**：
   - 需在 x86_64 主机通过 `rknn-toolkit2` 导出 6 张量 raw DFL 检测头（3 个步长 `8/16/32` 的 `cls (1,1,h,w)` + `box (1,64,h,w)`，启用均值/方差预处理参数使板端直接接收 RGB `uint8` NHWC 输入）。
   - RKNN 启动期空推理校验会自动拒绝输出头不匹配的模型（例如误放 51 通道 pose 模型时在初始化即报错释放 NPU 资源）。

---

## 4. 可用素材清单（上架与 Wiki）

- **实时控制台截图**（SenseCraft UI 中/英双语，4 路实景同框）：
  - [console_zh_top.png](./screenshots/console_zh_top.png) / [console_zh_full.png](./screenshots/console_zh_full.png)
  - [console_en_top.png](./screenshots/console_en_top.png) / [console_en_full.png](./screenshots/console_en_full.png)
- **接口与数据流文档**：
  - [FRONTEND_API_REFERENCE.md](./FRONTEND_API_REFERENCE.md)
  - [FRONTEND_DATA_FLOW.md](./FRONTEND_DATA_FLOW.md)
