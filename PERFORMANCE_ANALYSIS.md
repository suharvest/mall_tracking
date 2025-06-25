# Mall Flow 系统性能分析报告 - 18秒延迟问题

## 🚨 关键性能问题发现

### 1. FPS配置不一致 (潜在的主要原因)

**问题描述**: 
- 代码中硬编码 `target_fps=5`，但配置文件中各摄像头FPS不同
- 实际视频FPS与系统处理速度不匹配

**具体位置**:
```python
# mall_flow/ingest/cam_ingest.py:346
grabber = FrameGrabber(
    camera_id=camera_id,
    rtsp_url=config["url"],
    target_fps=5,  # ❌ 硬编码，与配置文件不符
    roi=roi,
    loop=config.get("loop", False)
)
```

**配置文件中的实际FPS**:
```yaml
# configs/cameras_enhanced.yaml
HallWide: fps: 10
HallSeg: fps: 25   # ⚠️ 5倍差异！
PC: fps: 12
PF: fps: 12
Showroom: fps: 10
```

**延迟影响**: HallSeg期望25FPS但只处理5FPS，造成20帧积压 = 0.8秒延迟

### 2. ByteTrack缓冲区过大

**问题描述**:
```yaml
# configs/bytetrack_custom.yaml:8
track_buffer: 30  # 30帧缓冲
```

**延迟计算**:
- 30帧 ÷ 5FPS = 6秒缓冲延迟
- 每个摄像头独立缓冲，总延迟累积

### 3. 系统缓冲区配置

**相关配置**:
```env
# configs/system.env
BUFFER_DURATION=30        # 30秒数据缓冲
TRACK_MAX_TIME_LOST=20    # 20帧最大跟踪丢失时间
MAX_QUEUE_SIZE=100        # 队列大小限制
```

**融合模块配置**:
```yaml
# configs/cameras_enhanced.yaml:195-196
observation_buffer_size: 2.0    # 2秒观测缓冲
time_alignment_tolerance: 0.1   # 0.1秒时间对齐容差
```

### 4. ZMQ消息缓冲

**当前状态**:
- 使用 `conflate=True` 在检测模块，丢弃旧消息
- 缺少高水位线(HWM)设置，可能导致消息积压
- 观测队列: `maxsize=1000` (fusion service)

### 5. 视频文件处理策略

**问题**:
```python
# mall_flow/ingest/cam_ingest.py:85
middle_frame = total_frames // 3  # 跳转到1/3处
self.cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
```

**影响**: 时间戳可能不连续，影响时序同步

## 🎯 建议的修复优先级

### 高优先级 (可能直接解决18秒延迟)

1. **修复FPS配置不一致**
   - 使用配置文件中的实际FPS值
   - 或统一所有摄像头到相同FPS

2. **减少ByteTrack缓冲区**
   - 将 `track_buffer` 从30降到5-10
   - 减少跟踪延迟

3. **添加ZMQ高水位线设置**
   - 防止消息积压

### 中优先级

4. **优化融合模块缓冲**
   - 减少 `observation_buffer_size` 到0.5秒
   - 调整队列大小

5. **检查帧率控制逻辑**
   - 确保睡眠时间计算正确

### 低优先级

6. **优化视频文件处理**
   - 移除跳转逻辑或改进时间戳处理

## 🔧 具体修复建议

### 1. 修复cam_ingest.py中的FPS问题

```python
# 当前 (第346行)
target_fps=5,

# 修复后
target_fps=config.get("fps", 10),  # 使用配置文件中的FPS
```

### 2. 调整ByteTrack配置

```yaml
# configs/bytetrack_custom.yaml
track_buffer: 10  # 从30减少到10
```

### 3. 添加ZMQ性能优化

```python
# mall_flow/utils/zmq_utils.py
socket.setsockopt(zmq.SNDHWM, 10)  # 发送高水位线
socket.setsockopt(zmq.RCVHWM, 10)  # 接收高水位线
```

## 📈 预期改进效果

**修复FPS配置**: 减少0.8-4秒延迟（不同摄像头）
**减少track_buffer**: 减少4-6秒延迟  
**ZMQ优化**: 减少消息积压延迟
**总预期改进**: 5-15秒延迟减少

这些修复应该能够显著减少甚至消除18秒延迟问题。