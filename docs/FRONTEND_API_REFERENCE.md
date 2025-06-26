# 前端API参考手册

## 📡 API端点速查

### 实时数据端点

| 端点 | 方法 | 频率 | 数据类型 | 说明 |
|------|------|------|----------|------|
| `/ws` | WebSocket | 实时 | JSON | 轨迹更新、系统状态 |
| `/api/cameras/{id}/frame` | GET | 2 FPS | JPEG | 视频帧图像 |
| `/api/cameras/{id}/detections` | GET | 1 FPS | JSON | 检测框数据 |
| `/api/stats` | GET | 10s | JSON | 系统性能统计 |

### 配置端点 (启动时)

| 端点 | 方法 | 缓存 | 返回 | 说明 |
|------|------|------|------|------|
| `/api/cameras` | GET | 应用级 | JSON | 摄像头配置 |
| `/api/floor-layout` | GET | 应用级 | JSON | 楼层布局 |
| `/healthz` | GET | 无 | JSON | 系统健康状态 |

## 📊 数据格式规范

### WebSocket消息

```typescript
interface TrajectoryUpdate {
  type: "trajectory_update";
  timestamp: number;
  data: {
    global_tracks: GlobalTrack[];
    removed_tracks?: number[];
    fusion_info?: FusionInfo;
  };
}

interface GlobalTrack {
  global_id: number;
  world_position: {x: number, y: number};
  velocity?: {vx: number, vy: number};
  cameras: string[];
  confidence: number;
  last_seen: number;
}
```

### HTTP响应格式

#### 检测数据
```typescript
interface DetectionResponse {
  camera_id: string;
  global_tracks: DetectionTrack[];
  frame_info: {
    width: number;
    height: number;
    fps?: number;
  };
  timestamp: number;
}

interface DetectionTrack {
  local_track_id: number;
  global_id: number;
  bbox: [number, number, number, number]; // [x1,y1,x2,y2]
  confidence: number;
  class_name: string;
  world_position?: {x: number, y: number};
}
```

#### 系统统计
```typescript
interface SystemStats {
  timestamp: number;
  system_health: {
    total_messages_received: number;
    processing_fps: number;
    memory_usage_mb: number;
    cpu_usage_percent: number;
  };
  tracking_metrics: {
    active_global_tracks: number;
    total_detections_today: number;
    cross_camera_matches: number;
    reid_success_rate: number;
  };
  camera_status: Record<string, CameraStatus>;
}

interface CameraStatus {
  status: "active" | "warning" | "error" | "inactive";
  fps: number;
  last_frame?: number;
  error_message?: string;
}
```

#### 楼层布局配置
```typescript
interface FloorLayout {
  map_info: {
    width: number;
    height: number;
    scale: number;
    real_world_bounds: {
      min_x: number;
      max_x: number;
      min_y: number;
      max_y: number;
    };
  };
  zones: Zone[];
  overlap_regions: OverlapRegion[];
  reference_points: ReferencePoint[];
}

interface Zone {
  name: string;
  type: "hall" | "corridor" | "showroom" | "escalator" | "outside";
  polygon: [number, number][];
  color: string;
  opacity: number;
}

interface OverlapRegion {
  name: string;
  description: string;
  cameras: string[];
  polygon: [number, number][];
  color: string;
  style: "solid" | "dashed";
}
```

## 🎨 前端渲染接口

### Canvas渲染类

```typescript
class MapRenderer {
  constructor(canvasId: string, overlayCanvasId: string);
  
  // 渲染方法
  startRenderLoop(): void;
  renderTrajectories(): void;
  renderCurrentPositions(): void;
  renderCameraViews(): void;
  renderZones(): void;
  renderOverlapRegions(): void;
  
  // 数据更新
  updateTrajectory(globalId: number, position: {x: number, y: number}): void;
  removeTrajectory(globalId: number): void;
  
  // 坐标转换
  worldToCanvas(worldX: number, worldY: number): {x: number, y: number};
  canvasToWorld(canvasX: number, canvasY: number): {x: number, y: number};
}

class DetectionOverlay {
  constructor(canvas: HTMLCanvasElement, frameInfo: FrameInfo);
  
  drawDetections(detections: DetectionTrack[]): void;
  drawBoundingBox(detection: DetectionTrack): void;
  drawLabel(detection: DetectionTrack): void;
  getColorByConfidence(confidence: number): string;
}
```

### 数据管理类

```typescript
class DataManager {
  // 轨迹管理
  addTrajectoryPoint(globalId: number, position: {x: number, y: number}): void;
  getTrajectory(globalId: number): TrajectoryData | null;
  removeTrajectory(globalId: number): void;
  
  // 内存管理
  performCleanup(): void;
  setMaxTrajectoryLength(length: number): void;
  setMaxTotalTracks(count: number): void;
  
  // 配置管理
  loadCameraConfig(): Promise<CameraConfig>;
  loadFloorLayout(): Promise<FloorLayout>;
}

class ConnectionManager {
  // WebSocket管理
  initWebSocket(): void;
  scheduleReconnect(): void;
  
  // HTTP请求管理
  fetchWithRetry(url: string, options?: RequestInit, retries?: number): Promise<Response>;
  
  // 状态管理
  updateConnectionStatus(status: 'connected' | 'disconnected' | 'error'): void;
}
```

## 🔧 配置选项

### 前端配置常量

```typescript
const CONFIG = {
  // 更新频率
  VIDEO_UPDATE_INTERVAL: 500,    // 视频帧更新间隔 (ms)
  DETECTION_UPDATE_INTERVAL: 1000, // 检测数据更新间隔 (ms)
  STATS_UPDATE_INTERVAL: 10000,  // 统计数据更新间隔 (ms)
  
  // 性能限制
  MAX_TRAJECTORY_LENGTH: 50,     // 最大轨迹点数
  MAX_TOTAL_TRACKS: 100,         // 最大跟踪人数
  INACTIVE_TRACK_TIMEOUT: 30000, // 轨迹超时时间 (ms)
  MAX_CONCURRENT_REQUESTS: 2,    // 最大并发请求数
  
  // 渲染配置
  TARGET_FPS: 60,                // 目标渲染帧率
  CANVAS_WIDTH: 765,             // Canvas宽度
  CANVAS_HEIGHT: 405,            // Canvas高度
  
  // WebSocket配置
  WS_RECONNECT_DELAY: 1000,      // 重连延迟 (ms)
  MAX_RECONNECT_ATTEMPTS: 5,     // 最大重连次数
  WS_HEARTBEAT_INTERVAL: 30000,  // 心跳间隔 (ms)
  
  // HTTP配置
  HTTP_TIMEOUT: 5000,            // HTTP请求超时 (ms)
  MAX_HTTP_RETRIES: 3,           // HTTP最大重试次数
  RETRY_DELAY: 1000              // 重试延迟 (ms)
};
```

### 样式配置

```css
/* 视频容器 */
.video-container {
  position: relative;
  width: 320px;
  height: 180px;
  margin: 10px;
  border-radius: 8px;
  overflow: hidden;
}

/* 检测框样式 */
.detection-overlay {
  position: absolute;
  top: 0;
  left: 0;
  pointer-events: none;
}

/* 地图容器 */
.map-container {
  position: relative;
  width: 765px;
  height: 405px;
}

/* Canvas层级 */
#trajectory-map {
  position: absolute;
  z-index: 2;
}

#camera-overlay {
  position: absolute;
  z-index: 3;
}
```

## 🚀 使用示例

### 基本初始化

```javascript
// 1. 初始化应用
const app = new MallFlowApp();

// 2. 配置选项
app.setConfig({
  maxTrajectoryLength: 50,
  maxTotalTracks: 100,
  enableWebSocket: true,
  enableVideoStreams: true
});

// 3. 启动应用
await app.init();
```

### 自定义数据处理

```javascript
// 处理轨迹更新
app.onTrajectoryUpdate = (data) => {
  data.global_tracks.forEach(track => {
    console.log(`Person ${track.global_id} at (${track.world_position.x}, ${track.world_position.y})`);
  });
};

// 处理检测数据
app.onDetectionUpdate = (cameraId, detections) => {
  console.log(`Camera ${cameraId}: ${detections.global_tracks.length} detections`);
};

// 处理连接状态
app.onConnectionChange = (status) => {
  console.log(`Connection status: ${status}`);
};
```

### 错误处理

```javascript
// 全局错误处理
app.onError = (error, context) => {
  console.error(`Error in ${context}:`, error);
  
  // 根据错误类型采取不同措施
  switch (error.type) {
    case 'websocket_error':
      app.enablePollingMode();
      break;
    case 'http_error':
      app.showErrorMessage('网络连接异常');
      break;
    case 'data_validation_error':
      app.skipInvalidData();
      break;
  }
};
```

## 📱 响应式设计

### 移动端适配

```css
@media (max-width: 768px) {
  .video-grid {
    grid-template-columns: 1fr;
  }
  
  .map-container {
    width: 100%;
    height: auto;
    aspect-ratio: 765/405;
  }
  
  .analytics-grid {
    grid-template-columns: 1fr;
  }
}
```

### 性能优化建议

1. **数据管理**
   - 使用节流(throttle)控制高频数据更新
   - 实现虚拟滚动处理大量轨迹数据
   - 定期清理DOM中的过期元素

2. **渲染优化**
   - 使用`requestAnimationFrame`控制渲染频率
   - 实现脏区域检测，只重绘变化部分
   - 合并多个Canvas操作到单次绘制

3. **内存优化**
   - 及时释放Blob URL对象
   - 限制轨迹历史长度
   - 定期执行垃圾回收清理

4. **网络优化**
   - 实现请求去重，避免重复API调用
   - 使用适当的缓存策略
   - 在网络较差时降低更新频率