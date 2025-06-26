# 前端数据流与可视化架构文档

## 📋 概览

Mall Flow前端采用**混合数据获取策略**，结合WebSocket实时推送和HTTP轮询，实现多层次的数据可视化展示。

## 🏗️ 整体架构

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   ZMQ后端模块    │ => │   FastAPI网关     │ => │   前端展示层     │
├─────────────────┤    ├──────────────────┤    ├─────────────────┤
│ • ingest        │    │ • HTTP API       │    │ • 视频流展示     │
│ • detect        │    │ • WebSocket      │    │ • 轨迹地图       │
│ • reid          │    │ • 数据聚合       │    │ • 实时统计       │
│ • fusion        │    │ • 状态管理       │    │ • 检测框叠加     │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## 🔄 数据获取策略

### 1. WebSocket 实时数据流

**用途**: 高频实时数据（轨迹更新、状态变化）

```javascript
// 连接配置
const websocket = new WebSocket('ws://localhost:8000/ws');

// 消息类型处理
websocket.onmessage = (event) => {
  const message = JSON.parse(event.data);
  
  switch(message.type) {
    case 'trajectory_update':
      this.updateTrajectories(message.data);
      break;
    case 'system_stats':
      this.updateSystemStats(message.data);
      break;
    case 'detection_alert':
      this.handleDetectionAlert(message.data);
      break;
  }
};
```

**数据格式示例**:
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
    "removed_tracks": [999, 1000],  // 消失的轨迹ID
    "fusion_info": {
      "active_cameras": 5,
      "total_detections": 23,
      "processing_latency": 45.2
    }
  }
}
```

### 2. HTTP 轮询数据获取

#### 📹 视频帧流 (低频轮询)

```javascript
// 视频帧获取配置
const VIDEO_UPDATE_INTERVAL = 500; // 2 FPS
const MAX_CONCURRENT_REQUESTS = 2;

class VideoStreamManager {
  constructor() {
    this.activeRequests = new Set();
    this.frameCache = new Map();
  }
  
  async updateCameraFrame(cameraId) {
    if (this.activeRequests.size >= MAX_CONCURRENT_REQUESTS) {
      return; // 限制并发
    }
    
    this.activeRequests.add(cameraId);
    
    try {
      const response = await fetch(`/api/cameras/${cameraId}/frame`);
      if (response.ok) {
        const blob = await response.blob();
        const imageUrl = URL.createObjectURL(blob);
        this.updateVideoElement(cameraId, imageUrl);
      }
    } finally {
      this.activeRequests.delete(cameraId);
    }
  }
}
```

**API端点**: `GET /api/cameras/{camera_id}/frame`
- **返回**: JPEG二进制数据
- **Headers**: `Content-Type: image/jpeg`
- **缓存**: 前端URL.createObjectURL缓存

#### 🎯 检测框数据 (中频轮询)

```javascript
// 检测数据获取配置
const DETECTION_UPDATE_INTERVAL = 1000; // 1 FPS

async fetchDetections(cameraId) {
  try {
    const response = await fetch(`/api/cameras/${cameraId}/detections`);
    const data = await response.json();
    
    // 更新检测框叠加层
    this.updateDetectionOverlay(cameraId, data);
    
    return data;
  } catch (error) {
    console.error(`获取${cameraId}检测数据失败:`, error);
    return null;
  }
}
```

**API响应格式**:
```json
{
  "camera_id": "HallWide",
  "global_tracks": [
    {
      "local_track_id": 5,
      "global_id": 1001,
      "bbox": [320, 240, 380, 360],  // [x1, y1, x2, y2]
      "confidence": 0.87,
      "class_name": "person",
      "world_position": {"x": 245.6, "y": 123.8}
    }
  ],
  "frame_info": {
    "width": 1280,
    "height": 720,
    "fps": 25.0
  },
  "timestamp": 1750820123.456
}
```

#### 📊 系统统计 (低频轮询)

```javascript
// 系统统计配置
const STATS_UPDATE_INTERVAL = 10000; // 10秒

async fetchSystemStats() {
  try {
    const response = await fetch('/api/stats');
    const stats = await response.json();
    
    this.updateSystemMetrics(stats);
    this.updatePerformanceCharts(stats);
    
    return stats;
  } catch (error) {
    console.error('获取系统统计失败:', error);
  }
}
```

**统计数据格式**:
```json
{
  "timestamp": 1750820123.456,
  "system_health": {
    "total_messages_received": 15420,
    "processing_fps": 24.5,
    "memory_usage_mb": 1024,
    "cpu_usage_percent": 65.2
  },
  "tracking_metrics": {
    "active_global_tracks": 12,
    "total_detections_today": 8452,
    "cross_camera_matches": 234,
    "reid_success_rate": 0.891
  },
  "camera_status": {
    "HallWide": {"status": "active", "fps": 25.0},
    "HallSeg": {"status": "active", "fps": 24.8},
    "PC": {"status": "warning", "fps": 20.1},
    "PF": {"status": "active", "fps": 25.2},
    "Showroom": {"status": "active", "fps": 24.9}
  }
}
```

## 🗺️ 地图可视化系统

### 配置数据获取

```javascript
// 应用启动时一次性加载
async loadMapConfiguration() {
  try {
    // 1. 加载摄像头配置
    const camerasResponse = await fetch('/api/cameras');
    this.cameras = await camerasResponse.json();
    
    // 2. 加载楼层布局
    const layoutResponse = await fetch('/api/floor-layout');
    this.floorLayout = await layoutResponse.json();
    
    console.log('地图配置加载完成:', {
      cameras: Object.keys(this.cameras.cameras).length,
      zones: this.floorLayout.zones?.length || 0
    });
    
  } catch (error) {
    console.error('地图配置加载失败:', error);
  }
}
```

### 楼层布局数据结构

```json
{
  "map_info": {
    "width": 765,
    "height": 405,
    "scale": 1.0,
    "real_world_bounds": {
      "min_x": 0,
      "max_x": 1000,
      "min_y": 0,
      "max_y": 800
    }
  },
  "zones": [
    {
      "name": "大厅区域",
      "type": "hall",
      "polygon": [[100,50], [400,50], [400,200], [100,200]],
      "color": "#3498db",
      "opacity": 0.3
    },
    {
      "name": "走廊通道",
      "type": "corridor", 
      "polygon": [[400,50], [600,50], [600,200], [400,200]],
      "color": "#e74c3c",
      "opacity": 0.3
    }
  ],
  "overlap_regions": [
    {
      "name": "hall_overlap",
      "description": "大厅重叠区域",
      "cameras": ["HallWide", "HallSeg"],
      "polygon": [[200,100], [300,100], [300,150], [200,150]],
      "color": "#ff6b35",
      "style": "dashed"
    }
  ],
  "reference_points": [
    {"name": "入口", "x": 50, "y": 100, "type": "entrance"},
    {"name": "出口", "x": 750, "y": 300, "type": "exit"}
  ]
}
```

### 摄像头配置数据

```json
{
  "cameras": {
    "HallWide": {
      "name": "大厅广角",
      "position": {"x": 200, "y": 150},
      "resolution": {"width": 1280, "height": 720},
      "fov_angle": 60,
      "visibility_polygon": [
        [150, 100], [250, 100], [280, 200], [120, 200]
      ],
      "calibration": {
        "homography_matrix": [...],
        "distortion_params": [...]
      }
    }
  }
}
```

## 🎨 实时渲染系统

### Canvas渲染架构

```javascript
class MapRenderer {
  constructor(canvasId, overlayCanvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas.getContext('2d');
    this.overlayCanvas = document.getElementById(overlayCanvasId);
    this.overlayCtx = this.overlayCanvas.getContext('2d');
    
    this.trajectories = new Map(); // global_id -> trajectory points
    this.currentPositions = new Map(); // global_id -> current position
  }
  
  startRenderLoop() {
    const render = (timestamp) => {
      this.clearCanvas();
      
      // 渲染层级（从底到顶）
      this.renderBackground();      // 楼层图像
      this.renderZones();          // 区域标注
      this.renderCameraViews();    // 摄像头视野
      this.renderOverlapRegions(); // 重叠区域
      this.renderTrajectories();   // 历史轨迹
      this.renderCurrentPositions(); // 当前位置
      this.renderLabels();         // 文字标签
      
      requestAnimationFrame(render);
    };
    
    requestAnimationFrame(render);
  }
  
  renderTrajectories() {
    this.trajectories.forEach((trajectory, globalId) => {
      if (trajectory.points.length < 2) return;
      
      this.ctx.beginPath();
      this.ctx.strokeStyle = trajectory.color;
      this.ctx.lineWidth = 2;
      this.ctx.setLineDash([]);
      
      const points = trajectory.points;
      this.ctx.moveTo(points[0].x, points[0].y);
      
      for (let i = 1; i < points.length; i++) {
        this.ctx.lineTo(points[i].x, points[i].y);
      }
      
      this.ctx.stroke();
    });
  }
  
  renderCurrentPositions() {
    this.currentPositions.forEach((position, globalId) => {
      const canvasPos = this.worldToCanvas(position.x, position.y);
      
      // 绘制圆点
      this.ctx.beginPath();
      this.ctx.arc(canvasPos.x, canvasPos.y, 6, 0, 2 * Math.PI);
      this.ctx.fillStyle = position.color || '#ff4757';
      this.ctx.fill();
      this.ctx.strokeStyle = '#ffffff';
      this.ctx.lineWidth = 2;
      this.ctx.stroke();
      
      // 绘制ID标签
      this.ctx.fillStyle = '#2f3640';
      this.ctx.font = '12px Arial';
      this.ctx.fillText(`${globalId}`, canvasPos.x + 8, canvasPos.y - 8);
    });
  }
}
```

### 坐标系转换

```javascript
class CoordinateTransform {
  constructor(mapInfo) {
    this.worldBounds = mapInfo.real_world_bounds;
    this.canvasSize = {width: mapInfo.width, height: mapInfo.height};
  }
  
  worldToCanvas(worldX, worldY) {
    const scaleX = this.canvasSize.width / 
                   (this.worldBounds.max_x - this.worldBounds.min_x);
    const scaleY = this.canvasSize.height / 
                   (this.worldBounds.max_y - this.worldBounds.min_y);
    
    return {
      x: (worldX - this.worldBounds.min_x) * scaleX,
      y: (worldY - this.worldBounds.min_y) * scaleY
    };
  }
  
  canvasToWorld(canvasX, canvasY) {
    const scaleX = (this.worldBounds.max_x - this.worldBounds.min_x) / 
                   this.canvasSize.width;
    const scaleY = (this.worldBounds.max_y - this.worldBounds.min_y) / 
                   this.canvasSize.height;
    
    return {
      x: this.worldBounds.min_x + canvasX * scaleX,
      y: this.worldBounds.min_y + canvasY * scaleY
    };
  }
}
```

## 🎯 检测框叠加系统

### HTML结构

```html
<div class="video-container" data-camera-id="HallWide">
  <!-- 视频流图像 -->
  <img class="video-stream" 
       src="/api/cameras/HallWide/frame" 
       alt="HallWide摄像头"/>
  
  <!-- 检测框叠加层 -->
  <canvas class="detection-overlay" 
          width="1280" 
          height="720"></canvas>
  
  <!-- 状态指示器 -->
  <div class="camera-status">
    <span class="fps-indicator">25 FPS</span>
    <span class="detection-count">5 检测</span>
  </div>
</div>
```

### CSS样式

```css
.video-container {
  position: relative;
  display: inline-block;
  margin: 10px;
  border-radius: 8px;
  overflow: hidden;
  box-shadow: 0 4px 8px rgba(0,0,0,0.1);
}

.video-stream {
  display: block;
  width: 320px;
  height: 180px;
  object-fit: cover;
}

.detection-overlay {
  position: absolute;
  top: 0;
  left: 0;
  width: 320px;
  height: 180px;
  pointer-events: none;
}

.camera-status {
  position: absolute;
  top: 5px;
  right: 5px;
  background: rgba(0,0,0,0.7);
  color: white;
  padding: 2px 6px;
  border-radius: 4px;
  font-size: 10px;
}
```

### 检测框绘制逻辑

```javascript
class DetectionOverlay {
  constructor(canvas, frameInfo) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.frameInfo = frameInfo;
    
    // 计算缩放比例
    this.scaleX = canvas.width / frameInfo.width;
    this.scaleY = canvas.height / frameInfo.height;
  }
  
  drawDetections(detections) {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    
    detections.forEach(detection => {
      this.drawBoundingBox(detection);
      this.drawLabel(detection);
    });
  }
  
  drawBoundingBox(detection) {
    const [x1, y1, x2, y2] = detection.bbox;
    
    // 转换到canvas坐标
    const canvasX1 = x1 * this.scaleX;
    const canvasY1 = y1 * this.scaleY;
    const canvasX2 = x2 * this.scaleX;
    const canvasY2 = y2 * this.scaleY;
    
    // 绘制边界框
    this.ctx.strokeStyle = this.getColorByConfidence(detection.confidence);
    this.ctx.lineWidth = 2;
    this.ctx.strokeRect(
      canvasX1, canvasY1, 
      canvasX2 - canvasX1, canvasY2 - canvasY1
    );
  }
  
  drawLabel(detection) {
    const [x1, y1] = detection.bbox;
    const canvasX = x1 * this.scaleX;
    const canvasY = y1 * this.scaleY;
    
    const label = `ID:${detection.global_id} (${(detection.confidence * 100).toFixed(0)}%)`;
    
    // 绘制标签背景
    this.ctx.fillStyle = 'rgba(0,0,0,0.7)';
    const metrics = this.ctx.measureText(label);
    this.ctx.fillRect(canvasX, canvasY - 20, metrics.width + 6, 16);
    
    // 绘制标签文字
    this.ctx.fillStyle = '#ffffff';
    this.ctx.font = '12px Arial';
    this.ctx.fillText(label, canvasX + 3, canvasY - 8);
  }
  
  getColorByConfidence(confidence) {
    if (confidence > 0.8) return '#00ff00';      // 高置信度：绿色
    if (confidence > 0.6) return '#ffff00';      // 中置信度：黄色
    return '#ff6600';                            // 低置信度：橙色
  }
}
```

## 📊 数据管理与优化

### 内存管理策略

```javascript
class DataManager {
  constructor() {
    this.trajectories = new Map();
    this.maxTrajectoryLength = 50;    // 轨迹最大点数
    this.maxTotalTracks = 100;        // 最大跟踪人数
    this.inactiveTimeout = 30000;     // 30秒清理超时
    
    // 定期清理
    setInterval(() => this.performCleanup(), 60000);
  }
  
  addTrajectoryPoint(globalId, position) {
    if (!this.trajectories.has(globalId)) {
      this.trajectories.set(globalId, {
        points: [],
        color: this.generateRandomColor(),
        lastUpdate: Date.now()
      });
    }
    
    const trajectory = this.trajectories.get(globalId);
    trajectory.points.push({
      x: position.x,
      y: position.y,
      timestamp: Date.now()
    });
    
    // 限制轨迹点数
    if (trajectory.points.length > this.maxTrajectoryLength) {
      trajectory.points.shift();
    }
    
    trajectory.lastUpdate = Date.now();
  }
  
  performCleanup() {
    const now = Date.now();
    
    // 清理过期轨迹
    for (const [globalId, trajectory] of this.trajectories) {
      if (now - trajectory.lastUpdate > this.inactiveTimeout) {
        this.trajectories.delete(globalId);
        console.log(`清理过期轨迹: ${globalId}`);
      }
    }
    
    // 限制总轨迹数
    if (this.trajectories.size > this.maxTotalTracks) {
      const sortedTrajectories = Array.from(this.trajectories.entries())
        .sort((a, b) => a[1].lastUpdate - b[1].lastUpdate);
      
      const toRemove = sortedTrajectories.slice(0, 
        this.trajectories.size - this.maxTotalTracks);
      
      toRemove.forEach(([globalId]) => {
        this.trajectories.delete(globalId);
      });
    }
  }
}
```

### 性能优化策略

```javascript
class PerformanceOptimizer {
  constructor() {
    this.frameRequestActive = false;
    this.lastRenderTime = 0;
    this.targetFPS = 60;
    this.frameInterval = 1000 / this.targetFPS;
  }
  
  optimizedRender(renderFunction) {
    if (this.frameRequestActive) return;
    
    this.frameRequestActive = true;
    
    requestAnimationFrame((timestamp) => {
      // 控制渲染频率
      if (timestamp - this.lastRenderTime >= this.frameInterval) {
        renderFunction(timestamp);
        this.lastRenderTime = timestamp;
      }
      
      this.frameRequestActive = false;
    });
  }
  
  // 图像预加载和缓存
  preloadImages() {
    const imageUrls = [
      '/static/images/citic_map_765x405_cps.png'
    ];
    
    return Promise.all(imageUrls.map(url => {
      return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = url;
      });
    }));
  }
  
  // 防抖API调用
  debounce(func, delay) {
    let timeoutId;
    return (...args) => {
      clearTimeout(timeoutId);
      timeoutId = setTimeout(() => func.apply(this, args), delay);
    };
  }
}
```

## 🔧 错误处理与容错

### 连接错误处理

```javascript
class ConnectionManager {
  constructor() {
    this.websocket = null;
    this.reconnectAttempts = 0;
    this.maxReconnectAttempts = 5;
    this.reconnectDelay = 1000;
    
    this.httpRequestQueue = [];
    this.maxRetries = 3;
  }
  
  initWebSocket() {
    try {
      this.websocket = new WebSocket('ws://localhost:8000/ws');
      
      this.websocket.onopen = () => {
        console.log('✅ WebSocket连接成功');
        this.reconnectAttempts = 0;
        this.updateConnectionStatus('connected');
      };
      
      this.websocket.onmessage = (event) => {
        try {
          const message = JSON.parse(event.data);
          this.handleWebSocketMessage(message);
        } catch (error) {
          console.error('WebSocket消息解析失败:', error);
        }
      };
      
      this.websocket.onclose = () => {
        console.warn('❌ WebSocket连接断开');
        this.updateConnectionStatus('disconnected');
        this.scheduleReconnect();
      };
      
      this.websocket.onerror = (error) => {
        console.error('WebSocket错误:', error);
        this.updateConnectionStatus('error');
      };
      
    } catch (error) {
      console.error('WebSocket初始化失败:', error);
      this.scheduleReconnect();
    }
  }
  
  scheduleReconnect() {
    if (this.reconnectAttempts >= this.maxReconnectAttempts) {
      console.error('WebSocket重连次数超限，切换到轮询模式');
      this.enablePollingMode();
      return;
    }
    
    this.reconnectAttempts++;
    const delay = this.reconnectDelay * Math.pow(2, this.reconnectAttempts - 1);
    
    setTimeout(() => {
      console.log(`尝试重连WebSocket (${this.reconnectAttempts}/${this.maxReconnectAttempts})`);
      this.initWebSocket();
    }, delay);
  }
  
  async fetchWithRetry(url, options = {}, retries = this.maxRetries) {
    try {
      const response = await fetch(url, {
        ...options,
        timeout: 5000  // 5秒超时
      });
      
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}: ${response.statusText}`);
      }
      
      return response;
    } catch (error) {
      if (retries > 0) {
        console.warn(`API请求失败，重试 ${url}:`, error.message);
        await this.delay(1000);  // 等待1秒后重试
        return this.fetchWithRetry(url, options, retries - 1);
      }
      
      throw error;
    }
  }
  
  delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
  }
}
```

### 数据验证

```javascript
class DataValidator {
  static validateTrajectoryData(data) {
    if (!data || typeof data !== 'object') {
      throw new Error('无效的轨迹数据格式');
    }
    
    if (!Array.isArray(data.global_tracks)) {
      throw new Error('global_tracks必须是数组');
    }
    
    data.global_tracks.forEach((track, index) => {
      if (!track.global_id || typeof track.global_id !== 'number') {
        throw new Error(`轨迹${index}: global_id无效`);
      }
      
      if (!track.world_position || 
          typeof track.world_position.x !== 'number' ||
          typeof track.world_position.y !== 'number') {
        throw new Error(`轨迹${index}: world_position无效`);
      }
    });
    
    return true;
  }
  
  static validateDetectionData(data) {
    if (!data || !Array.isArray(data.global_tracks)) {
      throw new Error('无效的检测数据格式');
    }
    
    data.global_tracks.forEach((detection, index) => {
      if (!Array.isArray(detection.bbox) || detection.bbox.length !== 4) {
        throw new Error(`检测${index}: bbox格式错误`);
      }
      
      const [x1, y1, x2, y2] = detection.bbox;
      if (x1 >= x2 || y1 >= y2) {
        throw new Error(`检测${index}: bbox坐标无效`);
      }
    });
    
    return true;
  }
}
```

## 📈 性能监控

### 性能指标收集

```javascript
class PerformanceMonitor {
  constructor() {
    this.metrics = {
      renderTime: [],
      apiResponseTime: [],
      websocketLatency: [],
      memoryUsage: []
    };
    
    this.startMonitoring();
  }
  
  startMonitoring() {
    // 每30秒收集一次性能数据
    setInterval(() => {
      this.collectMetrics();
    }, 30000);
  }
  
  collectMetrics() {
    // 内存使用情况
    if (performance.memory) {
      this.metrics.memoryUsage.push({
        used: performance.memory.usedJSHeapSize,
        total: performance.memory.totalJSHeapSize,
        timestamp: Date.now()
      });
    }
    
    // 保持最近100个数据点
    Object.keys(this.metrics).forEach(key => {
      if (this.metrics[key].length > 100) {
        this.metrics[key] = this.metrics[key].slice(-100);
      }
    });
  }
  
  measureRenderTime(renderFunction) {
    const start = performance.now();
    const result = renderFunction();
    const end = performance.now();
    
    this.metrics.renderTime.push({
      duration: end - start,
      timestamp: Date.now()
    });
    
    return result;
  }
  
  measureApiCall(apiFunction) {
    const start = performance.now();
    
    return apiFunction().then(result => {
      const end = performance.now();
      this.metrics.apiResponseTime.push({
        duration: end - start,
        timestamp: Date.now()
      });
      return result;
    });
  }
  
  getPerformanceReport() {
    const report = {};
    
    Object.keys(this.metrics).forEach(key => {
      const data = this.metrics[key];
      if (data.length > 0) {
        const durations = data.map(item => item.duration || item.used);
        report[key] = {
          avg: durations.reduce((a, b) => a + b, 0) / durations.length,
          min: Math.min(...durations),
          max: Math.max(...durations),
          samples: data.length
        };
      }
    });
    
    return report;
  }
}
```

---

这份文档详细描述了Mall Flow系统的前端数据流架构，包括数据获取策略、可视化系统、性能优化和错误处理等核心技术实现细节。