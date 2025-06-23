# Mall Flow Tracking System - 技术规范文档

## 一、项目概述

### 1.1 系统架构

Mall Flow是一个基于多摄像头的实时人员追踪和融合系统，采用分布式微服务架构，通过ZMQ消息队列实现模块间通信。

```
┌─────────────────────────────────────────────────────────────┐
│                     数据采集层 (Data Ingestion)              │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐       │
│  │Camera 1 │  │Camera 2 │  │Camera 3 │  │Camera N │       │
│  └────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘       │
└───────┼────────────┼────────────┼────────────┼─────────────┘
        │frames.*    │            │            │
┌───────▼────────────▼────────────▼────────────▼─────────────┐
│                    处理层 (Processing Layer)                │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │Detection+Track│  │    Fusion    │  │  Projection  │     │
│  │   (YOLO)     │  │   Service    │  │   Service    │     │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘     │
│         │tracks.*         │fusion.*         │coords.*      │
└─────────┼─────────────────┼─────────────────┼──────────────┘
          │                 │                 │
┌─────────▼─────────────────▼─────────────────▼──────────────┐
│                    分析层 (Analytics Layer)                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   Heatmap    │  │  Trajectory  │  │   Dwelling   │     │
│  │  Generator   │  │   Analyzer   │  │  Detector    │     │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘     │
└─────────┼─────────────────┼─────────────────┼──────────────┘
          │                 │                 │
┌─────────▼─────────────────▼─────────────────▼──────────────┐
│                  存储与展示层 (Storage & API)               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   DuckDB     │  │  API Gateway │  │  Web Frontend│     │
│  │  Storage     │  │   (FastAPI)  │  │  (HTML/JS)   │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└─────────────────────────────────────────────────────────────┘
```

### 1.2 核心特性

- **多摄像头实时融合**: 支持5路摄像头同时工作，实现跨镜头人员关联
- **高精度坐标投影**: 基于相机标定参数的世界坐标变换
- **智能轨迹管理**: 轨迹预测、平滑和异常检测
- **时空一致性约束**: 物理运动规律验证，防止错误关联
- **实时可视化**: 地图上轨迹渲染和视频流叠加显示

## 二、技术实现

### 2.1 多摄像头融合算法

#### 空间关联算法

基于重叠区域的空间位置关联：

```python
class SpatialAssociator:
    def associate(self, observations):
        # 1. 检查重叠区域中的观测
        for region in self.overlap_regions:
            observations_in_region = self._get_observations_in_region(observations, region)
            
            # 2. 计算距离矩阵（考虑投影误差）
            distance_matrix = self._compute_distance_matrix(observations_in_region)
            
            # 3. 匈牙利算法最优匹配
            matches = self._hungarian_matching(distance_matrix, max_distance=1.0)
            
            # 4. 创建空间关联
            associations.append(SpatialAssociation(...))
```

**重叠区域配置**:
- hall_overlap: HallWide + HallSeg 摄像头重叠区域
- corridor_overlap: PC + HallSeg 摄像头重叠区域  
- showroom_entrance: Showroom + PC 摄像头重叠区域

#### 位置融合算法

基于卡尔曼滤波的多观测融合：

```python
class PositionFuser:
    def fuse_positions(self, observations, global_id):
        # 1. 计算观测权重
        weights = [self._compute_position_weight(obs) for obs in observations]
        
        # 2. 加权平均位置
        weighted_position = np.average(positions, weights=weights)
        
        # 3. 卡尔曼滤波更新
        kf = self.kalman_filters[global_id]
        kf.predict()
        kf.update(weighted_position, position_covariance)
        
        return FusedPosition(...)
```

**权重计算因子**:
- 检测置信度 (40%)
- 标定质量 (30%) 
- 观测距离 (20%)
- 视角因素 (10%)

#### 时空约束验证

```python
class SpatioTemporalConstraints:
    def validate_association(self, track, new_observation):
        # 1. 速度约束 (max 2.5 m/s)
        required_speed = distance / dt
        if required_speed > self.max_speed:
            return ValidationResult(valid=False)
            
        # 2. 加速度约束 (max 3.0 m/s²)
        acceleration = |new_velocity - old_velocity| / dt
        
        # 3. 区域转换约束
        if not self._zones_connected(old_zone, new_zone):
            return ValidationResult(valid=False)
```

### 2.2 坐标投影系统

#### 基于标定的投影器

```python
class CalibrationProjector:
    def __init__(self, intrinsic, rvec, tvec, camera_height):
        self.K = np.array(intrinsic)  # 内参矩阵
        self.R, _ = cv2.Rodrigues(rvec)  # 旋转矩阵
        self.tvec = np.array(tvec)  # 平移向量
        
        # 计算地平面单应矩阵
        self.H = self._compute_ground_homography()
        
    def project_to_world(self, image_point):
        # 应用逆单应变换到地面平面
        H_inv = np.linalg.inv(self.H)
        world_pt = H_inv @ np.array([*image_point, 1.0])
        return world_pt[:2] / world_pt[2]
```

#### 单应矩阵投影器

```python
class HomographyProjector:
    def __init__(self, homography_matrix):
        self.H = np.array(homography_matrix)
        
    def project_to_world(self, image_point):
        pt = np.array([*image_point, 1.0])
        world_pt = self.H @ pt
        return world_pt[:2] / world_pt[2]
```

### 2.3 全局轨迹管理

#### 轨迹生命周期

```python
class GlobalTrack:
    def __init__(self, global_id):
        self.global_id = global_id
        self.history = []  # 历史位置
        self.active_cameras = {}  # 活跃摄像头观测
        self.creation_time = time.time()
        self.status = 'tentative'  # tentative -> active -> expired
        
    def update(self, fused_position):
        self.current_position = fused_position.position
        self.current_velocity = fused_position.velocity
        self.history.append(fused_position)
        
        # 限制历史长度 (10秒@30fps = 300点)
        if len(self.history) > 300:
            self.history = self.history[-300:]
```

#### 轨迹合并和分裂

```python
class GlobalTrackManager:
    def merge_tracks(self, track_id1, track_id2):
        # 检查合并条件
        if not self._can_merge_tracks(track1, track2):
            return None
            
        # 选择更长的轨迹作为主轨迹
        main_track = track1 if len(track1.history) >= len(track2.history) else track2
        
        # 合并历史数据
        main_track.merge_history(other_track.history)
        
    def split_track(self, track_id, split_time):
        # 创建新轨迹
        new_track = self.create_new_track()
        
        # 分割历史数据
        split_index = self._find_split_index(original_track.history, split_time)
        new_track.history = original_track.history[split_index:]
        original_track.history = original_track.history[:split_index]
```

## 三、配置系统

### 3.1 楼层布局配置 (configs/floor_layout.yaml)

```yaml
floor:
  dimensions:
    width: 30.6  # CITIC建筑实际尺寸
    height: 16.2
    
  map_image:
    file: "assets/citic_map_765x405_cps.png"
    pix_per_meter: 25
    
  zones:
    PF_corridor:
      name: "PF走廊"
      rect: [[0.00, 0.00], [1.80, 13.20]]
      type: "corridor"
    # ... 其他区域
    
  overlap_regions:
    hall_overlap:
      cameras: ["HallWide", "HallSeg"]
      area: [[24.0, 5.4], [27.3, 7.2]]
```

### 3.2 摄像头配置 (configs/cameras_enhanced.yaml)

```yaml
cameras:
  HallWide:
    url: "../citic-mtmc-dataset/capture1/HallWide.mp4"
    position: [29.93, 12.63, 3.0]  # 世界坐标位置
    
    calibration:
      intrinsic_matrix: [...]  # 3x3内参矩阵
      rvec: [...]  # 旋转向量
      tvec: [...]  # 平移向量
      
    visibility_polygon: [...]  # 可见区域多边形
    adjacent_cameras: ["HallSeg", "PC"]  # 相邻摄像头
    calibration_quality: 0.95  # 标定质量评分

fusion:
  max_position_error: 1.0
  max_speed: 2.5
  reid_threshold: 0.7
  observation_buffer_size: 2.0
```

## 四、消息格式

### 4.1 融合轨迹消息 (topic: fusion.global_tracks)

```json
{
  "timestamp": 1234567890.123,
  "global_tracks": [
    {
      "global_id": 101,
      "state": {
        "position": [25.4, 10.1],
        "velocity": [0.5, -0.2],
        "confidence": 0.95
      },
      "observations": {
        "HallWide": {
          "local_track_id": 5,
          "bbox": [100, 200, 150, 300],
          "world_position": [25.5, 10.2],
          "confidence": 0.92
        }
      },
      "fusion_info": {
        "method": "kalman_weighted",
        "position_variance": [0.1, 0.1],
        "observation_count": 2,
        "spatial_consistency": 0.98
      },
      "trajectory": {
        "points": [
          {"t": 1234567888.0, "pos": [25.0, 10.5], "v": [0.4, -0.2]}
        ],
        "prediction": {
          "next_position": [25.9, 9.9],
          "confidence": 0.8
        }
      },
      "attributes": {
        "zone": "hall_main",
        "activity": "walking"
      }
    }
  ]
}
```

## 五、性能指标

### 5.1 目标性能 (Apple M3 Pro)

- **融合延迟**: < 50ms (5路摄像头)
- **轨迹精度**: < 0.5m (重叠区域)
- **关联准确率**: > 95% (同一人跨镜头)
- **系统吞吐**: 30 FPS (单摄像头)
- **内存占用**: < 2GB (完整系统)

### 5.2 关键算法复杂度

- **空间关联**: O(n²) where n = 同时间观测数
- **卡尔曼滤波**: O(k) where k = 活跃轨迹数  
- **轨迹管理**: O(k log k) 定期清理
- **约束验证**: O(1) 每次关联

## 六、部署和监控

### 6.1 系统启动顺序

```bash
# 1. 启动ZMQ代理 (必须首先)
python -m mall_flow.comm.zmq_proxy

# 2. 启动数据采集
python -m mall_flow.ingest.cam_ingest

# 3. 启动检测和追踪
python -m mall_flow.detect.yolo

# 4. 启动融合服务 (新增)
python -m mall_flow.fusion.service

# 5. 启动API网关
python -m mall_flow.api.main

# 或使用统一启动脚本
python run_all.py
```

### 6.2 监控指标

**系统指标**:
- CPU使用率 < 80%
- 内存使用率 < 70%  
- ZMQ队列深度 < 100

**业务指标**:
- 观测接收率 (obs/sec)
- 融合成功率 (%)
- 活跃轨迹数量
- 平均融合延迟 (ms)

**错误指标**:
- 时空约束违反率
- 轨迹合并/分裂频率
- 投影误差分布

## 七、故障排除

### 7.1 常见问题

**融合服务无输出**:
```bash
# 检查ZMQ连接
debug_zmq.py

# 检查观测数据流
curl "http://127.0.0.1:8000/api/stats" | jq '.total_messages_received'

# 检查融合统计
curl "http://127.0.0.1:8000/api/fusion/stats"
```

**轨迹跳跃异常**:
- 检查摄像头标定质量
- 调整时空约束参数
- 验证重叠区域配置

**性能问题**:
- 监控融合延迟指标
- 调整观测缓冲大小
- 优化卡尔曼滤波参数

### 7.2 调试工具

- `debug_zmq.py`: ZMQ消息流监控
- `scripts/test_fusion.py`: 融合模块测试
- `scripts/benchmark_fusion.py`: 融合性能测试

## 八、开发路线图

### Phase 1: 基础融合 (已完成)
- ✅ 空间关联算法
- ✅ 位置融合和卡尔曼滤波
- ✅ 轨迹管理系统
- ✅ 配置系统扩展

### Phase 2: 高级功能 (开发中)
- 🔄 Re-ID外观融合
- 🔄 轨迹预测和平滑
- 🔄 前端可视化集成
- 🔄 性能优化

### Phase 3: 生产就绪 (计划中)
- ⏳ 集群部署支持
- ⏳ 实时监控面板
- ⏳ 自动故障恢复
- ⏳ 完整文档和测试

---

**最后更新**: 2024-12-22  
**版本**: v1.0.0  
**维护者**: Claude Code Team