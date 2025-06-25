# Mall Flow 调试工具

## 目录结构

```
debug/
├── README.md                    # 调试工具说明 (本文件)
├── logs/                        # 历史日志文件
│   ├── system_*.log            # 系统运行日志
│   ├── reid_*.log              # ReID模块调试日志
│   └── run_log*.txt            # 启动脚本日志
├── debug_*.py                   # 各种调试脚本
├── monitor_*.py                 # 系统监控脚本
└── 可视化输出文件               # 图片、矩阵等调试输出
    ├── *.png                   # 相似度矩阵、特征分布图
    ├── *.jpg                   # 测试图像、裁剪结果
    └── *.log                   # 详细调试日志
```

## 调试工具说明

### ZMQ通信调试
- **debug_zmq.py**: 监听所有ZMQ消息流，显示话题统计和消息内容
- **debug_zmq_messages.py**: 详细的ZMQ消息解析和验证
- **debug_zmq_simple.py**: 简化的ZMQ连接测试

### ReID模块调试
- **debug_reid_detailed.py**: ReID详细特征提取和相似度分析
- **debug_reid_frames.py**: ReID帧数据处理调试
- **debug_reid_crash.py**: ReID崩溃问题诊断

### 检测模块调试
- **debug_detection.py**: YOLO检测结果可视化
- **debug_detection_loop.py**: 检测循环性能分析

### 空间融合调试
- **debug_spatial_association.py**: 多摄像头空间关联算法调试

### 系统监控
- **monitor_frontend.py**: 前端状态监控
- **monitor_id_stability.py**: ID稳定性监控

## 使用方法

### ZMQ通信诊断
```bash
# 监听所有ZMQ消息 (最常用)
python debug/debug_zmq.py

# 详细消息解析
python debug/debug_zmq_messages.py
```

### ReID问题诊断
```bash
# 详细ReID分析
python debug/debug_reid_detailed.py

# ReID崩溃诊断
python debug/debug_reid_crash.py
```

### 检测问题诊断
```bash
# YOLO检测可视化
python debug/debug_detection.py

# 检测性能分析
python debug/debug_detection_loop.py
```

### 空间融合调试
```bash
# 空间关联算法调试
python debug/debug_spatial_association.py
```

## 常见调试场景

### 1. 模块间通信问题
**症状**: 某个模块接收不到数据或发送的数据未被处理
**工具**: `debug_zmq.py`
```bash
python debug/debug_zmq.py
# 观察消息流量统计，确认每个话题的发布和订阅情况
```

### 2. ReID模块崩溃
**症状**: ReID服务意外退出 (exit code -11 SIGSEGV)
**工具**: `debug_reid_crash.py`, `debug_reid_detailed.py`
```bash
python debug/debug_reid_crash.py
# 检查内存使用、特征提取异常等
```

### 3. 检测效果问题
**症状**: 检测框不准确或检测不到目标
**工具**: `debug_detection.py`
```bash
python debug/debug_detection.py
# 可视化检测结果，调整置信度阈值
```

### 4. 空间关联错误
**症状**: 多摄像头融合时同一人被识别为多个ID
**工具**: `debug_spatial_association.py`
```bash
python debug/debug_spatial_association.py
# 分析重叠区域的关联算法执行结果
```

### 5. 前端数据显示异常
**症状**: 前端地图无轨迹或视频无边界框
**工具**: `monitor_frontend.py`
```bash
python debug/monitor_frontend.py
# 监控API数据流和WebSocket连接状态
```

## 日志文件说明

### 系统日志 (logs/)
- **system_stability_test.log**: 最新系统稳定性测试日志
- **system_*.log**: 各种系统运行场景的日志
- **reid_*.log**: ReID模块专项调试日志

### 实时日志位置
- **主系统日志**: `logs/YYYY-MM-DD/mall_flow.log`
- **模块日志**: `logs/YYYY-MM-DD/` 按模块分类

## 可视化输出

调试工具会生成各种可视化文件帮助分析：

- **相似度矩阵** (`*_similarity_matrix.png`): ReID特征相似度分析
- **特征分布图** (`feature_distribution.png`): 特征向量分布统计
- **测试图像** (`test_persons_*.jpg`): 各种模型的ReID测试结果
- **裁剪结果** (`crop_*.jpg`): 边界框裁剪的人员图像

## 调试最佳实践

1. **系统状态检查**: 首先使用 `debug_zmq.py` 确认系统整体通信状态
2. **模块隔离**: 使用独立脚本测试单个模块功能
3. **日志分析**: 结合实时日志和调试输出进行问题定位
4. **可视化验证**: 利用图像输出验证算法正确性
5. **性能监控**: 使用监控脚本跟踪系统长期稳定性