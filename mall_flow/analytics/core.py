"""数据分析核心模块"""

import asyncio
import time
import threading
from typing import List, Dict, Optional, Tuple, Any, Set
import numpy as np
import pandas as pd
import cv2
import zmq
import msgpack
import duckdb
from dataclasses import dataclass
from collections import defaultdict, deque
from scipy.stats import gaussian_kde
from sklearn.cluster import DBSCAN
import io
import base64

from ..utils import get_logger, config_manager, Timer, MetricsLogger
from ..calib.project import WorldPosition


@dataclass
class TrajectorySegment:
    """轨迹段"""
    global_id: int
    start_time: float
    end_time: float
    duration: float
    start_pos: Tuple[float, float]
    end_pos: Tuple[float, float]
    distance: float
    velocity: float
    cameras: List[str]
    waypoints: List[Tuple[float, float, float]]  # (x, y, timestamp)


@dataclass
class ResidenceEvent:
    """驻留事件"""
    global_id: int
    location: Tuple[float, float]
    start_time: float
    end_time: float
    duration: float
    area: str  # 区域名称
    cameras: List[str]


@dataclass
class FlowMetrics:
    """人流指标"""
    timestamp: float
    total_people: int
    active_tracks: int
    avg_velocity: float
    density_hotspots: List[Tuple[float, float, float]]  # (x, y, density)
    flow_directions: Dict[str, int]  # 方向 -> 人数
    residence_events: List[ResidenceEvent]
    cross_camera_tracks: int


class HeatmapGenerator:
    """热图生成器"""
    
    def __init__(
        self,
        floor_width: float = 60.0,
        floor_height: float = 40.0,
        resolution: float = 0.5,  # 米/像素
        kde_bandwidth: float = 2.0
    ):
        self.floor_width = floor_width
        self.floor_height = floor_height
        self.resolution = resolution
        self.kde_bandwidth = kde_bandwidth
        
        self.logger = get_logger("heatmap_generator")
        
        # 热图网格
        self.grid_width = int(floor_width / resolution)
        self.grid_height = int(floor_height / resolution)
        
        # 位置历史（滑动窗口）
        self.position_history: deque = deque(maxlen=1000)
        self.time_window = 300.0  # 5分钟窗口
        
        # 区域定义
        self.areas = self._load_areas()
    
    def _load_areas(self) -> Dict[str, Dict[str, Any]]:
        """加载区域定义"""
        try:
            floor_layout = config_manager.get_floor_layout()
            if floor_layout and "areas" in floor_layout:
                return floor_layout["areas"]
        except:
            pass
        
        # 默认区域
        return {
            "entrance": {
                "bounds": [[25, 0], [35, 10]],
                "type": "entrance"
            },
            "main_aisle": {
                "bounds": [[20, 10], [40, 30]],
                "type": "walkway"
            },
            "exit": {
                "bounds": [[25, 30], [35, 40]],
                "type": "exit"
            }
        }
    
    def add_position(self, position: WorldPosition) -> None:
        """添加位置点"""
        current_time = time.time()
        self.position_history.append({
            "x": position.x,
            "y": position.y,
            "timestamp": position.timestamp,
            "global_id": position.global_id,
            "camera_id": position.camera_id
        })
        
        # 清理过期数据
        cutoff_time = current_time - self.time_window
        while (self.position_history and 
               self.position_history[0]["timestamp"] < cutoff_time):
            self.position_history.popleft()
    
    def generate_density_heatmap(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        """生成密度热图"""
        if len(self.position_history) < 2:
            empty_map = np.zeros((self.grid_height, self.grid_width))
            return empty_map, {"total_points": 0, "max_density": 0.0}
        
        try:
            # 提取坐标
            positions = [(p["x"], p["y"]) for p in self.position_history]
            positions = np.array(positions)
            
            # 过滤有效坐标
            valid_mask = (
                (positions[:, 0] >= 0) & (positions[:, 0] <= self.floor_width) &
                (positions[:, 1] >= 0) & (positions[:, 1] <= self.floor_height)
            )
            valid_positions = positions[valid_mask]
            
            if len(valid_positions) < 2:
                empty_map = np.zeros((self.grid_height, self.grid_width))
                return empty_map, {"total_points": 0, "max_density": 0.0}
            
            # 创建网格
            x_grid = np.linspace(0, self.floor_width, self.grid_width)
            y_grid = np.linspace(0, self.floor_height, self.grid_height)
            xx, yy = np.meshgrid(x_grid, y_grid)
            grid_points = np.c_[xx.ravel(), yy.ravel()]
            
            # KDE计算
            kde = gaussian_kde(valid_positions.T, bw_method=self.kde_bandwidth)
            density = kde(grid_points.T)
            density_map = density.reshape(xx.shape)
            
            # 归一化
            if density_map.max() > 0:
                density_map = density_map / density_map.max()
            
            stats = {
                "total_points": len(valid_positions),
                "max_density": float(density_map.max()),
                "mean_density": float(density_map.mean())
            }
            
            return density_map, stats
            
        except Exception as e:
            self.logger.error(f"热图生成失败: {e}")
            empty_map = np.zeros((self.grid_height, self.grid_width))
            return empty_map, {"total_points": 0, "max_density": 0.0}
    
    def generate_residence_heatmap(self, min_duration: float = 5.0) -> np.ndarray:
        """生成驻留热图"""
        residence_map = np.zeros((self.grid_height, self.grid_width))
        
        # 按global_id分组
        tracks = defaultdict(list)
        for pos in self.position_history:
            if pos["global_id"]:
                tracks[pos["global_id"]].append(pos)
        
        for global_id, positions in tracks.items():
            if len(positions) < 2:
                continue
            
            # 计算驻留时间
            positions.sort(key=lambda x: x["timestamp"])
            duration = positions[-1]["timestamp"] - positions[0]["timestamp"]
            
            if duration >= min_duration:
                # 计算平均位置
                avg_x = np.mean([p["x"] for p in positions])
                avg_y = np.mean([p["y"] for p in positions])
                
                # 映射到网格
                grid_x = int(avg_x / self.resolution)
                grid_y = int(avg_y / self.resolution)
                
                if (0 <= grid_x < self.grid_width and 
                    0 <= grid_y < self.grid_height):
                    residence_map[grid_y, grid_x] += duration
        
        # 归一化
        if residence_map.max() > 0:
            residence_map = residence_map / residence_map.max()
        
        return residence_map
    
    def find_hotspots(self, density_map: np.ndarray, threshold: float = 0.7) -> List[Tuple[float, float, float]]:
        """查找热点区域"""
        hotspots = []
        
        # 查找高密度区域
        high_density = density_map > threshold
        
        # 连通组件分析
        num_labels, labels = cv2.connectedComponents(high_density.astype(np.uint8))
        
        for label in range(1, num_labels):
            mask = (labels == label)
            if np.sum(mask) < 4:  # 忽略太小的区域
                continue
            
            # 计算质心
            coords = np.where(mask)
            center_y = np.mean(coords[0]) * self.resolution
            center_x = np.mean(coords[1]) * self.resolution
            
            # 计算平均密度
            avg_density = np.mean(density_map[mask])
            
            hotspots.append((center_x, center_y, avg_density))
        
        return hotspots
    
    def encode_heatmap_image(self, heatmap: np.ndarray, colormap: int = cv2.COLORMAP_JET) -> str:
        """将热图编码为base64图像"""
        try:
            # 转换为8位图像
            heatmap_8bit = (heatmap * 255).astype(np.uint8)
            
            # 应用颜色映射
            colored_heatmap = cv2.applyColorMap(heatmap_8bit, colormap)
            
            # 编码为PNG
            _, buffer = cv2.imencode('.png', colored_heatmap)
            
            # 转换为base64
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            
            return img_base64
            
        except Exception as e:
            self.logger.error(f"热图编码失败: {e}")
            return ""


class TrajectoryAnalyzer:
    """轨迹分析器"""
    
    def __init__(self, min_segment_duration: float = 2.0):
        self.min_segment_duration = min_segment_duration
        self.logger = get_logger("trajectory_analyzer")
        
        # 轨迹数据
        self.active_trajectories: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        self.completed_segments: List[TrajectorySegment] = []
        
        # 分析参数
        self.residence_threshold = 3.0  # 3秒驻留阈值
        self.velocity_threshold = 0.5   # 0.5 m/s速度阈值
    
    def add_position(self, position: WorldPosition) -> None:
        """添加位置数据"""
        if not position.global_id:
            return
        
        pos_data = {
            "x": position.x,
            "y": position.y,
            "timestamp": position.timestamp,
            "camera_id": position.camera_id,
            "confidence": position.confidence
        }
        
        self.active_trajectories[position.global_id].append(pos_data)
        
        # 限制轨迹长度
        if len(self.active_trajectories[position.global_id]) > 1000:
            self.active_trajectories[position.global_id] = \
                self.active_trajectories[position.global_id][-500:]
    
    def analyze_trajectory(self, global_id: int) -> Optional[TrajectorySegment]:
        """分析单个轨迹"""
        if global_id not in self.active_trajectories:
            return None
        
        positions = self.active_trajectories[global_id]
        if len(positions) < 2:
            return None
        
        try:
            # 排序并过滤
            positions.sort(key=lambda x: x["timestamp"])
            
            # 计算基本统计
            start_time = positions[0]["timestamp"]
            end_time = positions[-1]["timestamp"]
            duration = end_time - start_time
            
            if duration < self.min_segment_duration:
                return None
            
            start_pos = (positions[0]["x"], positions[0]["y"])
            end_pos = (positions[-1]["x"], positions[-1]["y"])
            
            # 计算总距离
            total_distance = 0.0
            for i in range(1, len(positions)):
                dx = positions[i]["x"] - positions[i-1]["x"]
                dy = positions[i]["y"] - positions[i-1]["y"]
                total_distance += np.sqrt(dx*dx + dy*dy)
            
            # 计算平均速度
            avg_velocity = total_distance / duration if duration > 0 else 0.0
            
            # 提取摄像头列表
            cameras = list(set(p["camera_id"] for p in positions))
            
            # 创建航点
            waypoints = [(p["x"], p["y"], p["timestamp"]) for p in positions[::10]]  # 采样
            
            segment = TrajectorySegment(
                global_id=global_id,
                start_time=start_time,
                end_time=end_time,
                duration=duration,
                start_pos=start_pos,
                end_pos=end_pos,
                distance=total_distance,
                velocity=avg_velocity,
                cameras=cameras,
                waypoints=waypoints
            )
            
            return segment
            
        except Exception as e:
            self.logger.error(f"轨迹分析失败: {e}")
            return None
    
    def find_residence_events(self, global_id: int) -> List[ResidenceEvent]:
        """查找驻留事件"""
        if global_id not in self.active_trajectories:
            return []
        
        positions = self.active_trajectories[global_id]
        if len(positions) < 10:
            return []
        
        events = []
        
        try:
            # 聚类分析找驻留点
            coords = np.array([(p["x"], p["y"]) for p in positions])
            times = np.array([p["timestamp"] for p in positions])
            
            # DBSCAN聚类
            clustering = DBSCAN(eps=2.0, min_samples=5).fit(coords)
            
            for cluster_id in set(clustering.labels_):
                if cluster_id == -1:  # 噪声点
                    continue
                
                cluster_mask = clustering.labels_ == cluster_id
                cluster_times = times[cluster_mask]
                cluster_coords = coords[cluster_mask]
                
                # 计算驻留时间
                start_time = cluster_times.min()
                end_time = cluster_times.max()
                duration = end_time - start_time
                
                if duration >= self.residence_threshold:
                    # 计算中心位置
                    center_x = cluster_coords[:, 0].mean()
                    center_y = cluster_coords[:, 1].mean()
                    
                    # 确定区域
                    area = self._identify_area((center_x, center_y))
                    
                    # 获取相关摄像头
                    cluster_positions = [positions[i] for i in range(len(positions)) 
                                       if cluster_mask[i]]
                    cameras = list(set(p["camera_id"] for p in cluster_positions))
                    
                    event = ResidenceEvent(
                        global_id=global_id,
                        location=(center_x, center_y),
                        start_time=start_time,
                        end_time=end_time,
                        duration=duration,
                        area=area,
                        cameras=cameras
                    )
                    events.append(event)
            
            return events
            
        except Exception as e:
            self.logger.error(f"驻留事件分析失败: {e}")
            return []
    
    def _identify_area(self, position: Tuple[float, float]) -> str:
        """识别位置所属区域"""
        x, y = position
        
        # 简单区域判断
        if y < 10:
            return "entrance"
        elif y > 30:
            return "exit"
        elif x < 20:
            return "west_area"
        elif x > 40:
            return "east_area"
        else:
            return "central_area"
    
    def cleanup_old_trajectories(self, max_age: float = 300.0) -> None:
        """清理过期轨迹"""
        current_time = time.time()
        expired_ids = []
        
        for global_id, positions in self.active_trajectories.items():
            if positions:
                last_time = positions[-1]["timestamp"]
                if current_time - last_time > max_age:
                    # 分析完成的轨迹
                    segment = self.analyze_trajectory(global_id)
                    if segment:
                        self.completed_segments.append(segment)
                    
                    expired_ids.append(global_id)
        
        for global_id in expired_ids:
            del self.active_trajectories[global_id]
        
        # 限制已完成轨迹数量
        if len(self.completed_segments) > 1000:
            self.completed_segments = self.completed_segments[-500:]


class AnalyticsEngine:
    """分析引擎"""
    
    def __init__(self, zmq_uri: str = "ipc:///tmp/mall.zmq", db_path: str = "./data/mall.duckdb"):
        self.zmq_uri = zmq_uri
        self.db_path = db_path
        self.logger = get_logger("analytics_engine")
        self.metrics_logger = MetricsLogger("analytics_engine")
        
        # 分析组件
        self.heatmap_generator = HeatmapGenerator()
        self.trajectory_analyzer = TrajectoryAnalyzer()
        
        # 数据库连接
        self.db_conn: Optional[duckdb.DuckDBPyConnection] = None
        
        # ZMQ
        self.zmq_context = zmq.Context()
        self.zmq_subscriber = self.zmq_context.socket(zmq.SUB)
        self.zmq_publisher = self.zmq_context.socket(zmq.PUB)
        
        # 运行控制
        self.running = False
        self.processing_thread: Optional[threading.Thread] = None
        self.analytics_thread: Optional[threading.Thread] = None
        
        # 统计
        self.total_positions_processed = 0
        self.active_global_ids: Set[int] = set()
    
    def start(self) -> None:
        """启动分析引擎"""
        self.logger.info("启动分析引擎")
        
        # 初始化数据库
        self._setup_database()
        
        # 连接ZMQ
        coord_uri = self.zmq_uri.replace("mall.zmq", "coordinates.zmq")
        self.zmq_subscriber.connect(coord_uri)
        self.zmq_subscriber.setsockopt(zmq.SUBSCRIBE, b"coordinates.")
        
        # 绑定发布器
        analytics_uri = self.zmq_uri.replace("mall.zmq", "analytics.zmq")
        self.zmq_publisher.bind(analytics_uri)
        
        # 启动处理线程
        self.running = True
        
        self.processing_thread = threading.Thread(
            target=self._processing_loop,
            daemon=True
        )
        self.processing_thread.start()
        
        self.analytics_thread = threading.Thread(
            target=self._analytics_loop,
            daemon=True
        )
        self.analytics_thread.start()
        
        self.logger.info("分析引擎已启动")
    
    def stop(self) -> None:
        """停止分析引擎"""
        self.logger.info("停止分析引擎")
        
        self.running = False
        
        # 等待线程结束
        if self.processing_thread:
            self.processing_thread.join(timeout=5.0)
        if self.analytics_thread:
            self.analytics_thread.join(timeout=5.0)
        
        # 关闭数据库
        if self.db_conn:
            self.db_conn.close()
        
        # 关闭ZMQ
        self.zmq_subscriber.close()
        self.zmq_publisher.close()
        self.zmq_context.term()
        
        self.logger.info("分析引擎已停止")
    
    def _setup_database(self) -> None:
        """设置数据库"""
        try:
            # 确保数据目录存在
            import os
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            
            # 连接数据库
            self.db_conn = duckdb.connect(self.db_path)
            
            # 创建表
            self.db_conn.execute("""
                CREATE TABLE IF NOT EXISTS positions (
                    global_id INTEGER,
                    x REAL,
                    y REAL,
                    camera_id VARCHAR,
                    timestamp REAL,
                    confidence REAL,
                    date DATE,
                    hour INTEGER
                )
            """)
            
            self.db_conn.execute("""
                CREATE TABLE IF NOT EXISTS trajectory_segments (
                    global_id INTEGER,
                    start_time REAL,
                    end_time REAL,
                    duration REAL,
                    distance REAL,
                    velocity REAL,
                    cameras VARCHAR,
                    date DATE
                )
            """)
            
            self.db_conn.execute("""
                CREATE TABLE IF NOT EXISTS residence_events (
                    global_id INTEGER,
                    location_x REAL,
                    location_y REAL,
                    start_time REAL,
                    end_time REAL,
                    duration REAL,
                    area VARCHAR,
                    cameras VARCHAR,
                    date DATE
                )
            """)
            
            self.logger.info("数据库设置完成")
            
        except Exception as e:
            self.logger.error(f"数据库设置失败: {e}")
    
    def _processing_loop(self) -> None:
        """数据处理循环"""
        while self.running:
            try:
                # 接收坐标数据
                if self.zmq_subscriber.poll(timeout=1000):
                    topic, data = self.zmq_subscriber.recv_multipart(zmq.NOBLOCK)
                    
                    coord_data = msgpack.unpackb(data)
                    
                    # 处理位置数据
                    for pos_dict in coord_data["positions"]:
                        position = WorldPosition(
                            x=pos_dict["x"],
                            y=pos_dict["y"],
                            camera_id=pos_dict["camera_id"],
                            timestamp=pos_dict["timestamp"],
                            confidence=pos_dict["confidence"],
                            global_id=pos_dict["global_id"]
                        )
                        
                        self._process_position(position)
                    
            except zmq.Again:
                continue
            except Exception as e:
                self.logger.error(f"数据处理异常: {e}")
                time.sleep(0.1)
    
    def _process_position(self, position: WorldPosition) -> None:
        """处理单个位置"""
        try:
            # 添加到分析组件
            self.heatmap_generator.add_position(position)
            self.trajectory_analyzer.add_position(position)
            
            # 更新活跃ID集合
            if position.global_id:
                self.active_global_ids.add(position.global_id)
            
            # 存储到数据库
            if self.db_conn and position.global_id:
                from datetime import datetime
                dt = datetime.fromtimestamp(position.timestamp)
                
                self.db_conn.execute("""
                    INSERT INTO positions 
                    (global_id, x, y, camera_id, timestamp, confidence, date, hour)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, [
                    position.global_id,
                    position.x,
                    position.y,
                    position.camera_id,
                    position.timestamp,
                    position.confidence,
                    dt.date(),
                    dt.hour
                ])
            
            self.total_positions_processed += 1
            
        except Exception as e:
            self.logger.error(f"位置处理失败: {e}")
    
    def _analytics_loop(self) -> None:
        """分析循环"""
        while self.running:
            try:
                time.sleep(5.0)  # 每5秒分析一次
                
                # 生成热图
                density_map, density_stats = self.heatmap_generator.generate_density_heatmap()
                residence_map = self.heatmap_generator.generate_residence_heatmap()
                
                # 查找热点
                hotspots = self.heatmap_generator.find_hotspots(density_map)
                
                # 分析轨迹
                self.trajectory_analyzer.cleanup_old_trajectories()
                
                # 计算流量指标
                flow_metrics = self._calculate_flow_metrics(density_stats, hotspots)
                
                # 发布分析结果
                self._publish_analytics(flow_metrics, density_map, residence_map)
                
            except Exception as e:
                self.logger.error(f"分析循环异常: {e}")
    
    def _calculate_flow_metrics(self, density_stats: Dict[str, Any], hotspots: List[Tuple[float, float, float]]) -> FlowMetrics:
        """计算流量指标"""
        current_time = time.time()
        
        # 计算活跃轨迹数
        active_tracks = len([gid for gid in self.active_global_ids 
                           if gid in self.trajectory_analyzer.active_trajectories])
        
        # 计算平均速度
        velocities = []
        for positions in self.trajectory_analyzer.active_trajectories.values():
            if len(positions) >= 2:
                segment = self.trajectory_analyzer.analyze_trajectory(
                    positions[0].get("global_id", 0)
                )
                if segment:
                    velocities.append(segment.velocity)
        
        avg_velocity = np.mean(velocities) if velocities else 0.0
        
        # 计算流向
        flow_directions = {"north": 0, "south": 0, "east": 0, "west": 0}
        
        # 查找驻留事件
        residence_events = []
        for global_id in list(self.active_global_ids)[:10]:  # 限制检查数量
            events = self.trajectory_analyzer.find_residence_events(global_id)
            residence_events.extend(events)
        
        # 跨摄像头轨迹计数
        cross_camera_tracks = 0
        for positions in self.trajectory_analyzer.active_trajectories.values():
            cameras = set(p["camera_id"] for p in positions)
            if len(cameras) > 1:
                cross_camera_tracks += 1
        
        return FlowMetrics(
            timestamp=current_time,
            total_people=density_stats.get("total_points", 0),
            active_tracks=active_tracks,
            avg_velocity=avg_velocity,
            density_hotspots=hotspots,
            flow_directions=flow_directions,
            residence_events=residence_events,
            cross_camera_tracks=cross_camera_tracks
        )
    
    def _publish_analytics(self, metrics: FlowMetrics, density_map: np.ndarray, residence_map: np.ndarray) -> None:
        """发布分析结果"""
        try:
            # 编码热图
            density_image = self.heatmap_generator.encode_heatmap_image(density_map)
            residence_image = self.heatmap_generator.encode_heatmap_image(residence_map, cv2.COLORMAP_HOT)
            
            data = {
                "timestamp": metrics.timestamp,
                "metrics": {
                    "total_people": metrics.total_people,
                    "active_tracks": metrics.active_tracks,
                    "avg_velocity": metrics.avg_velocity,
                    "cross_camera_tracks": metrics.cross_camera_tracks
                },
                "hotspots": [
                    {"x": x, "y": y, "density": density}
                    for x, y, density in metrics.density_hotspots
                ],
                "flow_directions": metrics.flow_directions,
                "residence_events": [
                    {
                        "global_id": event.global_id,
                        "location": {"x": event.location[0], "y": event.location[1]},
                        "duration": event.duration,
                        "area": event.area
                    }
                    for event in metrics.residence_events[:10]  # 限制数量
                ],
                "heatmaps": {
                    "density": density_image,
                    "residence": residence_image
                }
            }
            
            packed_data = msgpack.packb(data)
            
            topic = b"analytics.results"
            self.zmq_publisher.send_multipart([topic, packed_data], zmq.NOBLOCK)
            
        except zmq.Again:
            self.logger.warning("分析结果发送队列满")
        except Exception as e:
            self.logger.error(f"发布分析结果失败: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "total_positions_processed": self.total_positions_processed,
            "active_global_ids": len(self.active_global_ids),
            "active_trajectories": len(self.trajectory_analyzer.active_trajectories),
            "completed_segments": len(self.trajectory_analyzer.completed_segments),
            "heatmap_points": len(self.heatmap_generator.position_history)
        }


async def main() -> None:
    """主函数"""
    from ..utils import setup_logging
    
    # 设置日志
    env_config = config_manager.env_config
    setup_logging(env_config["log_level"])
    
    # 创建分析引擎
    engine = AnalyticsEngine(
        zmq_uri=env_config["zmq_uri"],
        db_path=env_config["duckdb_path"]
    )
    
    try:
        engine.start()
        
        # 保持运行
        while True:
            await asyncio.sleep(30.0)
            
            # 定期打印统计
            stats = engine.get_stats()
            engine.logger.info(f"分析引擎统计: {stats}")
            
    except KeyboardInterrupt:
        print("\n收到停止信号")
    finally:
        engine.stop()


if __name__ == "__main__":
    asyncio.run(main())
