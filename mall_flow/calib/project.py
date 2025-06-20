"""单应矩阵投影模块"""

import json
import asyncio
import time
import threading
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import cv2
import zmq
import msgpack
from dataclasses import dataclass
from pathlib import Path

from ..utils import get_logger, config_manager, Timer, MetricsLogger


@dataclass
class WorldPosition:
    """世界坐标位置"""
    x: float  # 楼层平面X坐标（米）
    y: float  # 楼层平面Y坐标（米）
    camera_id: str
    timestamp: float
    confidence: float
    global_id: Optional[int] = None


class HomographyProjector:
    """单应矩阵投影器"""
    
    def __init__(self, camera_id: str, homography_file: str):
        self.camera_id = camera_id
        self.homography_file = homography_file
        self.logger = get_logger(f"projector.{camera_id}")
        
        # 单应矩阵
        self.homography_matrix: Optional[np.ndarray] = None
        self.inverse_homography: Optional[np.ndarray] = None
        
        # 摄像头参数
        self.image_size = (1280, 720)  # 默认图像尺寸
        self.roi_bounds: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
        
        # 加载配置
        self._load_configuration()
    
    def _load_configuration(self) -> None:
        """加载配置"""
        try:
            # 加载摄像头配置
            camera_config = config_manager.get_camera_config(self.camera_id)
            
            # 获取ROI
            if "roi" in camera_config:
                roi_data = camera_config["roi"]
                self.roi_bounds = (tuple(roi_data[0]), tuple(roi_data[1]))
            
            # 加载单应矩阵
            self._load_homography()
            
        except Exception as e:
            self.logger.error(f"配置加载失败: {e}")
    
    def _load_homography(self) -> None:
        """加载单应矩阵"""
        try:
            homography_path = Path(self.homography_file)
            
            if not homography_path.exists():
                # 如果没有标定文件，创建一个默认的单位矩阵
                self.logger.warning(f"未找到单应矩阵文件: {self.homography_file}，使用默认矩阵")
                self._create_default_homography()
                return
            
            with open(homography_path, "r") as f:
                data = json.load(f)
            
            # 从JSON数据构建矩阵
            if "homography_matrix" in data:
                matrix_data = data["homography_matrix"]
                self.homography_matrix = np.array(matrix_data, dtype=np.float64)
            else:
                # 从控制点计算单应矩阵
                if "control_points" in data:
                    self._compute_from_control_points(data["control_points"])
                else:
                    raise ValueError("单应矩阵文件格式错误")
            
            # 计算逆矩阵
            self.inverse_homography = np.linalg.inv(self.homography_matrix)
            
            self.logger.info(f"单应矩阵加载成功: {self.homography_file}")
            
        except Exception as e:
            self.logger.error(f"单应矩阵加载失败: {e}")
            self._create_default_homography()
    
    def _create_default_homography(self) -> None:
        """创建默认单应矩阵"""
        # 创建一个简单的缩放和平移矩阵
        # 假设图像中心对应楼层坐标(30, 20)，缩放比例为0.1米/像素
        scale = 0.1  # 米/像素
        center_x, center_y = self.image_size[0] / 2, self.image_size[1] / 2
        world_center_x, world_center_y = 30.0, 20.0  # 楼层中心
        
        # 构建变换矩阵：从图像坐标到世界坐标
        self.homography_matrix = np.array([
            [scale, 0, world_center_x - scale * center_x],
            [0, scale, world_center_y - scale * center_y],
            [0, 0, 1]
        ], dtype=np.float64)
        
        self.inverse_homography = np.linalg.inv(self.homography_matrix)
        
        self.logger.info("使用默认单应矩阵")
    
    def _compute_from_control_points(self, control_points: Dict[str, Any]) -> None:
        """从控制点计算单应矩阵"""
        image_points = np.array(control_points["image_points"], dtype=np.float32)
        world_points = np.array(control_points["world_points"], dtype=np.float32)
        
        if len(image_points) < 4 or len(world_points) < 4:
            raise ValueError("至少需要4个控制点")
        
        # 计算单应矩阵
        self.homography_matrix, _ = cv2.findHomography(
            image_points, world_points, cv2.RANSAC
        )
        
        if self.homography_matrix is None:
            raise ValueError("无法计算单应矩阵")
    
    def image_to_world(self, image_point: Tuple[float, float]) -> Tuple[float, float]:
        """图像坐标转世界坐标"""
        if self.homography_matrix is None:
            return (0.0, 0.0)
        
        try:
            # 应用ROI偏移
            x, y = image_point
            if self.roi_bounds:
                x += self.roi_bounds[0][0]
                y += self.roi_bounds[0][1]
            
            # 转换为齐次坐标
            point = np.array([x, y, 1.0], dtype=np.float64)
            
            # 应用单应矩阵
            world_point = self.homography_matrix @ point
            
            # 转换为笛卡尔坐标
            if abs(world_point[2]) < 1e-8:
                return (0.0, 0.0)
            
            world_x = world_point[0] / world_point[2]
            world_y = world_point[1] / world_point[2]
            
            return (float(world_x), float(world_y))
            
        except Exception as e:
            self.logger.error(f"坐标转换失败: {e}")
            return (0.0, 0.0)
    
    def world_to_image(self, world_point: Tuple[float, float]) -> Tuple[float, float]:
        """世界坐标转图像坐标"""
        if self.inverse_homography is None:
            return (0.0, 0.0)
        
        try:
            # 转换为齐次坐标
            point = np.array([world_point[0], world_point[1], 1.0], dtype=np.float64)
            
            # 应用逆单应矩阵
            image_point = self.inverse_homography @ point
            
            # 转换为笛卡尔坐标
            if abs(image_point[2]) < 1e-8:
                return (0.0, 0.0)
            
            image_x = image_point[0] / image_point[2]
            image_y = image_point[1] / image_point[2]
            
            # 应用ROI偏移
            if self.roi_bounds:
                image_x -= self.roi_bounds[0][0]
                image_y -= self.roi_bounds[0][1]
            
            return (float(image_x), float(image_y))
            
        except Exception as e:
            self.logger.error(f"逆坐标转换失败: {e}")
            return (0.0, 0.0)
    
    def project_bbox_center(self, bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
        """投影边界框中心到世界坐标"""
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        return self.image_to_world((center_x, center_y))
    
    def project_bbox_bottom(self, bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
        """投影边界框底部中心到世界坐标（更接近人的脚部位置）"""
        x1, y1, x2, y2 = bbox
        bottom_center_x = (x1 + x2) / 2
        bottom_center_y = y2  # 边界框底部
        return self.image_to_world((bottom_center_x, bottom_center_y))
    
    def is_valid_world_point(self, world_point: Tuple[float, float]) -> bool:
        """检查世界坐标点是否有效"""
        x, y = world_point
        
        # 检查是否在楼层范围内
        floor_layout = config_manager.get_floor_layout()
        if floor_layout:
            width = floor_layout.get("width", 60.0)
            height = floor_layout.get("height", 40.0)
            
            return 0 <= x <= width and 0 <= y <= height
        
        # 默认范围检查
        return -100 <= x <= 100 and -100 <= y <= 100


class CoordinateTransformer:
    """多摄像头坐标变换器"""
    
    def __init__(self, zmq_uri: str = "ipc:///tmp/mall.zmq"):
        self.zmq_uri = zmq_uri
        self.logger = get_logger("coordinate_transformer")
        self.metrics_logger = MetricsLogger("coordinate_transformer")
        
        # 投影器管理
        self.projectors: Dict[str, HomographyProjector] = {}
        
        # ZMQ
        self.zmq_context = zmq.Context()
        self.zmq_subscriber = self.zmq_context.socket(zmq.SUB)
        self.zmq_publisher = self.zmq_context.socket(zmq.PUB)
        
        # 运行控制
        self.running = False
        self.processing_thread: Optional[threading.Thread] = None
        
        # 统计
        self.total_projections = 0
        self.valid_projections = 0
    
    def start(self) -> None:
        """启动坐标变换器"""
        self.logger.info("启动坐标变换器")
        
        # 初始化投影器
        self._setup_projectors()
        
        # 连接ZMQ - 直接订阅跟踪数据
        self.zmq_subscriber.connect(self.zmq_uri)
        self.zmq_subscriber.setsockopt(zmq.SUBSCRIBE, b"tracks.")
        
        # 绑定发布器
        coord_uri = self.zmq_uri.replace("mall.zmq", "coordinates.zmq")
        self.zmq_publisher.bind(coord_uri)
        
        # 启动处理线程
        self.running = True
        self.processing_thread = threading.Thread(
            target=self._processing_loop,
            daemon=True
        )
        self.processing_thread.start()
        
        self.logger.info("坐标变换器已启动")
    
    def stop(self) -> None:
        """停止坐标变换器"""
        self.logger.info("停止坐标变换器")
        
        self.running = False
        
        if self.processing_thread:
            self.processing_thread.join(timeout=5.0)
        
        # 关闭ZMQ
        self.zmq_subscriber.close()
        self.zmq_publisher.close()
        self.zmq_context.term()
        
        self.logger.info("坐标变换器已停止")
    
    def _setup_projectors(self) -> None:
        """设置投影器"""
        try:
            camera_list = config_manager.get_camera_list()
            
            for camera_id in camera_list:
                camera_config = config_manager.get_camera_config(camera_id)
                homography_file = camera_config.get("homography", "")
                
                if homography_file:
                    projector = HomographyProjector(camera_id, homography_file)
                    self.projectors[camera_id] = projector
                    self.logger.info(f"为摄像头 {camera_id} 创建投影器")
                else:
                    self.logger.warning(f"摄像头 {camera_id} 没有配置单应矩阵文件")
                    
        except Exception as e:
            self.logger.error(f"投影器设置失败: {e}")
    
    def _processing_loop(self) -> None:
        """处理循环"""
        while self.running:
            try:
                # 接收跟踪数据
                if self.zmq_subscriber.poll(timeout=1000):
                    topic, data = self.zmq_subscriber.recv_multipart(zmq.NOBLOCK)
                    
                    topic_str = topic.decode()
                    if not topic_str.startswith("tracks."):
                        continue
                        
                    camera_id = topic_str.split(".", 1)[1]
                    
                    track_data = msgpack.unpackb(data)
                    
                    if camera_id not in self.projectors:
                        continue
                    
                    # 转换坐标 - 使用tracking的轨迹数据
                    tracks = track_data.get("tracks", [])
                    if tracks:
                        world_positions = self._transform_tracks(camera_id, tracks)
                        
                        # 发布世界坐标
                        self._publish_world_positions(camera_id, world_positions)
                    
            except zmq.Again:
                continue
            except Exception as e:
                self.logger.error(f"坐标变换异常: {e}")
                time.sleep(0.1)
    
    def _transform_tracks(
        self, 
        camera_id: str, 
        tracks: List[Dict[str, Any]]
    ) -> List[WorldPosition]:
        """变换轨迹坐标"""
        projector = self.projectors[camera_id]
        world_positions = []
        
        for track_dict in tracks:
            try:
                bbox = tuple(track_dict["bbox"])
                track_id = track_dict.get("track_id", 0)  # 使用本地轨迹ID
                confidence = track_dict["confidence"]
                timestamp = track_dict["timestamp"]
                
                # 投影到世界坐标（使用边界框底部中心）
                world_x, world_y = projector.project_bbox_bottom(bbox)
                
                self.total_projections += 1
                
                # 验证坐标有效性
                if projector.is_valid_world_point((world_x, world_y)):
                    world_position = WorldPosition(
                        x=world_x,
                        y=world_y,
                        camera_id=camera_id,
                        timestamp=timestamp,
                        confidence=confidence,
                        global_id=track_id  # 使用local track_id作为全局ID
                    )
                    world_positions.append(world_position)
                    self.valid_projections += 1
                else:
                    self.logger.debug(f"无效世界坐标: ({world_x:.2f}, {world_y:.2f})")
                    
            except Exception as e:
                self.logger.error(f"轨迹坐标变换失败: {e}")
        
        return world_positions
    
    def _publish_world_positions(
        self, 
        camera_id: str, 
        world_positions: List[WorldPosition]
    ) -> None:
        """发布世界坐标位置"""
        try:
            data = {
                "camera_id": camera_id,
                "timestamp": time.time(),
                "positions": [
                    {
                        "x": pos.x,
                        "y": pos.y,
                        "camera_id": pos.camera_id,
                        "timestamp": pos.timestamp,
                        "confidence": pos.confidence,
                        "global_id": pos.global_id
                    }
                    for pos in world_positions
                ]
            }
            
            packed_data = msgpack.packb(data)
            
            topic = f"coordinates.{camera_id}".encode()
            self.zmq_publisher.send_multipart([topic, packed_data], zmq.NOBLOCK)
            
        except zmq.Again:
            self.logger.warning("世界坐标发送队列满")
        except Exception as e:
            self.logger.error(f"发送世界坐标失败: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        valid_rate = 0.0
        if self.total_projections > 0:
            valid_rate = self.valid_projections / self.total_projections
        
        return {
            "total_projections": self.total_projections,
            "valid_projections": self.valid_projections,
            "valid_rate": valid_rate,
            "active_projectors": len(self.projectors)
        }


def create_sample_homography_files() -> None:
    """创建示例单应矩阵文件"""
    
    # 确保目录存在
    homography_dir = Path("configs/homography")
    homography_dir.mkdir(parents=True, exist_ok=True)
    
    # 为每个摄像头创建示例文件
    cameras = ["north_gate", "east_aisle", "west_aisle", "south_exit"]
    
    for i, camera_id in enumerate(cameras):
        # 创建示例控制点
        # 图像四个角点对应不同的世界坐标区域
        if camera_id == "north_gate":
            # 北门区域
            image_points = [[320, 180], [960, 180], [960, 540], [320, 540]]
            world_points = [[25, 0], [35, 0], [35, 10], [25, 10]]
        elif camera_id == "east_aisle":
            # 东侧过道
            image_points = [[320, 180], [960, 180], [960, 540], [320, 540]]
            world_points = [[45, 15], [55, 15], [55, 25], [45, 25]]
        elif camera_id == "west_aisle":
            # 西侧过道
            image_points = [[320, 180], [960, 180], [960, 540], [320, 540]]
            world_points = [[5, 15], [15, 15], [15, 25], [5, 25]]
        else:  # south_exit
            # 南出口
            image_points = [[320, 180], [960, 180], [960, 540], [320, 540]]
            world_points = [[25, 30], [35, 30], [35, 40], [25, 40]]
        
        # 创建配置数据
        config_data = {
            "camera_id": camera_id,
            "description": f"单应矩阵配置文件 - {camera_id}",
            "control_points": {
                "image_points": image_points,
                "world_points": world_points
            },
            "calibration_info": {
                "date": "2025-06-04",
                "method": "manual_control_points",
                "accuracy": "demo_level"
            }
        }
        
        # 保存文件
        file_path = homography_dir / f"{camera_id}_h.json"
        with open(file_path, "w") as f:
            json.dump(config_data, f, indent=2)
        
        print(f"创建示例单应矩阵文件: {file_path}")


async def main() -> None:
    """主函数"""
    from ..utils import setup_logging
    
    # 设置日志
    env_config = config_manager.env_config
    setup_logging(env_config["log_level"])
    
    # 创建示例单应矩阵文件
    create_sample_homography_files()
    
    # 创建坐标变换器
    transformer = CoordinateTransformer(env_config["zmq_uri"])
    
    try:
        transformer.start()
        
        # 保持运行
        while True:
            await asyncio.sleep(30.0)
            
            # 定期打印统计
            stats = transformer.get_stats()
            transformer.logger.info(f"坐标变换统计: {stats}")
            
    except KeyboardInterrupt:
        print("\n收到停止信号")
    finally:
        transformer.stop()


if __name__ == "__main__":
    asyncio.run(main())
