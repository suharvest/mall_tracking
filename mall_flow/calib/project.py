"""独立的坐标投影服务"""

import json
import time
import threading
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import cv2
import zmq
import msgpack
from dataclasses import dataclass, asdict
from pathlib import Path

from ..utils import get_logger, config_manager
from ..utils.zmq_utils import create_pub_socket, create_sub_socket


@dataclass
class ProjectedDetection:
    """带有世界坐标的检测结果"""
    camera_id: str
    local_track_id: int
    global_id: int
    bbox: Tuple[float, float, float, float]
    world_position: Tuple[float, float]
    confidence: float
    timestamp: float


class HomographyProjector:
    """单应矩阵投影器"""
    
    def __init__(self, camera_id: str, homography_file: str):
        self.camera_id = camera_id
        self.homography_file = homography_file
        self.logger = get_logger(f"projector.{camera_id}")
        self.homography_matrix: Optional[np.ndarray] = None
        self._load_homography()
    
    def _calculate_homography(self, calib_data: Dict[str, Any]) -> Optional[np.ndarray]:
        """从相机内参和外参计算单应性矩阵"""
        try:
            intr_mtx = np.array(calib_data["intr_mtx"])
            rvec = np.array(calib_data["rvec"])
            tvec = np.array(calib_data["tvec"])

            # 从旋转向量计算旋转矩阵
            R, _ = cv2.Rodrigues(rvec)
            
            # 假设世界坐标系在 Z=0 平面上, 我们只需要旋转矩阵的前两列和位移向量
            # H = K * [r1, r2, t]
            H = np.zeros((3, 3))
            H[:, 0] = R[:, 0]
            H[:, 1] = R[:, 1]
            H[:, 2] = tvec.flatten()
            
            homography_matrix = intr_mtx @ H
            
            self.logger.info("成功从内参和外参计算出单应性矩阵。")
            return homography_matrix

        except (KeyError, ValueError) as e:
            self.logger.error(f"从标定数据计算单应性矩阵失败: 缺少键或数据格式错误 - {e}")
            return None

    def _load_homography(self) -> None:
        """
        从 .json 文件加载单应矩阵。
        优先使用 'homography_matrix'。
        如果不存在，则尝试从 'calibration' 中的 'intr_mtx', 'rvec', 'tvec' 计算。
        如果 'calibration.homography' 存在，则使用它。
        """
        homography_path = Path(self.homography_file)
        if not homography_path.exists():
            self.logger.critical(f"单应矩阵文件不存在: {self.homography_file}！")
            return

        try:
            with open(homography_path, "r") as f:
                data = json.load(f)
            
            # 优先使用顶层 homography_matrix
            if "homography_matrix" in data:
                self.homography_matrix = np.array(data["homography_matrix"], dtype=np.float64)
                self.logger.info(f"成功加载预计算的 'homography_matrix' 从 {self.homography_file}")
                return

            # 其次，检查 calibration.homography
            if "calibration" in data and "homography" in data["calibration"]:
                self.homography_matrix = np.array(data["calibration"]["homography"], dtype=np.float64)
                self.logger.info(f"成功加载 'calibration.homography' 从 {self.homography_file}")
                return

            # 最后，尝试从 rvec, tvec 计算
            if "calibration" in data:
                matrix = self._calculate_homography(data["calibration"])
                if matrix is not None:
                    self.homography_matrix = matrix
                    return
            
            self.logger.critical(f"在 {self.homography_file} 中找不到有效的单应性矩阵数据。")

        except (json.JSONDecodeError, ValueError) as e:
            self.logger.critical(f"解析或处理文件 {self.homography_file} 失败: {e}")

    def project_bottom_center(self, bbox: Tuple[float, float, float, float]) -> Optional[Tuple[float, float]]:
        """将边界框的底部中心点投影到世界坐标"""
        if self.homography_matrix is None:
            return None
        
        try:
            x1, y1, x2, y2 = bbox
            bottom_center_x = (x1 + x2) / 2
            bottom_center_y = y2
            
            point = np.array([bottom_center_x, bottom_center_y, 1.0], dtype=np.float64)
            point_transformed = self.homography_matrix @ point
            
            # 归一化
            if abs(point_transformed[2]) > 1e-6:
                x_world = point_transformed[0] / point_transformed[2]
                y_world = point_transformed[1] / point_transformed[2]
                
                # 从毫米转换为米
                x_world_m = x_world / 1000.0
                y_world_m = y_world / 1000.0
                
                return (x_world_m, y_world_m)
            else:
                return None
            
        except Exception as e:
            self.logger.error(f"坐标转换失败: {e}", exc_info=True)
            return None

    def batch_project(self, points: List[Tuple[float, float]]) -> List[Optional[Tuple[float, float]]]:
        """批量投影多个点"""
        if self.homography_matrix is None:
            return [None] * len(points)
        
        try:
            points_homogeneous = np.array([[x, y, 1.0] for x, y in points], dtype=np.float64)
            points_transformed = self.homography_matrix @ points_homogeneous.T
            
            # 归一化
            points_normalized = points_transformed[:2] / points_transformed[2]
            
            # 从毫米转换为米
            points_world = (points_normalized.T / 1000.0).tolist()
            
            return points_world
        except Exception as e:
            self.logger.error(f"批量投影失败: {e}", exc_info=True)
            return [None] * len(points)


class ProjectionService:
    """坐标投影服务"""
    
    def __init__(self):
        self.logger = get_logger("projection_service")
        self.projectors: Dict[str, HomographyProjector] = {}
        
        self.zmq_context = zmq.Context()
        self.subscriber = create_sub_socket(self.zmq_context, ["reid.", "tracks."])
        self.publisher = create_pub_socket(self.zmq_context)
        
        self.running = False
        self.processing_thread: Optional[threading.Thread] = None
        
        self.stats = {'total_detections_processed': 0, 'successful_projections': 0}
    
    def start(self) -> None:
        """启动坐标投影服务"""
        self.logger.info("启动坐标投影服务...")
        self._setup_projectors()
        
        self.running = True
        self.processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
        self.processing_thread.start()
        
        self.logger.info("✅ 坐标投影服务已启动")
    
    def stop(self) -> None:
        """停止坐标投影服务"""
        self.logger.info("正在停止坐标投影服务...")
        self.running = False
        if self.processing_thread:
            self.processing_thread.join(timeout=2.0)
        
        self.subscriber.close()
        self.publisher.close()
        self.zmq_context.term()
        self.logger.info("🛑 坐标投影服务已停止")
    
    def _setup_projectors(self) -> None:
        """根据配置为每个摄像头初始化投影器"""
        try:
            camera_ids = config_manager.get_camera_list()
            for cam_id in camera_ids:
                cam_config = config_manager.get_camera_config(cam_id)
                # 强制使用 homography_path
                homography_path = cam_config.get("homography_path")
                
                if homography_path:
                    projector = HomographyProjector(cam_id, homography_path)
                    if projector.homography_matrix is not None:
                         self.projectors[cam_id] = projector
                         self.logger.info(f"为摄像头 {cam_id} 成功创建并验证了投影器")
                    else:
                        self.logger.error(f"为摄像头 {cam_id} 创建投影器失败，请检查配置文件 {homography_path}")
                else:
                    self.logger.warning(f"摄像头 {cam_id} 在 cameras_enhanced.yaml 中未配置 'homography_path'，将无法进行投影。")
        except Exception as e:
            self.logger.exception(f"投影器设置失败: {e}")
    
    def _processing_loop(self) -> None:
        """ZMQ消息处理主循环"""
        self.logger.info("投影服务处理循环已启动")
        while self.running:
            try:
                if self.subscriber.poll(timeout=1000):
                    topic, data = self.subscriber.recv_multipart()
                    topic_str = topic.decode()
                    
                    try:
                        camera_id = topic_str.split('.', 1)[1]
                        if camera_id not in self.projectors:
                            continue
                        
                        raw_data = msgpack.unpackb(data, raw=False, strict_map_key=False)
                        
                        # 根据主题类型处理数据
                        if topic_str.startswith("reid."):
                            self.logger.info(f"投影模块收到ReID数据: {topic_str}, 数据keys: {list(raw_data.keys())}")
                            projected_detections = self._transform_reid_data(camera_id, raw_data)
                        elif topic_str.startswith("tracks."):
                            self.logger.info(f"投影模块收到Tracks数据: {topic_str}, 数据keys: {list(raw_data.keys())}")
                            projected_detections = self._transform_tracks_data(camera_id, raw_data)
                        else:
                            continue
                        
                        if projected_detections:
                            self.logger.info(f"投影模块发布 {len(projected_detections)} 个投影结果到 projection.{camera_id}")
                            self._publish_projections(camera_id, projected_detections)
                        else:
                            self.logger.warning(f"投影模块无法生成投影结果: {topic_str}")
                    except (IndexError, msgpack.UnpackException) as e:
                        self.logger.warning(f"接收或解析消息失败 (topic: {topic_str}): {e}")

            except zmq.Again:
                continue
            except Exception as e:
                self.logger.error(f"投影服务处理循环发生意外错误: {e}", exc_info=True)
                time.sleep(1)
    
    def _transform_reid_data(self, camera_id: str, raw_data: Dict[str, Any]) -> List[ProjectedDetection]:
        """将ReID数据转换为带有世界坐标的投影数据"""
        projector = self.projectors[camera_id]
        transformed_list = []
        
        # ReID数据包含global_tracks而不是tracks
        global_tracks = raw_data.get("global_tracks", [])
        
        for track in global_tracks:
            self.stats['total_detections_processed'] += 1
            bbox = track.get("bbox")
            if not bbox:
                continue

            world_pos = projector.project_bottom_center(tuple(bbox))
            if world_pos is None:
                continue

            self.stats['successful_projections'] += 1
            transformed_list.append(ProjectedDetection(
                camera_id=camera_id,
                local_track_id=track.get("local_track_id", -1),
                global_id=track.get("global_id", -1),  # 现在有global_id了
                bbox=tuple(bbox),
                world_position=world_pos,
                confidence=track.get("confidence", 0.0),
                timestamp=track.get("timestamp", time.time())
            ))
        return transformed_list
    
    def _transform_tracks_data(self, camera_id: str, raw_data: Dict[str, Any]) -> List[ProjectedDetection]:
        """将原始tracks数据转换为带有世界坐标的投影数据"""
        projector = self.projectors[camera_id]
        transformed_list = []
        
        # 原始tracks数据格式
        tracks = raw_data.get("tracks", [])
        
        for track in tracks:
            self.stats['total_detections_processed'] += 1
            bbox = track.get("bbox")
            if not bbox:
                continue

            world_pos = projector.project_bottom_center(tuple(bbox))
            if world_pos is None:
                continue

            self.stats['successful_projections'] += 1
            transformed_list.append(ProjectedDetection(
                camera_id=camera_id,
                local_track_id=track.get("track_id", -1),
                global_id=track.get("track_id", -1),  # tracks阶段还没有global_id
                bbox=tuple(bbox),
                world_position=world_pos,
                confidence=track.get("confidence", 0.0),
                timestamp=track.get("timestamp", time.time())
            ))
        return transformed_list
    
    def _publish_projections(self, camera_id: str, projections: List[ProjectedDetection]):
        """发布投影结果"""
        topic = f"projection.{camera_id}".encode()
        payload = {
            "timestamp": time.time(),
            "camera_id": camera_id,
            "projections": [asdict(p) for p in projections]
        }
        try:
            packed_payload = msgpack.packb(payload, use_bin_type=True)
            self.publisher.send_multipart([topic, packed_payload])
        except Exception as e:
            self.logger.error(f"发布投影结果到 topic '{topic.decode()}' 失败: {e}")

def main() -> None:
    """模块独立运行主函数"""
    from ..utils import setup_logging
    
    setup_logging()
    logger = get_logger("projection_main")
    
    service = ProjectionService()
    
    def signal_handler(signum, frame):
        logger.info(f"收到信号 {signum}，开始关闭服务...")
        service.stop()
    
    import signal
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        service.start()
        while service.running:
            time.sleep(5)
            logger.info(f"服务状态: {service.stats}")

    except Exception as e:
        logger.exception(f"服务启动或运行时发生致命错误: {e}")
    finally:
        if service.running:
            service.stop()
        logger.info("服务已完全关闭。")


if __name__ == "__main__":
    main()
