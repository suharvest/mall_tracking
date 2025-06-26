"""坐标投影工具类 - 用于异步流水线"""

import json
import numpy as np
import cv2
from typing import Dict, Optional, Tuple, List
from pathlib import Path

from ..utils import get_logger, config_manager


class CoordinateProjector:
    """坐标投影器 - 将图像坐标转换为世界坐标"""
    
    def __init__(self):
        self.logger = get_logger("coordinate_projector")
        self.homography_matrices: Dict[str, np.ndarray] = {}
        self._load_all_homographies()
    
    def _load_all_homographies(self):
        """加载所有摄像头的单应性矩阵"""
        try:
            camera_config = config_manager.get_cameras_config()
            
            for camera_id, config in camera_config.items():
                homography_path = config.get("homography_path")
                if homography_path:
                    self._load_homography(camera_id, homography_path)
                    
        except Exception as e:
            self.logger.error(f"加载单应性矩阵失败: {e}")
    
    def _load_homography(self, camera_id: str, homography_file: str):
        """加载单个摄像头的单应性矩阵"""
        try:
            homography_path = Path(homography_file)
            if not homography_path.exists():
                self.logger.warning(f"单应性矩阵文件不存在: {homography_file}")
                return
            
            with open(homography_path, "r") as f:
                data = json.load(f)
            
            # 优先使用CITIC数据集的R_t_mat计算单应性矩阵
            if "calibration" in data:
                calib = data["calibration"]
                # 首先尝试使用CITIC的R_t_mat
                if all(key in calib for key in ["intr_mtx", "R_t_mat"]):
                    matrix = self._calculate_homography_from_rt_mat(calib)
                    if matrix is not None:
                        self.homography_matrices[camera_id] = matrix
                        self.logger.info(f"从CITIC R_t_mat计算摄像头 {camera_id} 的单应性矩阵成功")
                        return
                
                # 备用方案：从内参数据计算单应性矩阵
                if all(key in calib for key in ["intr_mtx", "rvec", "tvec"]):
                    matrix = self._calculate_homography(calib)
                    if matrix is not None:
                        self.homography_matrices[camera_id] = matrix
                        self.logger.info(f"从内参计算摄像头 {camera_id} 的单应性矩阵成功")
                        return
                else:
                    # 如果缺少内参，临时使用预计算的homography作为后备
                    self.logger.warning(f"摄像头 {camera_id} 缺少必要的内参数据 (intr_mtx, rvec, tvec)，使用预计算矩阵作为后备")
                    if "homography" in calib:
                        matrix = np.array(calib["homography"], dtype=np.float64)
                        # 注意：预计算的单应性矩阵可能已经是图像→世界方向，需要验证
                        # 如果投影结果不合理，说明方向不对，需要取逆
                        self.homography_matrices[camera_id] = matrix
                        self.logger.warning(f"临时从标定数据加载摄像头 {camera_id} 的单应性矩阵（可能需要方向检查）")
                        return
                    
            # 最后检查顶层的homography_matrix (作为备用)
            if "homography_matrix" in data:
                matrix = np.array(data["homography_matrix"], dtype=np.float64)
                self.homography_matrices[camera_id] = matrix
                self.logger.warning(f"临时加载摄像头 {camera_id} 的预计算单应性矩阵")
                return
                
            self.logger.error(f"无法为摄像头 {camera_id} 找到任何有效的单应性矩阵数据")
                        
        except Exception as e:
            self.logger.error(f"加载摄像头 {camera_id} 单应性矩阵失败: {e}")
    
    def _calculate_homography(self, calib_data: Dict) -> Optional[np.ndarray]:
        """从标定参数计算单应性矩阵"""
        try:
            intr_mtx = np.array(calib_data["intr_mtx"])
            rvec = np.array(calib_data["rvec"])
            tvec = np.array(calib_data["tvec"])
            
            # 从旋转向量计算旋转矩阵
            R, _ = cv2.Rodrigues(rvec)
            
            # 假设世界坐标系在 Z=0 平面上
            H = np.zeros((3, 3))
            H[:, 0] = R[:, 0]
            H[:, 1] = R[:, 1]
            H[:, 2] = tvec.flatten()
            
            homography_matrix = intr_mtx @ H
            return homography_matrix
            
        except Exception as e:
            self.logger.error(f"计算单应性矩阵失败: {e}")
            return None
    
    def _calculate_homography_from_rt_mat(self, calib_data: Dict) -> Optional[np.ndarray]:
        """从CITIC数据集的R_t_mat计算单应性矩阵
        
        标准公式：对于地面投影（Z=0平面），单应性矩阵 H = K × [r1, r2, t]
        其中 K 是内参矩阵，r1,r2 是旋转矩阵的第1、2列，t 是平移向量
        
        CITIC坐标系统：
        - 楼层尺寸：30.6m × 16.2m
        - 地图分辨率：765×405像素 (pix_per_m = 25)
        - 世界坐标范围：[0, 30.6] × [0, 16.2] 米
        """
        try:
            intr_mtx = np.array(calib_data["intr_mtx"], dtype=np.float64)
            rt_mat = np.array(calib_data["R_t_mat"], dtype=np.float64)  # 3x4矩阵
            
            # 验证矩阵维度
            if rt_mat.shape != (3, 4):
                self.logger.error(f"R_t_mat维度错误，期望(3,4)，实际{rt_mat.shape}")
                return None
            if intr_mtx.shape != (3, 3):
                self.logger.error(f"内参矩阵维度错误，期望(3,3)，实际{intr_mtx.shape}")
                return None
            
            # CITIC的R_t_mat是 [R|t] 形式，其中R是旋转矩阵，t是平移向量
            R = rt_mat[:, :3]  # 提取3x3旋转矩阵
            t = rt_mat[:, 3].reshape(3, 1)   # 提取3x1平移向量（列向量形式）
            
            # 构建地面投影单应性矩阵：H_world_to_image = K × [r1, r2, t]
            # 对于Z=0平面，我们只需要旋转矩阵的前两列
            H_intermediate = np.hstack([R[:, 0:2], t])  # 3x3矩阵：[r1, r2, t]
            
            # 应用内参矩阵得到最终的单应性矩阵（世界坐标→图像坐标）
            homography_world_to_image = intr_mtx @ H_intermediate
            
            # 对于投影，我们需要图像坐标→世界坐标的变换，即逆矩阵
            # 但是我们返回正向矩阵，在投影时再计算逆矩阵
            
            # 验证矩阵的可逆性
            det = np.linalg.det(homography_world_to_image)
            if abs(det) < 1e-10:
                self.logger.error(f"单应性矩阵接近奇异，行列式值：{det}")
                return None
            
            self.logger.debug(f"计算得到的单应性矩阵：\n{homography_world_to_image}")
            self.logger.debug(f"矩阵行列式：{det}")
            
            return homography_world_to_image
            
        except Exception as e:
            self.logger.error(f"从R_t_mat计算单应性矩阵失败: {e}")
            return None
    
    def project_to_world(self, bbox: Tuple[float, float, float, float], camera_id: str) -> Optional[Tuple[float, float]]:
        """将边界框中心投影到世界坐标
        
        使用标准的单应性变换进行图像坐标到世界坐标的投影：
        1. 提取边界框底部中心点（脚部位置）
        2. 应用单应性逆变换：world_point = H^(-1) * image_point  
        3. 归一化齐次坐标得到世界坐标（单位：米）
        
        CITIC坐标系统：世界坐标范围 [0, 30.6] × [0, 16.2] 米
        """
        try:
            if camera_id not in self.homography_matrices:
                self.logger.warning(f"摄像头 {camera_id} 的单应性矩阵未找到")
                return None
            
            # 计算边界框底部中心点（人体脚部位置）
            x1, y1, x2, y2 = bbox
            bottom_center_x = (x1 + x2) / 2.0
            bottom_center_y = y2  # 使用底部y坐标作为脚部位置
            
            # 构建齐次坐标
            image_point = np.array([bottom_center_x, bottom_center_y, 1.0], dtype=np.float64)
            
            # 获取单应性矩阵（世界坐标→图像坐标的变换）
            H_world_to_image = self.homography_matrices[camera_id]
            
            # 对于不同类型的单应性矩阵，决定是否需要取逆
            # 我们计算的R_t_mat矩阵是世界→图像方向，需要取逆
            # 但预计算的矩阵可能已经是图像→世界方向
            try:
                # 先尝试直接使用矩阵（假设是图像→世界）
                world_point_homogeneous_direct = H_world_to_image @ image_point
                
                # 归一化并检查结果是否合理
                if abs(world_point_homogeneous_direct[2]) > 1e-8:
                    x_direct = world_point_homogeneous_direct[0] / world_point_homogeneous_direct[2]
                    y_direct = world_point_homogeneous_direct[1] / world_point_homogeneous_direct[2]
                    
                    # 如果结果在合理范围内（CITIC: 0-35m），使用直接结果
                    if 0 <= x_direct <= 35.0 and 0 <= y_direct <= 20.0:
                        world_point_homogeneous = world_point_homogeneous_direct
                        self.logger.debug(f"使用直接变换（图像→世界），摄像头：{camera_id}")
                    else:
                        # 否则尝试逆矩阵
                        H_image_to_world = np.linalg.inv(H_world_to_image)
                        world_point_homogeneous = H_image_to_world @ image_point
                        self.logger.debug(f"使用逆变换（世界→图像的逆），摄像头：{camera_id}")
                else:
                    # 直接结果无效，尝试逆矩阵
                    H_image_to_world = np.linalg.inv(H_world_to_image)
                    world_point_homogeneous = H_image_to_world @ image_point
                    
            except np.linalg.LinAlgError as e:
                self.logger.error(f"单应性矩阵处理失败: {e}")
                return None
            
            # 归一化齐次坐标
            if abs(world_point_homogeneous[2]) > 1e-8:
                x_world = world_point_homogeneous[0] / world_point_homogeneous[2]
                y_world = world_point_homogeneous[1] / world_point_homogeneous[2]
                
                # 验证坐标范围是否合理（CITIC楼层：30.6m × 16.2m）
                if not (0 <= x_world <= 35.0 and 0 <= y_world <= 20.0):
                    self.logger.debug(f"投影坐标超出预期范围: ({x_world:.3f}, {y_world:.3f})")
                    # 不返回None，允许超出范围的坐标用于调试
                
                self.logger.debug(f"图像点({bottom_center_x:.1f}, {bottom_center_y:.1f}) → 世界坐标({x_world:.3f}, {y_world:.3f})")
                
                return (float(x_world), float(y_world))
            else:
                self.logger.error(f"齐次坐标归一化失败，z分量过小: {world_point_homogeneous[2]}")
                return None
            
        except Exception as e:
            self.logger.error(f"坐标投影失败: {e}")
            return None
    
    def project_multiple(self, detections: List[Dict], camera_id: str) -> List[Dict]:
        """批量投影多个检测结果"""
        result = []
        
        for detection in detections:
            bbox = detection.get("bbox")
            if bbox:
                world_pos = self.project_to_world(bbox, camera_id)
                detection_copy = detection.copy()
                detection_copy["world_position"] = world_pos
                result.append(detection_copy)
            else:
                result.append(detection)
        
        return result
    
    def get_available_cameras(self) -> List[str]:
        """获取可用的摄像头列表"""
        return list(self.homography_matrices.keys())