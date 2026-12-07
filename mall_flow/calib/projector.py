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
        self.image_to_world_matrices: Dict[str, np.ndarray] = {}
        self.camera_metadata: Dict[str, Dict] = {}
        self.camera_intrinsics: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._load_all_homographies()
    
    def _load_all_homographies(self):
        """加载所有摄像头的单应性矩阵"""
        try:
            camera_config = config_manager.get_cameras_config()
            
            for camera_id, config in camera_config.items():
                img_cfg = config.get("image", {})
                calib_cfg = config.get("calibration", {})
                self.camera_metadata[camera_id] = {
                    "calibration_quality": float(config.get("calibration_quality", 1.0)),
                    "width": img_cfg.get("width"),
                    "height": img_cfg.get("height"),
                    "visibility_polygon": config.get("visibility_polygon"),
                }
                intr = calib_cfg.get("intrinsic_matrix") or calib_cfg.get("intr_mtx")
                dist = calib_cfg.get("distortion_coeffs")
                if intr is not None and dist is not None:
                    dist_arr = np.asarray(dist, dtype=np.float64)
                    if np.any(np.abs(dist_arr) > 1e-8):
                        self.camera_intrinsics[camera_id] = (
                            np.asarray(intr, dtype=np.float64),
                            dist_arr,
                        )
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
                        self.image_to_world_matrices[camera_id] = np.linalg.inv(matrix)
                        self.logger.info(f"从CITIC R_t_mat计算摄像头 {camera_id} 的单应性矩阵成功")
                        return
                
                # 备用方案：从内参数据计算单应性矩阵
                if all(key in calib for key in ["intr_mtx", "rvec", "tvec"]):
                    matrix = self._calculate_homography(calib)
                    if matrix is not None:
                        self.homography_matrices[camera_id] = matrix
                        self.image_to_world_matrices[camera_id] = np.linalg.inv(matrix)
                        self.logger.info(f"从内参计算摄像头 {camera_id} 的单应性矩阵成功")
                        return
                else:
                    # 如果缺少内参，使用预计算的homography并在加载时确定方向
                    if "homography" in calib:
                        matrix = np.array(calib["homography"], dtype=np.float64)
                        self.homography_matrices[camera_id] = matrix
                        self.image_to_world_matrices[camera_id] = self._resolve_image_to_world(camera_id, matrix)
                        self.logger.info(f"加载摄像头 {camera_id} 的预计算单应性矩阵")
                        return
                    
            # 最后检查顶层的homography_matrix (作为备用)
            if "homography_matrix" in data:
                matrix = np.array(data["homography_matrix"], dtype=np.float64)
                self.homography_matrices[camera_id] = matrix
                self.image_to_world_matrices[camera_id] = self._resolve_image_to_world(camera_id, matrix)
                self.logger.info(f"加载摄像头 {camera_id} 的顶层单应性矩阵")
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
    
    def _resolve_image_to_world(self, camera_id: str, matrix: np.ndarray) -> np.ndarray:
        """在加载阶段确定预计算单应性矩阵的方向，避免推理阶段逐点猜测"""
        meta = self.camera_metadata.get(camera_id, {})
        width = meta.get("width") or 1280
        height = meta.get("height") or 720
        poly = meta.get("visibility_polygon")

        # 用图像中心偏下点测试：若直接乘法落入可见多边形或合理世界坐标，则已是图像→世界
        test_pt = np.array([width * 0.5, height * 0.75, 1.0], dtype=np.float64)
        direct = matrix @ test_pt
        if abs(direct[2]) > 1e-8:
            xd, yd = direct[0] / direct[2], direct[1] / direct[2]
            if poly:
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                if min(xs) - 5.0 <= xd <= max(xs) + 5.0 and min(ys) - 5.0 <= yd <= max(ys) + 5.0:
                    return matrix
            elif -5.0 <= xd <= 100.0 and -5.0 <= yd <= 100.0:
                return matrix

        return np.linalg.inv(matrix)

    def compute_observation_quality(
        self,
        bbox: Tuple[float, float, float, float],
        camera_id: str,
        confidence: float = 1.0,
        frame_width: Optional[int] = None,
        frame_height: Optional[int] = None,
        edge_margin_px: float = 12.0,
    ) -> float:
        """评估观测的地面投影质量 (0, 1]：边缘截断或低置信度观测应降权"""
        meta = self.camera_metadata.get(camera_id, {})
        calib_q = float(meta.get("calibration_quality", 1.0))
        width = frame_width or meta.get("width")
        height = frame_height or meta.get("height")

        x1, y1, x2, y2 = bbox
        quality = max(0.05, min(1.0, float(confidence))) * calib_q

        # 底部或左右贴边截断时，bbox底边并非真实接地点，投影误差大
        if height is not None and y2 >= (height - edge_margin_px):
            quality *= 0.25
        if width is not None and (x1 <= edge_margin_px or x2 >= (width - edge_margin_px)):
            quality *= 0.6

        box_h = max(1.0, y2 - y1)
        box_w = max(1.0, x2 - x1)
        if box_w / box_h > 1.2:  # 异常扁宽框（如严重遮挡/蹲姿/误检）
            quality *= 0.5

        return float(np.clip(quality, 0.05, 1.0))

    def _extract_foot_point(
        self,
        bbox: Tuple[float, float, float, float],
        camera_id: str,
        keypoints: Optional[List[Tuple[float, float, float]]] = None,
    ) -> Tuple[float, float]:
        """提取接地点像素坐标（优先使用可见脚踝关键点，否则退回bbox底边中心）并可选去畸变"""
        if keypoints and len(keypoints) >= 17:
            # COCO 17关键点: 15=left_ankle, 16=right_ankle
            ankles = [kp for kp in (keypoints[15], keypoints[16]) if kp[2] > 0.4]
            if ankles:
                u = float(np.mean([kp[0] for kp in ankles]))
                v = float(np.mean([kp[1] for kp in ankles]))
            else:
                x1, y1, x2, y2 = bbox
                u, v = (x1 + x2) / 2.0, float(y2)
        else:
            x1, y1, x2, y2 = bbox
            u, v = (x1 + x2) / 2.0, float(y2)

        if camera_id in self.camera_intrinsics:
            K, dist = self.camera_intrinsics[camera_id]
            pts = np.array([[[u, v]]], dtype=np.float64)
            undist = cv2.undistortPoints(pts, K, dist, P=K)
            u, v = float(undist[0, 0, 0]), float(undist[0, 0, 1])

        return u, v

    def project_with_covariance(
        self,
        bbox: Tuple[float, float, float, float],
        camera_id: str,
        confidence: float = 1.0,
        frame_width: Optional[int] = None,
        frame_height: Optional[int] = None,
        keypoints: Optional[List[Tuple[float, float, float]]] = None,
        edge_margin_px: float = 12.0,
    ) -> Optional[Tuple[Tuple[float, float], np.ndarray, float]]:
        """将接地点投影到世界坐标，并利用单应性雅可比矩阵传播各向异性地面协方差 R = J * Sigma_px * J^T"""
        try:
            H = self.image_to_world_matrices.get(camera_id)
            if H is None:
                if camera_id not in self.homography_matrices:
                    return None
                H = np.linalg.inv(self.homography_matrices[camera_id])
                self.image_to_world_matrices[camera_id] = H

            u, v = self._extract_foot_point(bbox, camera_id, keypoints=keypoints)
            pt = np.array([u, v, 1.0], dtype=np.float64)
            hp = H @ pt
            w = float(hp[2])
            if abs(w) < 1e-4:
                return None

            xw = float(hp[0] / w)
            yw = float(hp[1] / w)

            # 单应性在 (u, v) 处的 2x2 雅可比矩阵 J
            J = np.array(
                [
                    [(H[0, 0] - xw * H[2, 0]) / w, (H[0, 1] - xw * H[2, 1]) / w],
                    [(H[1, 0] - yw * H[2, 0]) / w, (H[1, 1] - yw * H[2, 1]) / w],
                ],
                dtype=np.float64,
            )

            meta = self.camera_metadata.get(camera_id, {})
            width = frame_width or meta.get("width")
            height = frame_height or meta.get("height")
            calib_q = max(0.2, float(meta.get("calibration_quality", 1.0)))

            x1, y1, x2, y2 = bbox
            box_w = max(8.0, float(x2 - x1))
            box_h = max(16.0, float(y2 - y1))

            sigma_u = max(4.0, 0.08 * box_w) / calib_q
            sigma_v = max(6.0, 0.05 * box_h) / calib_q

            if height is not None and y2 >= (height - edge_margin_px):
                sigma_v *= 4.0  # 底部贴边截断时纵向接地误差剧增
            if width is not None and (x1 <= edge_margin_px or x2 >= (width - edge_margin_px)):
                sigma_u *= 2.5

            if confidence < 0.6:
                scale = 0.6 / max(confidence, 0.15)
                sigma_u *= scale
                sigma_v *= scale

            Sigma_px = np.diag([sigma_u ** 2, sigma_v ** 2])
            R_world = J @ Sigma_px @ J.T + np.eye(2) * 0.02

            # 限制最大协方差避免极端透视点数值爆炸
            eigvals, eigvecs = np.linalg.eigh(R_world)
            eigvals = np.clip(eigvals, 0.02, 16.0)
            R_world = eigvecs @ np.diag(eigvals) @ eigvecs.T

            quality = self.compute_observation_quality(
                bbox, camera_id, confidence=confidence, frame_width=width, frame_height=height
            )
            return (xw, yw), R_world, quality
        except Exception as e:
            self.logger.error(f"协方差投影失败: {e}")
            return None

    def project_to_world(self, bbox: Tuple[float, float, float, float], camera_id: str) -> Optional[Tuple[float, float]]:
        """将边界框底部中心投影到世界坐标"""
        res = self.project_with_covariance(bbox, camera_id)
        if res is None:
            return None
        return res[0]
    
    def project_multiple(self, detections: List[Dict], camera_id: str) -> List[Dict]:
        """批量投影多个检测结果，并附带观测质量与2x2地面协方差"""
        result = []
        
        for detection in detections:
            bbox = detection.get("bbox")
            if bbox:
                proj = self.project_with_covariance(
                    bbox,
                    camera_id,
                    confidence=detection.get("confidence", 1.0),
                    keypoints=detection.get("keypoints"),
                )
                detection_copy = detection.copy()
                if proj is not None:
                    world_pos, cov_world, obs_q = proj
                    detection_copy["world_position"] = world_pos
                    detection_copy["world_covariance"] = cov_world.tolist()
                    detection_copy["observation_quality"] = obs_q
                else:
                    detection_copy["world_position"] = None
                    detection_copy["world_covariance"] = None
                    detection_copy["observation_quality"] = 0.05
                result.append(detection_copy)
            else:
                result.append(detection)
        
        return result
    
    def get_available_cameras(self) -> List[str]:
        """获取可用的摄像头列表"""
        return list(self.homography_matrices.keys())