"""配置管理模块"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from dotenv import load_dotenv


def load_config(config_path: str) -> Dict[str, Any]:
    """加载YAML配置文件"""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_env_config(env_file: str = "configs/system.env") -> Dict[str, Any]:
    """加载环境变量配置"""
    if Path(env_file).exists():
        load_dotenv(env_file)
    
    config = {
        # 基础配置
        "log_level": os.getenv("MALLFLOW_LOGLEVEL", "INFO"),
        "torch_device": os.getenv("REMOTE_TORCH_DEVICE", "cpu"),
        "zmq_uri": os.getenv("ZMQ_URI", "ipc:///tmp/mall.zmq"),
        "duckdb_path": os.getenv("DUCKDB_PATH", "./data/mall.duckdb"),
        "grpc_port": int(os.getenv("GRPC_PORT", "50051")),
        "api_port": int(os.getenv("API_PORT", "8000")),
        "dashboard_port": int(os.getenv("DASHBOARD_PORT", "3000")),
        
        # 算法参数
        "yolo_confidence": float(os.getenv("YOLO_CONFIDENCE", "0.4")),
        
        # ReID配置
        "reid_threshold": float(os.getenv("REID_THRESHOLD", "0.55")),
        "reid_max_distance": float(os.getenv("REID_MAX_DISTANCE", "5.0")),
        "reid_time_window": float(os.getenv("REID_TIME_WINDOW", "1.0")),
        
        # 分析配置
        "heatmap_resolution": float(os.getenv("HEATMAP_RESOLUTION", "0.5")),
        "trajectory_min_points": int(os.getenv("TRAJECTORY_MIN_POINTS", "5")),
        "dwelling_time_threshold": float(os.getenv("DWELLING_TIME_THRESHOLD", "10.0")),
        
        # 性能配置
        "max_queue_size": int(os.getenv("MAX_QUEUE_SIZE", "100")),
        "frame_drop_strategy": os.getenv("FRAME_DROP_STRATEGY", "latest_only"),
        "buffer_duration": int(os.getenv("BUFFER_DURATION", "30")),
        
        # 隐私配置
        "store_raw_frames": os.getenv("STORE_RAW_FRAMES", "false").lower() == "true",
        "data_retention_days": int(os.getenv("DATA_RETENTION_DAYS", "30")),
    }
    
    return config


class ConfigManager:
    """配置管理器"""
    
    def __init__(self, config_dir: str = "configs"):
        self.config_dir = Path(config_dir)
        self._env_config: Optional[Dict[str, Any]] = None
        self._camera_config: Optional[Dict[str, Any]] = None
        self._floor_layout_config: Optional[Dict[str, Any]] = None
        self._fusion_config: Optional[Dict[str, Any]] = None
    
    @property
    def env_config(self) -> Dict[str, Any]:
        """获取环境配置"""
        if self._env_config is None:
            self._env_config = get_env_config(
                str(self.config_dir / "system.env")
            )
        return self._env_config
    
    @property
    def camera_config(self) -> Dict[str, Any]:
        """获取摄像头配置"""
        if self._camera_config is None:
            # 强制只使用增强版配置，移除对cams.yaml的兼容
            config_path = self.config_dir / "cameras_enhanced.yaml"
            if not config_path.exists():
                self.logger.error(f"核心配置文件 'cameras_enhanced.yaml' 不存在于 {self.config_dir}！")
                return {"cameras": {}} # 返回一个空的有效结构
            self._camera_config = load_config(str(config_path))
        return self._camera_config
    
    @property
    def floor_layout_config(self) -> Dict[str, Any]:
        """获取楼层布局配置"""
        if self._floor_layout_config is None:
            layout_path = self.config_dir / "floor_layout.yaml"
            if layout_path.exists():
                self._floor_layout_config = load_config(str(layout_path))
            else:
                self._floor_layout_config = {"floor": {}}
        return self._floor_layout_config
    
    @property
    def fusion_config(self) -> Dict[str, Any]:
        """获取融合配置"""
        if self._fusion_config is None:
            # 从摄像头配置中获取融合参数
            camera_config = self.camera_config
            self._fusion_config = camera_config.get("fusion", {})
        return self._fusion_config
    
    def get_yolo_model(self) -> str:
        """获取YOLO模型路径"""
        # 尝试从主摄像头配置文件中获取
        return self.camera_config.get("yolo_model", "models/yolov8n.pt")

    def reload(self) -> None:
        """重新加载配置"""
        self._env_config = None
        self._camera_config = None
        self._floor_layout_config = None
        self._fusion_config = None
    
    def get_camera_list(self) -> list[str]:
        """获取摄像头列表"""
        return list(self.camera_config["cameras"].keys())
    
    def get_camera_config(self, camera_name: str) -> Dict[str, Any]:
        """获取特定摄像头配置"""
        cameras = self.camera_config["cameras"]
        if camera_name not in cameras:
            raise ValueError(f"摄像头 {camera_name} 不存在")
        return cameras[camera_name]
    
    def get_cameras_config(self) -> Dict[str, Any]:
        """获取所有摄像头的配置字典"""
        return self.camera_config.get("cameras", {})

    def get_floor_layout(self) -> Dict[str, Any]:
        """获取楼层布局配置"""
        # 优先从专门的布局配置文件获取
        floor_config = self.floor_layout_config.get("floor", {})
        if floor_config:
            return floor_config
        # 回退到摄像头配置中的布局
        return self.camera_config.get("floor_layout", {})

    def get_resolved_floor_bounds(self) -> tuple[float, float, float, float]:
        """单一权威解析楼层世界坐标边界 (min_x, min_y, max_x, max_y)，供融合与API共用"""
        import math
        layout = self.get_floor_layout() or {}
        map_info = layout.get("map_info") if isinstance(layout.get("map_info"), dict) else {}
        bounds = map_info.get("real_world_bounds")
        if bounds is None:
            bounds = layout.get("real_world_bounds")
        if bounds is None:
            bounds = layout.get("bounds")

        def _num(v: Any) -> Optional[float]:
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                return float(v)
            return None

        if isinstance(bounds, dict):
            x0, x1 = _num(bounds.get("min_x")), _num(bounds.get("max_x"))
            y0, y1 = _num(bounds.get("min_y")), _num(bounds.get("max_y"))
            if None not in (x0, x1, y0, y1) and (x1 - x0) > 1e-3 and (y1 - y0) > 1e-3:
                return (x0, y0, x1, y1)

        dims = layout.get("dimensions")
        if isinstance(dims, dict):
            w, h = _num(dims.get("width")), _num(dims.get("height"))
            if w is not None and h is not None and w > 1e-3 and h > 1e-3:
                return (0.0, 0.0, w, h)

        return (
            0.0,
            0.0,
            float(os.getenv("FLOOR_WIDTH", 30.6)),
            float(os.getenv("FLOOR_HEIGHT", 16.2)),
        )
    
    def get_overlap_regions(self) -> Dict[str, Any]:
        """获取重叠区域配置"""
        floor_layout = self.get_floor_layout()
        return floor_layout.get("overlap_regions", {})
    
    def get_zone_config(self, zone_name: str) -> Optional[Dict[str, Any]]:
        """获取特定区域配置"""
        floor_layout = self.get_floor_layout()
        zones = floor_layout.get("zones", {})
        return zones.get(zone_name)
    
    def get_homography_config(self, camera_name: str) -> Optional[Dict[str, Any]]:
        """获取摄像头单应矩阵配置"""
        homography_path = self.config_dir / "homography" / f"{camera_name}_h.json"
        if homography_path.exists():
            import json
            with open(homography_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None


# 全局配置管理器实例
config_manager = ConfigManager()
