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
            self._camera_config = load_config(
                str(self.config_dir / "cams.yaml")
            )
        return self._camera_config
    
    def reload(self) -> None:
        """重新加载配置"""
        self._env_config = None
        self._camera_config = None
    
    def get_camera_list(self) -> list[str]:
        """获取摄像头列表"""
        return list(self.camera_config["cameras"].keys())
    
    def get_camera_config(self, camera_name: str) -> Dict[str, Any]:
        """获取特定摄像头配置"""
        cameras = self.camera_config["cameras"]
        if camera_name not in cameras:
            raise ValueError(f"摄像头 {camera_name} 不存在")
        return cameras[camera_name]
    
    def get_floor_layout(self) -> Dict[str, Any]:
        """获取楼层布局配置"""
        return self.camera_config.get("floor_layout", {})


# 全局配置管理器实例
config_manager = ConfigManager()
