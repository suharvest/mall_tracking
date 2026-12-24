"""配置管理模块"""

import os
import re
import yaml
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional
from dotenv import load_dotenv

from .logger import get_logger

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_STREAM_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://", "rtmp://", "rtmps://")


def expand_env_vars(value: str, env: Optional[Mapping[str, str]] = None) -> str:
    """Expand ${VAR} and ${VAR:-default} placeholders without shell evaluation."""
    source = os.environ if env is None else env

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        default = match.group(2)
        val = source.get(name)
        if val is not None and val != "":
            return val
        if default is not None:
            return default
        return match.group(0)

    return _ENV_VAR_RE.sub(_replace, value)


def _expand_camera_urls(
    config: Dict[str, Any], env: Optional[Mapping[str, str]] = None
) -> Dict[str, Any]:
    """Expand environment placeholders in camera stream URLs."""
    cameras = config.get("cameras")
    if isinstance(cameras, dict):
        for cam_cfg in cameras.values():
            if isinstance(cam_cfg, dict) and isinstance(cam_cfg.get("url"), str):
                cam_cfg["url"] = expand_env_vars(cam_cfg["url"], env=env)
    return config


def validate_camera_sources(
    camera_config: Dict[str, Any], base_dir: Optional[Path] = None
) -> List[str]:
    """Return human-readable issues for camera URLs (empty, unresolved, or missing local file)."""
    issues: List[str] = []
    root = base_dir or Path.cwd()
    for cam_id, cfg in (camera_config or {}).items():
        url = (cfg.get("url") or "").strip() if isinstance(cfg, dict) else ""
        if not url:
            issues.append(f"camera '{cam_id}': empty stream url")
            continue
        if _ENV_VAR_RE.search(url):
            issues.append(f"camera '{cam_id}': unresolved environment variable in url '{url}'")
            continue
        if url.lower().startswith(_STREAM_SCHEMES):
            continue
        candidate = Path(url)
        if not candidate.is_absolute():
            candidate = root / candidate
        if not candidate.exists():
            issues.append(
                f"camera '{cam_id}': local video file not found: '{url}' "
                "(set RTSP URL via environment variable or CAMERAS_CONFIG=configs/cameras_demo.yaml)"
            )
    return issues


def load_config(config_path: str) -> Dict[str, Any]:
    """加载YAML配置文件"""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Per-Re-ID-backend calibrated default fusion similarity thresholds:
# - model / onnx (OpenVINO person-reidentification-retail-0287): signed L2 embeddings
#   (CITIC capture1 cross-camera sweep: diff_mean=0.085, same_mean=0.178, ROC-AUC=0.698;
#   0.25 gives +28.4% IDF1 and -23.8% IDSW vs 0.70 while keeping ~3x margin over diff_mean).
# - histogram (HistogramReIDExtractor): non-negative HSV/LBP histograms where unrelated
#   persons average ~0.734 cosine similarity (ROC-AUC=0.533); 0.90 with spatial gating
#   cuts cross-camera false merges by 75% (4 -> 1) and raises purity from 53.8% -> 81.8%.
# - osnet / legacy default: 0.65.
DEFAULT_REID_THRESHOLDS_BY_BACKEND: Dict[str, float] = {
    "model": 0.25,
    "onnx": 0.25,
    "histogram": 0.90,
    "osnet": 0.65,
}


def resolve_fusion_feature_threshold(
    reid_backend: Optional[str] = None,
    fusion_cfg: Optional[Mapping[str, Any]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> float:
    """Resolve AsyncFusionCore feature_threshold without ever overriding explicit user config.

    Precedence:
      1. Explicit non-empty FUSION_FEATURE_THRESHOLD environment variable
      2. Explicit non-null fusion.reid_threshold in camera YAML config
      3. Backend-calibrated default from DEFAULT_REID_THRESHOLDS_BY_BACKEND
    """
    source = os.environ if env is None else env
    raw_env = (source.get("FUSION_FEATURE_THRESHOLD") or "").strip()
    if raw_env:
        return float(raw_env)

    if isinstance(fusion_cfg, Mapping) and fusion_cfg.get("reid_threshold") is not None:
        return float(fusion_cfg["reid_threshold"])

    backend_key = (reid_backend or source.get("REID_BACKEND") or "").strip().lower()
    return float(DEFAULT_REID_THRESHOLDS_BY_BACKEND.get(backend_key, 0.65))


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
        "api_host": os.getenv("API_HOST", "127.0.0.1"),
        "api_port": int(os.getenv("API_PORT", "8000")),
        "cameras_config": os.getenv("CAMERAS_CONFIG", ""),
        "dashboard_port": int(os.getenv("DASHBOARD_PORT", "3000")),
        
        # 算法参数
        "yolo_confidence": float(os.getenv("YOLO_CONFIDENCE", "0.4")),
        "yolo_iou_threshold": float(os.getenv("YOLO_IOU_THRESHOLD", "0.5")),
        
        # ReID配置
        "reid_device": os.getenv("REID_DEVICE", os.getenv("REMOTE_TORCH_DEVICE", "cpu")),
        "reid_batch_size": int(os.getenv("REID_BATCH_SIZE", "8")),
        "reid_threshold": float(os.getenv("REID_THRESHOLD", "0.55")),
        "reid_max_distance": float(os.getenv("REID_MAX_DISTANCE", "5.0")),
        "reid_time_window": float(os.getenv("REID_TIME_WINDOW", "1.0")),
        
        # 分析配置
        "heatmap_resolution": float(os.getenv("HEATMAP_RESOLUTION", "0.5")),
        "trajectory_min_points": int(os.getenv("TRAJECTORY_MIN_POINTS", "5")),
        "dwelling_time_threshold": float(os.getenv("DWELLING_TIME_THRESHOLD", "10.0")),
        
        # 性能配置
        "processing_fps": int(os.getenv("PROCESSING_FPS", "8")),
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
    
    def __init__(
        self,
        config_dir: str = "configs",
        cameras_config_path: Optional[str] = None,
        floor_layout_config_path: Optional[str] = None,
    ):
        self.config_dir = Path(config_dir)
        self.logger = get_logger("config")
        self._cameras_config_override: Optional[Path] = (
            Path(cameras_config_path) if cameras_config_path else None
        )
        self._floor_layout_config_override: Optional[Path] = (
            Path(floor_layout_config_path) if floor_layout_config_path else None
        )
        self._env_config: Optional[Dict[str, Any]] = None
        self._camera_config: Optional[Dict[str, Any]] = None
        self._floor_layout_config: Optional[Dict[str, Any]] = None
        self._fusion_config: Optional[Dict[str, Any]] = None

    def set_cameras_config_path(self, path: Optional[str]) -> None:
        """Override camera YAML path and clear cached camera/fusion configs."""
        self._cameras_config_override = Path(path) if path else None
        self._camera_config = None
        self._fusion_config = None

    def set_floor_layout_config_path(self, path: Optional[str]) -> None:
        """Override floor layout YAML path and clear cached floor layout."""
        self._floor_layout_config_override = Path(path) if path else None
        self._floor_layout_config = None

    def _resolve_cameras_config_path(self) -> Path:
        if self._cameras_config_override is not None:
            return self._cameras_config_override
        env_path = (os.getenv("CAMERAS_CONFIG") or "").strip()
        if env_path:
            return Path(env_path)
        return self.config_dir / "cameras_enhanced.yaml"

    def _resolve_floor_layout_config_path(self) -> Path:
        if self._floor_layout_config_override is not None:
            return self._floor_layout_config_override
        env_path = (os.getenv("FLOOR_LAYOUT_CONFIG") or "").strip()
        if env_path:
            return Path(env_path)
        return self.config_dir / "floor_layout.yaml"
    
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
            config_path = self._resolve_cameras_config_path()
            if not config_path.exists():
                self.logger.error(f"摄像头配置文件不存在: {config_path}")
                return {"cameras": {}}
            loaded = load_config(str(config_path)) or {}
            self._camera_config = _expand_camera_urls(loaded)
        return self._camera_config
    
    @property
    def floor_layout_config(self) -> Dict[str, Any]:
        """获取楼层布局配置"""
        if self._floor_layout_config is None:
            layout_path = self._resolve_floor_layout_config_path()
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
