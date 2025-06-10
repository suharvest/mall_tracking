"""日志工具模块"""

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union


class JSONFormatter(logging.Formatter):
    """JSON格式的日志格式化器"""
    
    def format(self, record: logging.LogRecord) -> str:
        log_entry: Dict[str, Any] = {
            "ts": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "mod": record.name,
            "msg": record.getMessage(),
        }
        
        # 添加额外的字段
        if hasattr(record, "cam"):
            log_entry["cam"] = getattr(record, "cam", None)
        if hasattr(record, "fps"):
            log_entry["fps"] = getattr(record, "fps", None)
        if hasattr(record, "queue_lag_ms"):
            log_entry["queue_lag_ms"] = getattr(record, "queue_lag_ms", None)
        if hasattr(record, "error_rate"):
            log_entry["error_rate"] = getattr(record, "error_rate", None)
            
        # 添加异常信息
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
            
        return json.dumps(log_entry, ensure_ascii=False)


def setup_logging(
    log_level: str = "INFO",
    log_dir: Optional[Union[str, Path]] = None,
    module_name: str = "mall_flow"
) -> None:
    """设置日志系统"""
    level = getattr(logging, log_level.upper())
    
    # 创建日志目录
    if log_dir is None:
        log_dir_path = Path("logs") / datetime.now().strftime("%Y-%m-%d")
    else:
        log_dir_path = Path(log_dir)
    
    log_dir_path.mkdir(parents=True, exist_ok=True)
    
    # 配置根日志器
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # 清除已有的处理器
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # JSON 文件处理器
    file_handler = logging.FileHandler(
        log_dir_path / f"{module_name}.log",
        encoding="utf-8"
    )
    file_handler.setFormatter(JSONFormatter())
    file_handler.setLevel(level)
    root_logger.addHandler(file_handler)
    
    # 控制台处理器（简化格式）
    console_handler = logging.StreamHandler(sys.stdout)
    console_formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    console_handler.setFormatter(console_formatter)
    console_handler.setLevel(level)
    root_logger.addHandler(console_handler)


def get_logger(name: str) -> logging.Logger:
    """获取指定名称的日志器"""
    return logging.getLogger(name)


class MetricsLogger:
    """性能指标日志器"""
    
    def __init__(self, module_name: str):
        self.logger = get_logger(module_name)
        self.module_name = module_name
    
    def log_fps(self, camera: str, fps: float, queue_lag_ms: float = 0) -> None:
        """记录FPS指标"""
        self.logger.info(
            "Performance metrics",
            extra={
                "cam": camera,
                "fps": fps,
                "queue_lag_ms": queue_lag_ms
            }
        )
    
    def log_error_rate(self, camera: str, error_rate: float) -> None:
        """记录错误率"""
        self.logger.warning(
            "Error rate alert",
            extra={
                "cam": camera,
                "error_rate": error_rate
            }
        )
    
    def log_detection(self, camera: str, detections: int, inference_ms: float) -> None:
        """记录检测指标"""
        self.logger.info(
            "Detection metrics",
            extra={
                "cam": camera,
                "detections": detections,
                "inference_ms": inference_ms
            }
        )
