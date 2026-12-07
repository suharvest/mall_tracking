"""检测模块惰性导出：保证导入 LocalTracker 时不触发 torch/ultralytics 加载"""

__all__ = ["YOLODetector", "PersonDetector", "LocalTracker"]


def __getattr__(name: str):
    if name in ("YOLODetector", "PersonDetector"):
        from . import yolo
        return getattr(yolo, name)
    if name == "LocalTracker":
        from .local_tracker import LocalTracker
        return LocalTracker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
