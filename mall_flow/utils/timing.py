"""时间和性能测量工具"""

import time
from collections import deque
from typing import Deque, Optional


class Timer:
    """简单的计时器"""
    
    def __init__(self) -> None:
        self._start_time: Optional[float] = None
        self._end_time: Optional[float] = None
    
    def start(self) -> "Timer":
        """开始计时"""
        self._start_time = time.perf_counter()
        self._end_time = None
        return self
    
    def stop(self) -> float:
        """停止计时，返回耗时（毫秒）"""
        if self._start_time is None:
            raise RuntimeError("计时器未启动")
        
        self._end_time = time.perf_counter()
        return self.elapsed_ms
    
    @property
    def elapsed_ms(self) -> float:
        """获取耗时（毫秒）"""
        if self._start_time is None:
            raise RuntimeError("计时器未启动")
        
        end_time = self._end_time or time.perf_counter()
        return (end_time - self._start_time) * 1000
    
    def __enter__(self) -> "Timer":
        """上下文管理器入口"""
        return self.start()
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """上下文管理器出口"""
        self.stop()


class FPSCounter:
    """FPS计数器"""
    
    def __init__(self, window_size: int = 30):
        """
        Args:
            window_size: 计算FPS的时间窗口大小
        """
        self.window_size = window_size
        self.timestamps: Deque[float] = deque(maxlen=window_size)
        self.last_update = time.time()
    
    def tick(self) -> None:
        """记录一帧"""
        current_time = time.time()
        self.timestamps.append(current_time)
        self.last_update = current_time
    
    @property
    def fps(self) -> float:
        """获取当前FPS"""
        if len(self.timestamps) < 2:
            return 0.0
        
        time_span = self.timestamps[-1] - self.timestamps[0]
        if time_span == 0:
            return 0.0
        
        return (len(self.timestamps) - 1) / time_span
    
    @property
    def avg_fps(self) -> float:
        """获取平均FPS"""
        return self.fps
    
    @property
    def frame_count(self) -> int:
        """获取帧数"""
        return len(self.timestamps)
    
    def reset(self) -> None:
        """重置计数器"""
        self.timestamps.clear()
        self.last_update = time.time()
    
    def is_stale(self, timeout: float = 5.0) -> bool:
        """检查是否长时间未更新"""
        return time.time() - self.last_update > timeout


class PerformanceMonitor:
    """性能监控器"""
    
    def __init__(self):
        self.timers = {}
        self.counters = {}
    
    def get_timer(self, name: str) -> Timer:
        """获取计时器"""
        if name not in self.timers:
            self.timers[name] = Timer()
        return self.timers[name]
    
    def get_counter(self, name: str, window_size: int = 30) -> FPSCounter:
        """获取FPS计数器"""
        if name not in self.counters:
            self.counters[name] = FPSCounter(window_size)
        return self.counters[name]
    
    def time_it(self, name: str):
        """装饰器：测量函数执行时间"""
        def decorator(func):
            def wrapper(*args, **kwargs):
                timer = self.get_timer(name)
                timer.start()
                try:
                    result = func(*args, **kwargs)
                    return result
                finally:
                    timer.stop()
            return wrapper
        return decorator
    
    def get_stats(self) -> dict:
        """获取性能统计"""
        stats = {}
        
        # 计时器统计
        for name, timer in self.timers.items():
            if timer._start_time is not None:
                stats[f"{name}_ms"] = timer.elapsed_ms
        
        # FPS统计
        for name, counter in self.counters.items():
            stats[f"{name}_fps"] = counter.fps
            stats[f"{name}_frames"] = counter.frame_count
            stats[f"{name}_stale"] = counter.is_stale()
        
        return stats


# 全局性能监控器实例
perf_monitor = PerformanceMonitor()
