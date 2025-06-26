#!/usr/bin/env python3
"""性能对比测试 - 异步流水线 vs 多进程架构"""

import asyncio
import time
import psutil
import statistics
import sys
import subprocess
from pathlib import Path
from typing import Dict, List, Any
import json

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from mall_flow.utils import setup_logging, get_logger


class PerformanceMonitor:
    """性能监控器"""
    
    def __init__(self, name: str):
        self.name = name
        self.logger = get_logger(f"perf_{name}")
        self.process = psutil.Process()
        
        # 指标收集
        self.cpu_usage: List[float] = []
        self.memory_usage: List[float] = []
        self.fps_measurements: List[float] = []
        self.latency_measurements: List[float] = []
        
        self.start_time = time.time()
        self.frame_count = 0
        self.last_frame_time = time.time()
    
    def record_frame(self):
        """记录帧处理"""
        self.frame_count += 1
        current_time = time.time()
        
        # 计算FPS（每10帧）
        if self.frame_count % 10 == 0:
            fps = 10 / (current_time - self.last_frame_time)
            self.fps_measurements.append(fps)
            self.last_frame_time = current_time
    
    def record_latency(self, latency_ms: float):
        """记录延迟"""
        self.latency_measurements.append(latency_ms)
    
    def sample_resources(self):
        """采样系统资源"""
        try:
            # CPU使用率（当前进程）
            cpu_percent = self.process.cpu_percent(interval=0.1)
            self.cpu_usage.append(cpu_percent)
            
            # 内存使用（MB）
            memory_mb = self.process.memory_info().rss / 1024 / 1024
            self.memory_usage.append(memory_mb)
            
        except Exception as e:
            self.logger.error(f"资源采样失败: {e}")
    
    def get_summary(self) -> Dict[str, Any]:
        """获取性能摘要"""
        elapsed_time = time.time() - self.start_time
        
        return {
            "name": self.name,
            "elapsed_time": elapsed_time,
            "total_frames": self.frame_count,
            "avg_fps": statistics.mean(self.fps_measurements) if self.fps_measurements else 0,
            "max_fps": max(self.fps_measurements) if self.fps_measurements else 0,
            "min_fps": min(self.fps_measurements) if self.fps_measurements else 0,
            "avg_cpu": statistics.mean(self.cpu_usage) if self.cpu_usage else 0,
            "max_cpu": max(self.cpu_usage) if self.cpu_usage else 0,
            "avg_memory_mb": statistics.mean(self.memory_usage) if self.memory_usage else 0,
            "max_memory_mb": max(self.memory_usage) if self.memory_usage else 0,
            "avg_latency_ms": statistics.mean(self.latency_measurements) if self.latency_measurements else 0,
            "p95_latency_ms": sorted(self.latency_measurements)[int(len(self.latency_measurements) * 0.95)] if self.latency_measurements else 0,
            "api_success_count": getattr(self, 'api_success_count', 0),
            "api_error_count": getattr(self, 'api_error_count', 0),
            "samples": {
                "cpu": len(self.cpu_usage),
                "memory": len(self.memory_usage),
                "fps": len(self.fps_measurements),
                "latency": len(self.latency_measurements)
            }
        }


async def test_async_pipeline(duration: int = 60) -> Dict[str, Any]:
    """测试异步流水线性能"""
    logger = get_logger("test_async")
    logger.info("🚀 开始测试异步流水线")
    
    monitor = PerformanceMonitor("async_pipeline")
    
    # 启动异步流水线
    process = subprocess.Popen(
        ["uv", "run", "python", "run_pipeline.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    # 等待启动并验证连接
    await asyncio.sleep(8)  # 给更多时间启动
    
    # 验证API可用性
    max_retries = 10
    api_ready = False
    for i in range(max_retries):
        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.get("http://127.0.0.1:8000/healthz") as resp:
                    if resp.status == 200:
                        api_ready = True
                        logger.info("API服务已就绪")
                        break
        except:
            pass
        await asyncio.sleep(1)
    
    if not api_ready:
        logger.warning("API服务未就绪，但继续测试")
    
    try:
        # 性能监控
        start_time = time.time()
        last_sample_time = start_time
        
        while time.time() - start_time < duration:
            current_time = time.time()
            
            # 资源采样（每秒一次）
            if current_time - last_sample_time >= 1.0:
                monitor.sample_resources()
                last_sample_time = current_time
            
            # 模拟API请求测试延迟
            request_start = time.time()
            try:
                import aiohttp
                async with aiohttp.ClientSession() as session:
                    async with session.get("http://127.0.0.1:8000/api/stats", timeout=aiohttp.ClientTimeout(total=2)) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            monitor.record_frame()
                            
                            # 计算端到端延迟
                            latency_ms = (time.time() - request_start) * 1000
                            monitor.record_latency(latency_ms)
                            
                            # 记录API调用成功
                            if hasattr(monitor, 'api_success_count'):
                                monitor.api_success_count += 1
                            else:
                                monitor.api_success_count = 1
            except Exception as e:
                # 记录API调用失败
                if hasattr(monitor, 'api_error_count'):
                    monitor.api_error_count += 1
                else:
                    monitor.api_error_count = 1
            
            await asyncio.sleep(0.1)  # 10Hz测试频率
        
        # 获取最终统计
        summary = monitor.get_summary()
        
    finally:
        # 停止流水线
        try:
            process.terminate()
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            logger.warning("进程未正常停止，强制终止")
            process.kill()
            process.wait()
    
    logger.info(f"✅ 异步流水线测试完成")
    return summary


async def test_multiprocess_pipeline(duration: int = 60) -> Dict[str, Any]:
    """测试多进程流水线性能"""
    logger = get_logger("test_multiprocess")
    logger.info("🚀 开始测试多进程流水线")
    
    monitor = PerformanceMonitor("multiprocess_pipeline")
    
    # 启动多进程流水线
    process = subprocess.Popen(
        ["python", "run_all.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    # 等待启动并验证连接
    await asyncio.sleep(15)  # 多进程启动较慢
    
    # 验证API可用性
    max_retries = 15
    api_ready = False
    for i in range(max_retries):
        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.get("http://127.0.0.1:8000/healthz") as resp:
                    if resp.status == 200:
                        api_ready = True
                        logger.info("多进程API服务已就绪")
                        break
        except:
            pass
        await asyncio.sleep(1)
    
    if not api_ready:
        logger.warning("多进程API服务未就绪，但继续测试")
    
    try:
        # 性能监控
        start_time = time.time()
        last_sample_time = start_time
        
        while time.time() - start_time < duration:
            current_time = time.time()
            
            # 资源采样（每秒一次）
            if current_time - last_sample_time >= 1.0:
                # 采样所有相关进程
                total_cpu = 0
                total_memory = 0
                
                for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                    try:
                        cmdline = proc.info.get('cmdline', [])
                        if cmdline and any('mall_flow' in str(arg) for arg in cmdline):
                            total_cpu += proc.cpu_percent(interval=0.1)
                            total_memory += proc.memory_info().rss / 1024 / 1024
                    except:
                        pass
                
                monitor.cpu_usage.append(total_cpu)
                monitor.memory_usage.append(total_memory)
                last_sample_time = current_time
            
            # 测试API延迟
            request_start = time.time()
            try:
                import aiohttp
                async with aiohttp.ClientSession() as session:
                    async with session.get("http://127.0.0.1:8000/api/stats", timeout=aiohttp.ClientTimeout(total=2)) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            monitor.record_frame()
                            
                            # 计算端到端延迟
                            latency_ms = (time.time() - request_start) * 1000
                            monitor.record_latency(latency_ms)
                            
                            # 记录API调用成功
                            if hasattr(monitor, 'api_success_count'):
                                monitor.api_success_count += 1
                            else:
                                monitor.api_success_count = 1
            except Exception as e:
                # 记录API调用失败
                if hasattr(monitor, 'api_error_count'):
                    monitor.api_error_count += 1
                else:
                    monitor.api_error_count = 1
            
            await asyncio.sleep(0.1)  # 10Hz测试频率
        
        # 获取最终统计
        summary = monitor.get_summary()
        
    finally:
        # 停止流水线
        try:
            process.terminate()
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            logger.warning("进程未正常停止，强制终止")
            process.kill()
            process.wait()
    
    logger.info(f"✅ 多进程流水线测试完成")
    return summary


def print_comparison(async_result: Dict, multiprocess_result: Dict):
    """打印性能对比结果"""
    logger = get_logger("comparison")
    
    print("\n" + "=" * 80)
    print("🏁 性能对比结果")
    print("=" * 80)
    
    # 表格打印
    metrics = [
        ("平均FPS", "avg_fps", "%.2f"),
        ("最大FPS", "max_fps", "%.2f"),
        ("最小FPS", "min_fps", "%.2f"),
        ("平均CPU使用率 (%)", "avg_cpu", "%.1f"),
        ("最大CPU使用率 (%)", "max_cpu", "%.1f"),
        ("平均内存使用 (MB)", "avg_memory_mb", "%.1f"),
        ("最大内存使用 (MB)", "max_memory_mb", "%.1f"),
        ("平均延迟 (ms)", "avg_latency_ms", "%.2f"),
        ("P95延迟 (ms)", "p95_latency_ms", "%.2f"),
    ]
    
    print(f"{'指标':<20} {'异步流水线':>15} {'多进程架构':>15} {'改进':>10}")
    print("-" * 60)
    
    # 首先显示API连接状态
    async_api_success = async_result.get("api_success_count", 0)
    async_api_error = async_result.get("api_error_count", 0)
    multi_api_success = multiprocess_result.get("api_success_count", 0)
    multi_api_error = multiprocess_result.get("api_error_count", 0)
    
    print(f"{'API成功调用数':<20} {async_api_success:>15} {multi_api_success:>15}")
    print(f"{'API失败调用数':<20} {async_api_error:>15} {multi_api_error:>15}")
    print("-" * 60)
    
    for name, key, fmt in metrics:
        async_val = async_result.get(key, 0)
        multi_val = multiprocess_result.get(key, 0)
        
        if multi_val > 0:
            if key in ["avg_cpu", "max_cpu", "avg_memory_mb", "max_memory_mb", "avg_latency_ms", "p95_latency_ms"]:
                # 这些指标越小越好
                improvement = ((multi_val - async_val) / multi_val) * 100
                symbol = "↓"
            else:
                # FPS越大越好
                improvement = ((async_val - multi_val) / multi_val) * 100
                symbol = "↑"
        else:
            improvement = 0
            symbol = ""
        
        print(f"{name:<20} {fmt % async_val:>15} {fmt % multi_val:>15} "
              f"{improvement:>8.1f}% {symbol}")
    
    print("\n" + "=" * 80)
    
    # 检查是否达到目标
    print("\n🎯 目标达成情况:")
    print("-" * 40)
    
    targets = [
        ("端到端延迟 ≤ 80ms", async_result.get("avg_latency_ms", 0) <= 80),
        ("CPU占用 ≤ 400%", async_result.get("avg_cpu", 0) <= 400),
        ("内存占用 ≤ 4GB", async_result.get("avg_memory_mb", 0) <= 4096),
    ]
    
    for target, achieved in targets:
        status = "✅" if achieved else "❌"
        print(f"{status} {target}")
    
    # 保存结果
    results = {
        "timestamp": time.time(),
        "async_pipeline": async_result,
        "multiprocess_pipeline": multiprocess_result
    }
    
    with open("perf_comparison_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n📊 详细结果已保存到: perf_comparison_results.json")


async def main():
    """主测试函数"""
    setup_logging("INFO")
    logger = get_logger("main")
    
    logger.info("🧪 开始性能对比测试")
    logger.info("=" * 50)
    
    # 测试时长（秒）
    test_duration = 30  # 为了快速测试，使用30秒
    
    # 测试异步流水线
    logger.info(f"\n📌 测试1: 异步流水线 ({test_duration}秒)")
    async_result = await test_async_pipeline(test_duration)
    
    # 等待一下，让系统恢复
    logger.info("\n⏳ 等待系统恢复...")
    await asyncio.sleep(5)
    
    # 测试多进程流水线
    logger.info(f"\n📌 测试2: 多进程架构 ({test_duration}秒)")
    multiprocess_result = await test_multiprocess_pipeline(test_duration)
    
    # 打印对比结果
    print_comparison(async_result, multiprocess_result)


if __name__ == "__main__":
    asyncio.run(main())