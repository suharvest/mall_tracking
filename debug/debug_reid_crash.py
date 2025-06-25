#!/usr/bin/env python3
"""深度诊断ReID模块的segmentation fault问题"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import time
import threading
import signal
import psutil
import traceback
import gc
from pathlib import Path
import numpy as np
import torch

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from mall_flow.utils import get_logger
from mall_flow.reid.service import ReIDService

class ReIDCrashDiagnostic:
    """ReID崩溃诊断器"""
    
    def __init__(self):
        self.logger = get_logger("reid_crash_diagnostic")
        self.start_time = time.time()
        self.memory_samples = []
        self.thread_samples = []
        self.crash_detected = False
        
    def monitor_resources(self, interval=1.0):
        """监控系统资源"""
        process = psutil.Process()
        
        while not self.crash_detected:
            try:
                # 内存使用
                memory_info = process.memory_info()
                memory_percent = process.memory_percent()
                
                # 线程数
                thread_count = process.num_threads()
                
                # CPU使用率
                cpu_percent = process.cpu_percent()
                
                sample = {
                    'time': time.time() - self.start_time,
                    'rss_mb': memory_info.rss / 1024 / 1024,
                    'vms_mb': memory_info.vms / 1024 / 1024,
                    'memory_percent': memory_percent,
                    'thread_count': thread_count,
                    'cpu_percent': cpu_percent
                }
                
                self.memory_samples.append(sample)
                
                # 检查异常情况
                if memory_percent > 80:
                    self.logger.warning(f"⚠️ 内存使用率过高: {memory_percent:.1f}%")
                
                if thread_count > 50:
                    self.logger.warning(f"⚠️ 线程数过多: {thread_count}")
                
                # 每10秒报告一次
                if len(self.memory_samples) % 10 == 0:
                    self.logger.info(f"📊 资源状态 - 内存: {memory_percent:.1f}%, 线程: {thread_count}, CPU: {cpu_percent:.1f}%")
                
                time.sleep(interval)
                
            except Exception as e:
                self.logger.error(f"资源监控异常: {e}")
                break
    
    def test_torchreid_stability(self):
        """测试TorchReid的稳定性"""
        self.logger.info("🔬 开始TorchReid稳定性测试...")
        
        try:
            from mall_flow.reid.torchreid_extractor import TorchReidExtractor
            
            extractor = TorchReidExtractor(model_name="osnet_x0_5", device="cpu")
            
            # 测试多次特征提取
            test_image = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)
            test_bbox = (50, 50, 200, 350)
            
            for i in range(100):
                feature = extractor.extract_from_bbox(test_image, test_bbox)
                
                if i % 20 == 0:
                    self.logger.info(f"  TorchReid测试进度: {i+1}/100")
                    # 强制垃圾回收
                    gc.collect()
                    
            self.logger.info("✅ TorchReid稳定性测试通过")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ TorchReid稳定性测试失败: {e}")
            traceback.print_exc()
            return False
    
    def test_faiss_stability(self):
        """测试Faiss的稳定性"""
        self.logger.info("🔬 开始Faiss稳定性测试...")
        
        try:
            import faiss
            
            # 测试不同类型的索引
            for index_type in ["Flat", "HNSW"]:
                self.logger.info(f"  测试{index_type}索引...")
                
                if index_type == "Flat":
                    index = faiss.IndexFlatIP(512)
                else:
                    index = faiss.IndexHNSWFlat(512, 16)
                    index.hnsw.efConstruction = 64
                    index.hnsw.efSearch = 32
                
                # 添加和搜索向量
                for i in range(50):
                    vectors = np.random.random((10, 512)).astype(np.float32)
                    index.add(vectors)
                    
                    query = np.random.random((1, 512)).astype(np.float32)
                    distances, indices = index.search(query, 5)
                    
                    if i % 10 == 0:
                        self.logger.info(f"    {index_type}测试进度: {i+1}/50, 索引大小: {index.ntotal}")
                
                # 清理
                del index
                gc.collect()
            
            self.logger.info("✅ Faiss稳定性测试通过")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Faiss稳定性测试失败: {e}")
            traceback.print_exc()
            return False
    
    def test_zmq_stability(self):
        """测试ZMQ通信稳定性"""
        self.logger.info("🔬 开始ZMQ稳定性测试...")
        
        try:
            import zmq
            import msgpack
            
            context = zmq.Context()
            
            # 测试多次创建和销毁socket
            for i in range(50):
                socket = context.socket(zmq.PUB)
                socket.close()
                
                if i % 10 == 0:
                    self.logger.info(f"  ZMQ测试进度: {i+1}/50")
            
            context.term()
            
            self.logger.info("✅ ZMQ稳定性测试通过")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ ZMQ稳定性测试失败: {e}")
            traceback.print_exc()
            return False
    
    def test_reid_service_isolation(self):
        """隔离测试ReID服务"""
        self.logger.info("🔬 开始ReID服务隔离测试...")
        
        try:
            # 模拟ReID服务的核心逻辑，但不启动完整服务
            from mall_flow.reid.torchreid_extractor import TorchReidExtractor
            from mall_flow.reid.service import FaissIndex, GlobalTracker
            
            # 创建组件
            extractor = TorchReidExtractor(model_name="osnet_x0_5", device="cpu")
            faiss_index = FaissIndex()
            global_tracker = GlobalTracker()
            
            self.logger.info("  ReID组件创建成功")
            
            # 模拟处理循环
            for i in range(200):
                # 模拟特征提取
                test_image = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)
                test_bbox = (50 + i % 50, 50 + i % 50, 200 + i % 50, 350 + i % 50)
                
                feature = extractor.extract_from_bbox(test_image, test_bbox)
                
                # 模拟全局追踪
                global_id = global_tracker.associate_track(
                    camera_id=f"cam_{i % 3}",
                    local_track_id=i % 10,
                    feature=feature,
                    position=(100 + i % 100, 200 + i % 100),
                    timestamp=time.time(),
                    faiss_index=faiss_index
                )
                
                if i % 50 == 0:
                    self.logger.info(f"  ReID处理进度: {i+1}/200, 全局轨迹数: {len(global_tracker.global_tracks)}")
                    # 清理过期轨迹
                    global_tracker.cleanup_old_tracks()
                    gc.collect()
            
            self.logger.info("✅ ReID服务隔离测试通过")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ ReID服务隔离测试失败: {e}")
            traceback.print_exc()
            return False
    
    def test_threading_stability(self):
        """测试多线程稳定性"""
        self.logger.info("🔬 开始多线程稳定性测试...")
        
        try:
            import threading
            import queue
            
            # 创建多个线程模拟ReID工作
            num_threads = 3
            work_queue = queue.Queue()
            results = []
            
            def worker():
                from mall_flow.reid.torchreid_extractor import TorchReidExtractor
                
                extractor = TorchReidExtractor(model_name="osnet_x0_5", device="cpu")
                
                while True:
                    try:
                        item = work_queue.get(timeout=1)
                        if item is None:
                            break
                        
                        # 模拟特征提取工作
                        test_image = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)
                        test_bbox = (50, 50, 200, 350)
                        feature = extractor.extract_from_bbox(test_image, test_bbox)
                        results.append(len(feature))
                        
                    except queue.Empty:
                        break
                    except Exception as e:
                        self.logger.error(f"工作线程异常: {e}")
                        break
                    finally:
                        work_queue.task_done()
            
            # 启动工作线程
            threads = []
            for i in range(num_threads):
                t = threading.Thread(target=worker)
                t.start()
                threads.append(t)
            
            # 添加工作任务
            for i in range(60):
                work_queue.put(i)
            
            # 等待完成
            work_queue.join()
            
            # 停止线程
            for _ in range(num_threads):
                work_queue.put(None)
            
            for t in threads:
                t.join(timeout=5)
            
            self.logger.info(f"✅ 多线程稳定性测试通过，处理了{len(results)}个任务")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ 多线程稳定性测试失败: {e}")
            traceback.print_exc()
            return False
    
    def run_comprehensive_test(self):
        """运行综合诊断测试"""
        self.logger.info("🚀 开始ReID模块综合诊断测试")
        
        # 启动资源监控
        monitor_thread = threading.Thread(target=self.monitor_resources, daemon=True)
        monitor_thread.start()
        
        tests = [
            ("TorchReid稳定性", self.test_torchreid_stability),
            ("Faiss稳定性", self.test_faiss_stability),
            ("ZMQ稳定性", self.test_zmq_stability),
            ("多线程稳定性", self.test_threading_stability),
            ("ReID服务隔离", self.test_reid_service_isolation),
        ]
        
        results = {}
        
        for test_name, test_func in tests:
            self.logger.info(f"\n{'='*50}")
            self.logger.info(f"🔍 执行测试: {test_name}")
            
            try:
                start_time = time.time()
                success = test_func()
                duration = time.time() - start_time
                
                results[test_name] = {
                    'success': success,
                    'duration': duration
                }
                
                status = "✅ 通过" if success else "❌ 失败"
                self.logger.info(f"{status} {test_name} (耗时: {duration:.1f}s)")
                
                if not success:
                    self.logger.error(f"测试 {test_name} 失败，可能是崩溃原因")
                
            except Exception as e:
                self.logger.error(f"❌ 测试 {test_name} 执行异常: {e}")
                results[test_name] = {
                    'success': False,
                    'duration': 0,
                    'error': str(e)
                }
                traceback.print_exc()
        
        # 停止监控
        self.crash_detected = True
        
        # 汇总结果
        self.logger.info(f"\n{'='*50}")
        self.logger.info("📊 诊断结果汇总:")
        
        passed = 0
        failed = 0
        
        for test_name, result in results.items():
            status = "✅" if result['success'] else "❌"
            duration = result.get('duration', 0)
            self.logger.info(f"  {status} {test_name}: {duration:.1f}s")
            
            if result['success']:
                passed += 1
            else:
                failed += 1
                if 'error' in result:
                    self.logger.error(f"    错误: {result['error']}")
        
        self.logger.info(f"\n📈 测试统计: {passed}通过, {failed}失败")
        
        # 资源使用分析
        if self.memory_samples:
            max_memory = max(s['memory_percent'] for s in self.memory_samples)
            max_threads = max(s['thread_count'] for s in self.memory_samples)
            self.logger.info(f"📊 资源峰值: 内存{max_memory:.1f}%, 线程{max_threads}个")
        
        return failed == 0

def main():
    """主诊断函数"""
    diagnostic = ReIDCrashDiagnostic()
    
    try:
        success = diagnostic.run_comprehensive_test()
        
        if success:
            print("\n🎉 所有诊断测试通过，ReID模块组件级别正常")
            print("问题可能出现在:")
            print("1. 系统集成层面的内存/线程冲突")
            print("2. 长时间运行的内存泄漏累积")
            print("3. ZMQ消息处理的并发问题")
        else:
            print("\n❌ 发现组件级别问题，需要针对性修复")
        
        return success
        
    except KeyboardInterrupt:
        print("\n诊断被用户中断")
        return False
    except Exception as e:
        print(f"诊断过程异常: {e}")
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)