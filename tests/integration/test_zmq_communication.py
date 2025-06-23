#!/usr/bin/env python3
"""测试修复后的ZMQ通信架构"""

import asyncio
import time
import sys
import signal
import threading
from pathlib import Path
from typing import Dict, List

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from mall_flow.comm.zmq_proxy import ZMQProxyService
from mall_flow.ingest.cam_ingest import CameraIngestor
from mall_flow.detect.yolo import PersonDetector
from mall_flow.track.bytetrack import MultiCameraTracker
from mall_flow.api.main import APIGateway
from mall_flow.utils import setup_logging, config_manager, get_logger


class ZMQCommunicationTest:
    """ZMQ通信测试器"""
    
    def __init__(self):
        self.logger = get_logger("zmq_test")
        
        # 组件实例
        self.proxy_service: ZMQProxyService = None
        self.ingestor: CameraIngestor = None
        self.detector: PersonDetector = None
        self.tracker: MultiCameraTracker = None
        self.api_gateway: APIGateway = None
        
        # 控制标志
        self.running = False
        self.test_results: Dict[str, bool] = {}
        
    def start_proxy(self) -> bool:
        """启动ZMQ代理"""
        try:
            self.logger.info("启动ZMQ代理服务...")
            self.proxy_service = ZMQProxyService()
            
            # 在单独线程中启动代理
            proxy_thread = threading.Thread(
                target=self.proxy_service.start_service,
                daemon=True
            )
            proxy_thread.start()
            
            # 等待代理启动
            time.sleep(2.0)
            
            if self.proxy_service.proxy and self.proxy_service.proxy.running:
                self.logger.info("✅ ZMQ代理启动成功")
                return True
            else:
                self.logger.error("❌ ZMQ代理启动失败")
                return False
                
        except Exception as e:
            self.logger.error(f"❌ ZMQ代理启动异常: {e}")
            return False
    
    def start_ingestor(self) -> bool:
        """启动摄像头采集器"""
        try:
            self.logger.info("启动摄像头采集器...")
            env_config = config_manager.env_config
            
            self.ingestor = CameraIngestor(
                zmq_frontend_uri=env_config.get("zmq_frontend_uri", "ipc:///tmp/mall_frontend.zmq")
            )
            
            self.ingestor.start()
            time.sleep(1.0)
            
            if self.ingestor.running:
                self.logger.info("✅ 摄像头采集器启动成功")
                return True
            else:
                self.logger.error("❌ 摄像头采集器启动失败")
                return False
                
        except Exception as e:
            self.logger.error(f"❌ 摄像头采集器启动异常: {e}")
            return False
    
    def start_detector(self) -> bool:
        """启动人体检测器"""
        try:
            self.logger.info("启动人体检测器...")
            env_config = config_manager.env_config
            
            self.detector = PersonDetector(
                device=env_config.get("torch_device", "cpu"),
                zmq_backend_uri=env_config.get("zmq_backend_uri", "ipc:///tmp/mall_backend.zmq"),
                zmq_frontend_uri=env_config.get("zmq_frontend_uri", "ipc:///tmp/mall_frontend.zmq")
            )
            
            self.detector.start()
            time.sleep(1.0)
            
            if self.detector.running:
                self.logger.info("✅ 人体检测器启动成功")
                return True
            else:
                self.logger.error("❌ 人体检测器启动失败")
                return False
                
        except Exception as e:
            self.logger.error(f"❌ 人体检测器启动异常: {e}")
            return False
    
    def start_tracker(self) -> bool:
        """启动跟踪器"""
        try:
            self.logger.info("启动跟踪器...")
            env_config = config_manager.env_config
            
            self.tracker = MultiCameraTracker(
                zmq_backend_uri=env_config.get("zmq_backend_uri", "ipc:///tmp/mall_backend.zmq"),
                zmq_frontend_uri=env_config.get("zmq_frontend_uri", "ipc:///tmp/mall_frontend.zmq")
            )
            
            self.tracker.start()
            time.sleep(1.0)
            
            if self.tracker.running:
                self.logger.info("✅ 跟踪器启动成功")
                return True
            else:
                self.logger.error("❌ 跟踪器启动失败")
                return False
                
        except Exception as e:
            self.logger.error(f"❌ 跟踪器启动异常: {e}")
            return False
    
    def start_api_gateway(self) -> bool:
        """启动API网关"""
        try:
            self.logger.info("启动API网关...")
            env_config = config_manager.env_config
            
            self.api_gateway = APIGateway(
                zmq_backend_uri=env_config.get("zmq_backend_uri", "ipc:///tmp/mall_backend.zmq")
            )
            
            self.api_gateway.start()
            time.sleep(1.0)
            
            if self.api_gateway.running:
                self.logger.info("✅ API网关启动成功")
                return True
            else:
                self.logger.error("❌ API网关启动失败")
                return False
                
        except Exception as e:
            self.logger.error(f"❌ API网关启动异常: {e}")
            return False
    
    def monitor_communication(self, duration: float = 30.0) -> Dict[str, int]:
        """监控通信状态"""
        self.logger.info(f"监控通信状态 {duration} 秒...")
        
        stats = {
            "proxy_messages": 0,
            "api_messages": 0,
            "frames_sent": 0,
            "detections_sent": 0,
            "tracks_sent": 0
        }
        
        start_time = time.time()
        
        while time.time() - start_time < duration:
            # 获取代理统计
            if self.proxy_service and self.proxy_service.proxy:
                proxy_stats = self.proxy_service.proxy.get_stats()
                stats["proxy_messages"] = proxy_stats.get("message_count", 0)
            
            # 获取API网关统计
            if self.api_gateway:
                api_stats = self.api_gateway.get_stats()
                stats["api_messages"] = api_stats.get("total_messages_received", 0)
            
            # 每5秒输出一次统计
            if int(time.time() - start_time) % 5 == 0:
                self.logger.info(f"通信统计: {stats}")
            
            time.sleep(1.0)
        
        return stats
    
    def stop_all_components(self) -> None:
        """停止所有组件"""
        self.logger.info("停止所有组件...")
        
        components = [
            ("API网关", self.api_gateway),
            ("跟踪器", self.tracker), 
            ("检测器", self.detector),
            ("采集器", self.ingestor),
            ("代理服务", self.proxy_service)
        ]
        
        for name, component in components:
            if component:
                try:
                    if hasattr(component, 'stop'):
                        component.stop()
                    elif hasattr(component, 'stop_service'):
                        component.stop_service()
                    self.logger.info(f"✅ {name}已停止")
                except Exception as e:
                    self.logger.error(f"❌ 停止{name}失败: {e}")
    
    def run_test(self) -> bool:
        """运行完整测试"""
        self.logger.info("=" * 60)
        self.logger.info("开始ZMQ通信架构测试")
        self.logger.info("=" * 60)
        
        try:
            # 按顺序启动组件
            test_steps = [
                ("代理服务", self.start_proxy),
                ("摄像头采集", self.start_ingestor),
                ("人体检测", self.start_detector),
                ("目标跟踪", self.start_tracker),
                ("API网关", self.start_api_gateway)
            ]
            
            success_count = 0
            for step_name, step_func in test_steps:
                self.test_results[step_name] = step_func()
                if self.test_results[step_name]:
                    success_count += 1
                time.sleep(2.0)  # 组件启动间隔
            
            self.logger.info(f"组件启动完成: {success_count}/{len(test_steps)}")
            
            if success_count == len(test_steps):
                # 监控通信
                communication_stats = self.monitor_communication(30.0)
                
                # 评估测试结果
                test_passed = (
                    communication_stats["proxy_messages"] > 0 and
                    communication_stats["api_messages"] > 0
                )
                
                if test_passed:
                    self.logger.info("🎉 ZMQ通信测试成功!")
                    self.logger.info(f"通信统计: {communication_stats}")
                else:
                    self.logger.error("❌ ZMQ通信测试失败 - 没有检测到消息流")
                
                return test_passed
            else:
                self.logger.error("❌ 组件启动不完整，测试失败")
                return False
                
        except KeyboardInterrupt:
            self.logger.info("接收到中断信号，停止测试")
            return False
        except Exception as e:
            self.logger.error(f"测试异常: {e}")
            return False
        finally:
            self.stop_all_components()
    
    def print_test_summary(self) -> None:
        """打印测试总结"""
        self.logger.info("=" * 60)
        self.logger.info("测试总结")
        self.logger.info("=" * 60)
        
        for component, result in self.test_results.items():
            status = "✅ 成功" if result else "❌ 失败"
            self.logger.info(f"{component}: {status}")
        
        success_rate = sum(self.test_results.values()) / len(self.test_results) * 100
        self.logger.info(f"总体成功率: {success_rate:.1f}%")


def main():
    """主函数"""
    # 设置日志
    env_config = config_manager.env_config
    setup_logging(env_config.get("log_level", "INFO"))
    
    # 创建测试器
    tester = ZMQCommunicationTest()
    
    # 设置信号处理
    def signal_handler(signum, frame):
        print(f"\n接收到信号 {signum}")
        tester.stop_all_components()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # 运行测试
    success = tester.run_test()
    
    # 打印总结
    tester.print_test_summary()
    
    # 退出
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()