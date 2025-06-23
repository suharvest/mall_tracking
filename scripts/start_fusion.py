#!/usr/bin/env python3
"""启动融合服务脚本"""

import sys
import time
import signal
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from mall_flow.fusion.service import FusionService
from mall_flow.utils import setup_logging, get_logger


def main():
    """主函数"""
    setup_logging()
    logger = get_logger("start_fusion")
    
    print("🔗 Mall Flow 多摄像头融合服务")
    print("=" * 50)
    
    # 创建融合服务
    fusion_service = FusionService()
    
    # 信号处理
    def signal_handler(signum, frame):
        logger.info(f"收到信号 {signum}，正在停止融合服务...")
        fusion_service.stop()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        # 启动服务
        logger.info("正在启动多摄像头融合服务...")
        fusion_service.start()
        
        print("✅ 融合服务已启动")
        print("📊 实时统计:")
        print("   - 订阅主题: tracks.*")
        print("   - 发布主题: fusion.global_tracks")
        print("   - 融合间隔: 100ms")
        print("\n🔧 按 Ctrl+C 停止服务")
        
        # 定期显示统计信息
        last_stats_time = time.time()
        
        while fusion_service.running:
            time.sleep(5)  # 每5秒显示统计
            
            current_time = time.time()
            if current_time - last_stats_time >= 5:
                stats = fusion_service.get_stats()
                
                print(f"\n📈 [{time.strftime('%H:%M:%S')}] 融合统计:")
                print(f"   观测数: {stats['total_observations']}")
                print(f"   融合次数: {stats['total_fusions']}")
                print(f"   活跃轨迹: {stats['active_tracks']}")
                print(f"   观测速率: {stats['observations_per_second']:.1f}/s")
                print(f"   平均延迟: {stats['avg_fusion_time_ms']:.1f}ms")
                print(f"   队列大小: {stats['queue_size']}")
                
                last_stats_time = current_time
            
    except KeyboardInterrupt:
        logger.info("用户中断，正在停止服务...")
    except Exception as e:
        logger.error(f"服务运行错误: {e}", exc_info=True)
    finally:
        fusion_service.stop()
        print("\n🛑 融合服务已停止")


if __name__ == "__main__":
    main()