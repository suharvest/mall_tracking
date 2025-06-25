#!/usr/bin/env python3
"""简化的MPS vs CPU性能测试"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import os
import sys

# 动态获取项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)
from mall_flow.reid.torchreid_extractor import TorchReidExtractor

def test_performance():
    """比较MPS和CPU性能"""
    
    # 测试图像
    test_image = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)
    test_bbox = (50, 50, 200, 350)
    
    results = {}
    
    for device in ["cpu", "mps"]:
        print(f"\n🔧 测试设备: {device}")
        
        try:
            # 创建提取器
            extractor = TorchReidExtractor(model_name="osnet_x0_5", device=device)
            model_info = extractor.get_model_info()
            print(f"模型设备: {model_info['device']}")
            
            # 预热
            print("预热中...")
            for _ in range(3):
                extractor.extract_from_bbox(test_image, test_bbox)
            
            # 性能测试
            print("性能测试中...")
            times = []
            num_tests = 20
            
            for i in range(num_tests):
                start = time.time()
                feature = extractor.extract_from_bbox(test_image, test_bbox)
                elapsed = (time.time() - start) * 1000
                times.append(elapsed)
                
                if i % 5 == 0:
                    print(f"  第{i+1}次: {elapsed:.1f}ms")
            
            avg_time = np.mean(times)
            std_time = np.std(times)
            min_time = np.min(times)
            max_time = np.max(times)
            
            print(f"📊 {device.upper()} 结果:")
            print(f"  平均时间: {avg_time:.1f}ms (±{std_time:.1f})")
            print(f"  最快/最慢: {min_time:.1f}ms / {max_time:.1f}ms")
            print(f"  等效FPS: {1000/avg_time:.1f}")
            
            results[device] = {
                "avg_time": avg_time,
                "std_time": std_time,
                "min_time": min_time,
                "max_time": max_time,
                "fps": 1000/avg_time
            }
            
        except Exception as e:
            print(f"❌ {device} 测试失败: {e}")
            results[device] = None
    
    # 对比结果
    if "cpu" in results and "mps" in results and results["cpu"] and results["mps"]:
        cpu_time = results["cpu"]["avg_time"]
        mps_time = results["mps"]["avg_time"]
        speedup = cpu_time / mps_time
        
        print(f"\n📈 性能对比:")
        print(f"CPU平均时间: {cpu_time:.1f}ms")
        print(f"MPS平均时间: {mps_time:.1f}ms")
        print(f"MPS加速比: {speedup:.2f}x")
        
        if speedup > 1.2:
            print("✅ 建议使用MPS (显著性能提升)")
            return "mps"
        elif speedup > 0.8:
            print("⚠️ MPS和CPU性能相近")
            return "either"
        else:
            print("🐌 MPS比CPU慢，建议使用CPU")
            return "cpu"
    else:
        print("❌ 无法完成对比测试")
        return "error"

if __name__ == "__main__":
    result = test_performance()
    print(f"\n最终建议: {result}")