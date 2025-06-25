#!/usr/bin/env python3
"""测试ReID模块在MPS设备上的性能和稳定性"""

import os
# 修复OpenMP库冲突
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import time
import numpy as np
import torch
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

import os
import sys

# 动态获取项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)
from mall_flow.utils import get_logger
from mall_flow.reid.torchreid_extractor import TorchReidExtractor

def test_mps_compatibility():
    """测试MPS设备兼容性"""
    logger = get_logger("mps_test")
    
    # 检查MPS可用性
    if not hasattr(torch.backends, 'mps') or not torch.backends.mps.is_available():
        logger.error("MPS不可用")
        return False
    
    logger.info("✅ MPS设备可用")
    return True

def test_torchreid_mps():
    """测试TorchReid在MPS上的工作"""
    logger = get_logger("torchreid_mps_test")
    
    try:
        # 创建MPS版本的提取器
        logger.info("创建MPS版本的TorchReid提取器...")
        extractor = TorchReidExtractor(
            model_name="osnet_x0_5",
            device="mps"
        )
        
        model_info = extractor.get_model_info()
        logger.info(f"模型信息: {model_info}")
        
        # 测试特征提取
        logger.info("测试特征提取...")
        
        # 创建测试图像
        test_image = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)
        test_bbox = (50, 50, 200, 350)
        
        # 提取特征
        start_time = time.time()
        feature = extractor.extract_from_bbox(test_image, test_bbox)
        extraction_time = (time.time() - start_time) * 1000
        
        # 验证结果
        assert feature.shape == (512,), f"特征维度错误: {feature.shape}"
        assert feature.dtype == np.float32, f"特征类型错误: {feature.dtype}"
        assert not np.allclose(feature, 0), "特征全为零"
        
        # 计算特征的变异性
        feature_std = np.std(feature)
        feature_norm = np.linalg.norm(feature)
        
        logger.info(f"✅ MPS特征提取成功:")
        logger.info(f"  - 提取时间: {extraction_time:.1f}ms")
        logger.info(f"  - 特征标准差: {feature_std:.4f}")
        logger.info(f"  - 特征范数: {feature_norm:.4f}")
        logger.info(f"  - 设备: {model_info['device']}")
        
        return True, extraction_time, feature_std
        
    except Exception as e:
        logger.error(f"❌ MPS测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False, 0, 0

def test_torchreid_cpu():
    """测试TorchReid在CPU上的工作（作为对比）"""
    logger = get_logger("torchreid_cpu_test")
    
    try:
        # 创建CPU版本的提取器
        logger.info("创建CPU版本的TorchReid提取器...")
        extractor = TorchReidExtractor(
            model_name="osnet_x0_5",
            device="cpu"
        )
        
        model_info = extractor.get_model_info()
        logger.info(f"模型信息: {model_info}")
        
        # 测试特征提取
        logger.info("测试特征提取...")
        
        # 创建测试图像
        test_image = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)
        test_bbox = (50, 50, 200, 350)
        
        # 提取特征
        start_time = time.time()
        feature = extractor.extract_from_bbox(test_image, test_bbox)
        extraction_time = (time.time() - start_time) * 1000
        
        # 验证结果
        assert feature.shape == (512,), f"特征维度错误: {feature.shape}"
        assert feature.dtype == np.float32, f"特征类型错误: {feature.dtype}"
        assert not np.allclose(feature, 0), "特征全为零"
        
        # 计算特征的变异性
        feature_std = np.std(feature)
        feature_norm = np.linalg.norm(feature)
        
        logger.info(f"✅ CPU特征提取成功:")
        logger.info(f"  - 提取时间: {extraction_time:.1f}ms")
        logger.info(f"  - 特征标准差: {feature_std:.4f}")
        logger.info(f"  - 特征范数: {feature_norm:.4f}")
        logger.info(f"  - 设备: {model_info['device']}")
        
        return True, extraction_time, feature_std
        
    except Exception as e:
        logger.error(f"❌ CPU测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False, 0, 0

def stress_test_mps():
    """MPS设备压力测试"""
    logger = get_logger("mps_stress_test")
    
    try:
        extractor = TorchReidExtractor(
            model_name="osnet_x0_5", 
            device="mps"
        )
        
        logger.info("开始MPS压力测试...")
        
        total_time = 0
        num_tests = 50
        
        for i in range(num_tests):
            # 创建随机测试图像
            test_image = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)
            test_bbox = (
                np.random.randint(0, 100),
                np.random.randint(0, 100), 
                np.random.randint(200, 300),
                np.random.randint(300, 400)
            )
            
            start_time = time.time()
            feature = extractor.extract_from_bbox(test_image, test_bbox)
            extraction_time = time.time() - start_time
            total_time += extraction_time
            
            # 验证特征质量
            if np.allclose(feature, 0) or np.std(feature) < 0.01:
                logger.warning(f"第{i+1}次测试特征质量可能有问题")
            
            if (i + 1) % 10 == 0:
                avg_time = (total_time / (i + 1)) * 1000
                logger.info(f"已完成 {i+1}/{num_tests} 次测试，平均时间: {avg_time:.1f}ms")
        
        avg_time = (total_time / num_tests) * 1000
        fps = 1000 / avg_time
        
        logger.info(f"✅ MPS压力测试完成:")
        logger.info(f"  - 总测试次数: {num_tests}")
        logger.info(f"  - 平均提取时间: {avg_time:.1f}ms")
        logger.info(f"  - 等效FPS: {fps:.1f}")
        
        return True, avg_time
        
    except Exception as e:
        logger.error(f"❌ MPS压力测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False, 0

def main():
    """主测试函数"""
    logger = get_logger("reid_mps_test")
    logger.info("🚀 开始ReID MPS设备兼容性测试")
    
    # 1. 检查MPS可用性
    if not test_mps_compatibility():
        logger.error("❌ MPS不可用，跳过测试")
        return False
    
    # 2. 测试CPU版本（基准）
    logger.info("\n📊 测试CPU版本作为基准...")
    cpu_success, cpu_time, cpu_std = test_torchreid_cpu()
    
    if not cpu_success:
        logger.error("❌ CPU版本测试失败")
        return False
    
    # 3. 测试MPS版本
    logger.info("\n🚀 测试MPS版本...")
    mps_success, mps_time, mps_std = test_torchreid_mps()
    
    if not mps_success:
        logger.error("❌ MPS版本测试失败")
        return False
    
    # 4. 性能对比
    logger.info("\n📈 性能对比:")
    speedup = cpu_time / mps_time if mps_time > 0 else 0
    logger.info(f"  CPU时间: {cpu_time:.1f}ms")
    logger.info(f"  MPS时间: {mps_time:.1f}ms")
    logger.info(f"  加速比: {speedup:.2f}x")
    
    # 5. MPS压力测试
    logger.info("\n🔥 MPS压力测试...")
    stress_success, stress_avg_time = stress_test_mps()
    
    if not stress_success:
        logger.error("❌ MPS压力测试失败")
        return False
    
    # 总结
    logger.info("\n🎉 测试结果总结:")
    logger.info(f"✅ CPU版本: 工作正常 ({cpu_time:.1f}ms)")
    logger.info(f"✅ MPS版本: 工作正常 ({mps_time:.1f}ms)")
    logger.info(f"✅ MPS加速比: {speedup:.2f}x")
    logger.info(f"✅ MPS压力测试: 通过 ({stress_avg_time:.1f}ms)")
    
    # 推荐
    if speedup > 1.5:
        logger.info("🚀 推荐使用MPS设备以获得更好性能")
        return "mps"
    else:
        logger.info("🤔 MPS性能提升不明显，可考虑继续使用CPU")
        return "cpu"

if __name__ == "__main__":
    try:
        result = main()
        if result == "mps":
            print("\n结论: ✅ 可以安全使用MPS设备")
            sys.exit(0)
        elif result == "cpu":
            print("\n结论: ⚠️ 建议继续使用CPU设备")
            sys.exit(0)
        else:
            print("\n结论: ❌ 测试失败")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n测试被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"测试过程中发生异常: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)