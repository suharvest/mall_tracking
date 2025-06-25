#!/usr/bin/env python3
"""最小化ReID测试 - 隔离segmentation fault问题"""

import os
# 修复OpenMP库冲突 - 必须在其他导入前设置
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import time
import threading
import zmq
import msgpack
import numpy as np
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

import os
import sys

# 动态获取项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)
from mall_flow.utils import get_logger, config_manager
from mall_flow.utils.zmq_utils import create_pub_socket, create_sub_socket

def test_component(component_name, test_func):
    """测试组件，捕获segmentation fault"""
    logger = get_logger("reid_test")
    
    try:
        logger.info(f"测试 {component_name}...")
        result = test_func()
        logger.info(f"✅ {component_name} 测试成功: {result}")
        return True
    except Exception as e:
        logger.error(f"❌ {component_name} 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_basic_imports():
    """测试基本导入"""
    import torch
    import cv2
    import faiss
    return f"torch={torch.__version__}, cv2={cv2.__version__}, faiss={faiss.__version__}"

def test_faiss_cpu():
    """测试Faiss在CPU上的基本操作"""
    import faiss
    
    # 创建简单的索引
    dim = 512
    index = faiss.IndexFlatIP(dim)
    
    # 添加一些向量
    vectors = np.random.random((10, dim)).astype(np.float32)
    index.add(vectors)
    
    # 搜索
    query = np.random.random((1, dim)).astype(np.float32)
    distances, indices = index.search(query, 5)
    
    return f"Faiss CPU 测试成功，索引大小: {index.ntotal}"

def test_faiss_hnsw():
    """测试Faiss HNSW索引"""
    import faiss
    
    dim = 512
    M = 16
    index = faiss.IndexHNSWFlat(dim, M)
    index.hnsw.efConstruction = 64
    index.hnsw.efSearch = 32
    
    # 添加向量
    vectors = np.random.random((50, dim)).astype(np.float32)
    index.add(vectors)
    
    # 搜索
    query = np.random.random((1, dim)).astype(np.float32)
    distances, indices = index.search(query, 5)
    
    return f"Faiss HNSW 测试成功，索引大小: {index.ntotal}"

def test_torchreid_basic():
    """测试TorchReid基本功能"""
    try:
        import torchreid
        
        # 创建简单模型
        model = torchreid.models.build_model(
            name="osnet_x0_5",
            num_classes=1000,
            loss='softmax',
            pretrained=False
        )
        
        # 关键修复：设置为评估模式
        model.eval()
        
        # 测试前向传播
        import torch
        x = torch.randn(1, 3, 256, 128)
        with torch.no_grad():
            out = model(x)
        
        return f"TorchReid 基本测试成功，输出shape: {out.shape}"
        
    except ImportError:
        return "TorchReid 未安装"

def test_torchreid_with_weights():
    """测试TorchReid加载权重"""
    try:
        import torchreid
        import torch
        
        model = torchreid.models.build_model(
            name="osnet_x0_5",
            num_classes=1000,
            loss='softmax',
            pretrained=False
        )
        
        weight_path = "/Users/harvest/project/mall_tracking/models/reid/osnet_x0_5_msmt17_combineall_256x128.pth"
        if os.path.exists(weight_path):
            checkpoint = torch.load(weight_path, map_location='cpu')
            
            # 处理权重格式
            if isinstance(checkpoint, dict):
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                elif 'model' in checkpoint:
                    state_dict = checkpoint['model']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint
            
            # 清理键名
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('module.'):
                    k = k[7:]
                new_state_dict[k] = v
            
            missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
            
            # 关键修复：设置为评估模式
            model.eval()
            
            # 测试推理
            x = torch.randn(1, 3, 256, 128)
            with torch.no_grad():
                out = model(x)
            
            return f"TorchReid 权重加载成功，缺失:{len(missing)}, 意外:{len(unexpected)}"
        else:
            return "权重文件不存在"
            
    except Exception as e:
        raise e

def test_zmq_basic():
    """测试ZMQ基本功能"""
    context = zmq.Context()
    socket = zmq.Socket(context, zmq.PUB)
    socket.close()
    context.term()
    return "ZMQ 基本测试成功"

def test_msgpack_large():
    """测试msgpack处理大数据"""
    # 模拟大的JPEG数据
    large_data = {
        "camera_id": "test",
        "timestamp": time.time(),
        "jpeg_data": b"x" * (500 * 1024),  # 500KB
        "tracks": [{"track_id": i, "bbox": [0, 0, 100, 100]} for i in range(10)]
    }
    
    packed = msgpack.packb(large_data, use_bin_type=True)
    unpacked = msgpack.unpackb(packed, raw=False, strict_map_key=False)
    
    return f"MsgPack 大数据测试成功，大小: {len(packed)} bytes"

def test_opencv_processing():
    """测试OpenCV处理"""
    import cv2
    
    # 创建测试图像
    image = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    
    # JPEG编码
    ret, jpeg_data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    
    # 解码
    nparr = np.frombuffer(jpeg_data, np.uint8)
    decoded = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    return f"OpenCV 处理测试成功，原始:{image.shape}, 编码:{len(jpeg_data)} bytes"

def stress_test_memory():
    """内存压力测试"""
    import gc
    
    large_arrays = []
    for i in range(50):
        # 创建大数组模拟特征向量
        arr = np.random.random((1000, 512)).astype(np.float32)
        large_arrays.append(arr)
        
        if i % 10 == 0:
            gc.collect()  # 强制垃圾回收
    
    # 清理
    del large_arrays
    gc.collect()
    
    return "内存压力测试完成"

def main():
    """主测试函数"""
    logger = get_logger("reid_test")
    logger.info("🚀 开始ReID模块分组件测试")
    
    tests = [
        ("基本导入", test_basic_imports),
        ("ZMQ基本功能", test_zmq_basic),
        ("MsgPack大数据", test_msgpack_large),
        ("OpenCV处理", test_opencv_processing),
        ("Faiss CPU", test_faiss_cpu),
        ("Faiss HNSW", test_faiss_hnsw),
        ("TorchReid基本", test_torchreid_basic),
        ("TorchReid权重", test_torchreid_with_weights),
        ("内存压力", stress_test_memory),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        success = test_component(test_name, test_func)
        results[test_name] = success
        
        if not success:
            logger.error(f"❌ {test_name} 失败，停止后续测试")
            break
        
        # 每个测试后稍作休息
        time.sleep(0.5)
    
    # 汇总结果
    logger.info("📊 测试结果汇总:")
    for test_name, success in results.items():
        status = "✅" if success else "❌"
        logger.info(f"  {status} {test_name}")
    
    success_count = sum(results.values())
    total_count = len(results)
    
    if success_count == total_count:
        logger.info("🎉 所有组件测试通过!")
        return True
    else:
        logger.error(f"❌ {success_count}/{total_count} 组件测试通过")
        return False

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n测试被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"测试过程中发生异常: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)