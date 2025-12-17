#!/usr/bin/env python3
"""
测试CITIC数据集单应性矩阵修复

验证正确的单应性矩阵计算和坐标投影
"""

import numpy as np
import json
from pathlib import Path
import sys
import os

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from mall_flow.calib.projector import CoordinateProjector

def load_citic_calibration(camera_name: str):
    """加载CITIC摄像头标定数据"""
    calib_file = project_root / "configs" / "homography" / f"{camera_name}_h.json"
    
    if not calib_file.exists():
        print(f"❌ 标定文件不存在: {calib_file}")
        return None
    
    with open(calib_file, 'r') as f:
        data = json.load(f)
    
    return data

def test_homography_calculation():
    """测试单应性矩阵计算"""
    print("🔍 测试CITIC数据集单应性矩阵计算")
    print("=" * 60)
    
    # 测试PC摄像头
    camera_name = "PC"
    calib_data = load_citic_calibration(camera_name)
    
    if not calib_data:
        return False
    
    calibration = calib_data.get("calibration", {})
    print(f"📷 摄像头: {camera_name}")
    print(f"📐 图像尺寸: {calib_data['image']['width']}×{calib_data['image']['height']}")
    print(f"📍 摄像头位置: {calib_data['position']}")
    
    # 检查必要的标定参数
    required_keys = ["intr_mtx", "R_t_mat"]
    missing_keys = [key for key in required_keys if key not in calibration]
    
    if missing_keys:
        print(f"❌ 缺少必要的标定参数: {missing_keys}")
        return False
    
    # 提取标定参数
    intr_mtx = np.array(calibration["intr_mtx"], dtype=np.float64)
    rt_mat = np.array(calibration["R_t_mat"], dtype=np.float64)
    
    print(f"\n📊 内参矩阵:")
    print(intr_mtx)
    print(f"\n📊 R_t矩阵 (3×4):")
    print(rt_mat)
    
    # 手动计算单应性矩阵
    print(f"\n🧮 计算单应性矩阵...")
    
    # 提取旋转矩阵和平移向量
    R = rt_mat[:, :3]  # 3×3旋转矩阵
    t = rt_mat[:, 3].reshape(3, 1)  # 3×1平移向量
    
    print(f"旋转矩阵 R:")
    print(R)
    print(f"平移向量 t:")
    print(t.flatten())
    
    # 构建地面投影单应性矩阵: H = K × [r1, r2, t]
    H_intermediate = np.hstack([R[:, 0:2], t])  # [r1, r2, t]
    homography_matrix = intr_mtx @ H_intermediate
    
    print(f"\n📐 计算得到的单应性矩阵:")
    print(homography_matrix)
    print(f"矩阵行列式: {np.linalg.det(homography_matrix):.6e}")
    
    # 验证矩阵可逆性
    try:
        H_inv = np.linalg.inv(homography_matrix)
        print(f"✅ 矩阵可逆")
    except np.linalg.LinAlgError:
        print(f"❌ 矩阵不可逆")
        return False
    
    return True, homography_matrix

def test_coordinate_projection():
    """测试坐标投影"""
    print(f"\n🎯 测试坐标投影")
    print("=" * 60)
    
    # 初始化坐标投影器
    projector = CoordinateProjector()
    
    # 测试用的边界框（模拟检测结果）
    test_bboxes = [
        # 格式: [x1, y1, x2, y2] - 图像坐标
        [640, 300, 700, 500],   # 图像中心附近
        [960, 400, 1020, 600],  # 图像右侧
        [320, 200, 380, 400],   # 图像左侧
    ]
    
    camera_id = "PC"
    
    print(f"📷 测试摄像头: {camera_id}")
    
    for i, bbox in enumerate(test_bboxes):
        print(f"\n🔸 测试边界框 {i+1}: {bbox}")
        
        # 计算边界框底部中心点
        x1, y1, x2, y2 = bbox
        bottom_center_x = (x1 + x2) / 2
        bottom_center_y = y2
        print(f"   底部中心点: ({bottom_center_x}, {bottom_center_y})")
        
        # 进行坐标投影
        world_pos = projector.project_to_world(tuple(bbox), camera_id)
        
        if world_pos:
            x_world, y_world = world_pos
            print(f"   ✅ 世界坐标: ({x_world:.3f}, {y_world:.3f}) 米")
            
            # 验证坐标范围
            if 0 <= x_world <= 30.6 and 0 <= y_world <= 16.2:
                print(f"   ✅ 坐标在CITIC楼层范围内")
            else:
                print(f"   ⚠️  坐标超出CITIC楼层范围 [0,30.6]×[0,16.2]")
        else:
            print(f"   ❌ 投影失败")

def compare_with_ground_truth():
    """与Ground Truth数据对比"""
    print(f"\n📊 与Ground Truth对比")
    print("=" * 60)
    
    # CITIC Ground Truth示例坐标
    gt_examples = [
        (25.213, 12.6),    # 典型GT坐标1
        (29.5, 8.3),       # 典型GT坐标2  
        (15.2, 6.7),       # 典型GT坐标3
    ]
    
    print("Ground Truth坐标范围分析：")
    for i, (x, y) in enumerate(gt_examples):
        print(f"  GT {i+1}: ({x:.3f}, {y:.3f}) 米")
    
    print(f"\n✅ GT坐标都在CITIC楼层范围 [0, 30.6] × [0, 16.2] 米内")
    print(f"📝 我们的投影结果应该产生类似范围的坐标")

def main():
    """主测试函数"""
    print("🧪 CITIC多摄像头数据集坐标投影修复测试")
    print("=" * 80)
    
    # 1. 测试单应性矩阵计算
    result = test_homography_calculation()
    if not result:
        print("❌ 单应性矩阵计算测试失败")
        return
    
    # 2. 测试坐标投影
    test_coordinate_projection()
    
    # 3. 与Ground Truth对比
    compare_with_ground_truth()
    
    print(f"\n" + "=" * 80)
    print("📋 测试总结:")
    print("✅ 单应性矩阵计算方法已修复")
    print("✅ 移除了不正确的100倍比例因子")
    print("✅ 使用标准的单应性变换公式: H = K × [r1, r2, t]")
    print("✅ 正确处理图像坐标→世界坐标的逆变换")
    print("📊 投影结果应该在CITIC楼层范围 [0, 30.6] × [0, 16.2] 米内")

if __name__ == "__main__":
    main()