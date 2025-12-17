#!/usr/bin/env python3
"""
ReID管道测试工具
专门测试PC摄像头的 detection → tracker → reid 流程
"""

import cv2
import numpy as np
import time
from typing import List, Dict, Any
import torch

# 导入系统模块
import os
import sys

# 动态获取项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)
from mall_flow.detect.yolo import YOLODetector
from mall_flow.reid.service import OSNetFeatureExtractor, FeatureExtractor
from mall_flow.reid.service import FaissIndex, GlobalTracker
from mall_flow.utils import config_manager

def test_detection_tracking():
    """测试检测和跟踪"""
    print("=== 1. 测试检测和跟踪 ===")
    
    # 初始化YOLO检测器
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    detector = YOLODetector(
        model_name="models/yolov8n.pt",
        device=device,
        confidence_threshold=0.25,
        iou_threshold=0.5,
        target_classes=[0]  # 只检测人
    )
    
    # 读取PC视频
    video_path = "../citic-mtmc-dataset/capture1/PC.mp4"
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"❌ 无法打开视频: {video_path}")
        return None
        
    # 跳转到特定帧（避免开头的空帧）
    cap.set(cv2.CAP_PROP_POS_FRAMES, 1500)
    
    frame_results = []
    
    for frame_idx in range(10):  # 测试10帧
        ret, frame = cap.read()
        if not ret:
            break
            
        print(f"\n--- 帧 {frame_idx + 1} ---")
        
        # 进行跟踪（包含检测）
        results = detector.track(frame)
        
        # 提取跟踪结果
        tracks_data = detector.extract_tracks(
            results, "PC", time.time(), frame.shape[1], frame.shape[0]
        )
        
        tracks = tracks_data.get("tracks", [])
        print(f"检测到 {len(tracks)} 个轨迹")
        
        for track in tracks:
            track_id = track["local_track_id"]
            bbox = track["bbox"]
            conf = track["confidence"]
            print(f"  轨迹ID: {track_id}, bbox: {bbox}, 置信度: {conf:.3f}")
            
        frame_results.append({
            "frame_idx": frame_idx,
            "tracks": tracks,
            "frame": frame.copy()
        })
    
    cap.release()
    print(f"\n检测跟踪测试完成，处理了 {len(frame_results)} 帧")
    return frame_results

def test_feature_extraction(frame_results):
    """测试特征提取"""
    print("\n=== 2. 测试特征提取 ===")
    
    if not frame_results:
        print("❌ 没有检测结果可用于特征提取")
        return None
        
    # 初始化特征提取器
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    
    # 测试两种特征提取器
    extractors = {
        "SimpleCNN": FeatureExtractor(device),
        "OSNet": OSNetFeatureExtractor(device)
    }
    
    feature_results = {}
    
    for extractor_name, extractor in extractors.items():
        print(f"\n--- 测试 {extractor_name} ---")
        feature_results[extractor_name] = []
        
        for frame_data in frame_results[:5]:  # 只测试前5帧
            frame = frame_data["frame"]
            tracks = frame_data["tracks"]
            frame_idx = frame_data["frame_idx"]
            
            print(f"帧 {frame_idx + 1}: {len(tracks)} 个轨迹")
            
            for track in tracks:
                bbox = track["bbox"]
                track_id = track["local_track_id"]
                
                try:
                    # 提取特征
                    feature = extractor.extract_from_bbox(frame, bbox)
                    feature_norm = np.linalg.norm(feature)
                    
                    print(f"  轨迹ID {track_id}: 特征维度 {feature.shape}, 范数 {feature_norm:.3f}")
                    
                    feature_results[extractor_name].append({
                        "frame_idx": frame_idx,
                        "track_id": track_id,
                        "feature": feature,
                        "bbox": bbox
                    })
                    
                except Exception as e:
                    print(f"  ❌ 轨迹ID {track_id} 特征提取失败: {e}")
    
    return feature_results

def test_feature_similarity(feature_results):
    """测试特征相似度"""
    print("\n=== 3. 测试特征相似度 ===")
    
    if not feature_results:
        print("❌ 没有特征可用于相似度测试")
        return
        
    for extractor_name, features in feature_results.items():
        print(f"\n--- {extractor_name} 特征相似度 ---")
        
        if len(features) < 2:
            print("特征数量不足，跳过相似度测试")
            continue
            
        # 按track_id分组
        track_features = {}
        for feat_data in features:
            track_id = feat_data["track_id"]
            if track_id not in track_features:
                track_features[track_id] = []
            track_features[track_id].append(feat_data)
        
        # 计算同一轨迹内的特征相似度（应该很高）
        for track_id, feat_list in track_features.items():
            if len(feat_list) < 2:
                continue
                
            similarities = []
            for i in range(len(feat_list)):
                for j in range(i + 1, len(feat_list)):
                    feat1 = feat_list[i]["feature"]
                    feat2 = feat_list[j]["feature"]
                    
                    # 计算余弦相似度
                    similarity = np.dot(feat1, feat2) / (np.linalg.norm(feat1) * np.linalg.norm(feat2))
                    similarities.append(similarity)
                    
                    frame1 = feat_list[i]["frame_idx"]
                    frame2 = feat_list[j]["frame_idx"]
                    print(f"  轨迹ID {track_id}: 帧{frame1+1} vs 帧{frame2+1} = {similarity:.3f}")
            
            if similarities:
                avg_sim = np.mean(similarities)
                min_sim = np.min(similarities)
                max_sim = np.max(similarities)
                print(f"  轨迹ID {track_id} 平均相似度: {avg_sim:.3f} (范围: {min_sim:.3f} - {max_sim:.3f})")

def test_reid_matching(feature_results):
    """测试ReID匹配"""
    print("\n=== 4. 测试ReID匹配 ===")
    
    if not feature_results:
        print("❌ 没有特征可用于ReID测试")
        return
        
    # 测试不同阈值
    thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
    
    for extractor_name, features in feature_results.items():
        print(f"\n--- {extractor_name} ReID匹配测试 ---")
        
        if len(features) < 2:
            print("特征数量不足，跳过ReID测试")
            continue
            
        for threshold in thresholds:
            print(f"\n阈值 {threshold}:")
            
            # 初始化组件
            faiss_index = FaissIndex()
            global_tracker = GlobalTracker(
                similarity_threshold=threshold,
                max_distance=5.0,
                time_window=2.0
            )
            
            # 模拟ReID过程
            assignments = []
            
            for feat_data in features:
                feature = feat_data["feature"]
                track_id = feat_data["track_id"]
                frame_idx = feat_data["frame_idx"]
                
                # 模拟关联过程
                global_id = global_tracker.associate_track(
                    camera_id="PC",
                    local_track_id=track_id,
                    feature=feature,
                    position=(100.0, 100.0),  # 虚拟位置
                    timestamp=time.time(),
                    faiss_index=faiss_index
                )
                
                assignments.append({
                    "frame_idx": frame_idx,
                    "local_track_id": track_id,
                    "global_id": global_id
                })
                
                print(f"  帧{frame_idx+1} 本地ID {track_id} -> 全局ID {global_id}")
            
            # 分析结果
            track_assignments = {}
            for assign in assignments:
                local_id = assign["local_track_id"]
                global_id = assign["global_id"]
                
                if local_id not in track_assignments:
                    track_assignments[local_id] = []
                track_assignments[local_id].append(global_id)
            
            # 计算ID稳定性
            for local_id, global_ids in track_assignments.items():
                unique_globals = len(set(global_ids))
                total_assignments = len(global_ids)
                stability = (total_assignments - unique_globals + 1) / total_assignments
                print(f"  本地ID {local_id}: {unique_globals} 个不同全局ID / {total_assignments} 次分配 = {stability:.1%} 稳定性")

def main():
    """主测试函数"""
    print("🔍 ReID管道测试开始")
    print("=" * 50)
    
    # 1. 测试检测和跟踪
    frame_results = test_detection_tracking()
    
    if frame_results:
        # 2. 测试特征提取
        feature_results = test_feature_extraction(frame_results)
        
        if feature_results:
            # 3. 测试特征相似度
            test_feature_similarity(feature_results)
            
            # 4. 测试ReID匹配
            test_reid_matching(feature_results)
    
    print("\n" + "=" * 50)
    print("🏁 ReID管道测试完成")

if __name__ == "__main__":
    main()