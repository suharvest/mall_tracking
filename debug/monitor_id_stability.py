#!/usr/bin/env python3
"""监控ID稳定性"""

import time
import requests
from collections import defaultdict

def monitor_id_stability(duration=30):
    """监控指定时间内的ID变化"""
    
    print(f"监控{duration}秒内的ID变化...")
    
    # 记录每个位置的ID历史
    position_id_history = defaultdict(list)
    
    start_time = time.time()
    while time.time() - start_time < duration:
        try:
            # 获取PC摄像头的检测数据
            response = requests.get("http://127.0.0.1:8000/api/cameras/PC/detections")
            if response.ok:
                data = response.json()
                tracks = data.get("global_tracks", [])
                
                for track in tracks:
                    bbox = track.get("bbox")
                    global_id = track.get("global_id")
                    
                    if bbox and global_id:
                        # 使用简化的位置键(中心点，四舍五入到10像素)
                        cx = round((bbox[0] + bbox[2]) / 2 / 10) * 10
                        cy = round((bbox[1] + bbox[3]) / 2 / 10) * 10
                        pos_key = f"{cx},{cy}"
                        
                        # 记录这个位置的ID
                        position_id_history[pos_key].append(global_id)
        
        except Exception as e:
            print(f"Error: {e}")
        
        time.sleep(0.5)  # 500ms间隔
    
    # 分析结果
    print("\n📊 ID稳定性分析:")
    print("-" * 50)
    
    stable_count = 0
    unstable_count = 0
    
    for pos_key, id_list in position_id_history.items():
        if len(id_list) > 1:
            unique_ids = set(id_list)
            stability_rate = 1.0 / len(unique_ids)  # 越少的唯一ID，稳定性越高
            
            print(f"位置 {pos_key}:")
            print(f"  - 总观测次数: {len(id_list)}")
            print(f"  - 唯一ID数: {len(unique_ids)}")
            print(f"  - ID列表: {unique_ids}")
            print(f"  - 稳定性: {stability_rate:.2%}")
            
            if len(unique_ids) == 1:
                stable_count += 1
            else:
                unstable_count += 1
            print()
    
    print(f"\n总结:")
    print(f"  - 稳定位置: {stable_count}")
    print(f"  - 不稳定位置: {unstable_count}")
    
    if unstable_count > 0:
        print(f"  - 稳定率: {stable_count / (stable_count + unstable_count):.2%}")

if __name__ == "__main__":
    monitor_id_stability(30)