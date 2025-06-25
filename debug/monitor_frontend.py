#!/usr/bin/env python3
"""
监控前端数据流
"""

import requests
import time
import json

def monitor_api():
    """监控API数据"""
    print("🔍 开始监控API数据流...")
    
    for i in range(10):
        try:
            # 检查检测数据
            response = requests.get("http://127.0.0.1:8000/api/cameras/PC/detections", timeout=2)
            if response.status_code == 200:
                data = response.json()
                tracks = data.get('global_tracks', [])
                
                if tracks:
                    track = tracks[0]
                    print(f"[{i+1}] ✅ API正常: {len(tracks)} 个轨迹")
                    print(f"    时间戳: {data.get('timestamp'):.2f}")
                    print(f"    轨迹: local_id={track.get('local_track_id')}, global_id={track.get('global_id')}")
                    print(f"    bbox: {track.get('bbox')}")
                    print(f"    帧尺寸: {data.get('frame_width')}x{data.get('frame_height')}")
                else:
                    print(f"[{i+1}] ⚠️ API无轨迹数据")
            else:
                print(f"[{i+1}] ❌ API错误: {response.status_code}")
        except Exception as e:
            print(f"[{i+1}] ❌ API异常: {e}")
        
        time.sleep(2)

def check_frontend():
    """检查前端页面"""
    try:
        response = requests.get("http://127.0.0.1:8000/", timeout=5)
        if response.status_code == 200:
            print("✅ 前端页面正常可访问")
            
            # 检查页面是否包含必要的元素
            content = response.text
            has_canvas = 'canvas' in content.lower()
            has_js = 'main.js' in content
            
            print(f"   - Canvas元素: {'✅' if has_canvas else '❌'}")
            print(f"   - JavaScript: {'✅' if has_js else '❌'}")
        else:
            print(f"❌ 前端页面错误: {response.status_code}")
    except Exception as e:
        print(f"❌ 前端页面异常: {e}")

def main():
    print("🔍 前端数据流监控工具")
    print("=" * 40)
    
    # 检查前端页面
    check_frontend()
    print()
    
    # 监控API数据
    monitor_api()
    
    print("\n💡 如果API数据正常但前端不显示，请检查:")
    print("1. 浏览器控制台错误信息")
    print("2. 网络请求是否成功")
    print("3. Canvas元素是否正确初始化")

if __name__ == "__main__":
    main()