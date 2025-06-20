#!/usr/bin/env python3
"""简化的Demo启动脚本"""

import uvicorn
from mall_flow.api.main import app

if __name__ == "__main__":
    print("🚀 启动Mall Flow Demo...")
    print("📱 访问: http://127.0.0.1:8000")
    print("🛑 按 Ctrl+C 停止")
    
    uvicorn.run(
        app,
        host="127.0.0.1", 
        port=8000,
        log_level="info"
    )