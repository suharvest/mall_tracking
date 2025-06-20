#!/usr/bin/env python3
"""简单的测试服务器"""

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pathlib import Path

# 创建FastAPI应用
app = FastAPI(title="Mall Flow Test Server")

# 设置模板和静态文件
base_dir = Path(__file__).parent
templates_dir = base_dir / "mall_flow" / "api" / "templates"
static_dir = base_dir / "mall_flow" / "api" / "static"

print(f"模板目录: {templates_dir}")
print(f"静态目录: {static_dir}")
print(f"模板存在: {templates_dir.exists()}")
print(f"静态存在: {static_dir.exists()}")

if templates_dir.exists():
    templates = Jinja2Templates(directory=str(templates_dir))

if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """主页面"""
    if templates_dir.exists():
        return templates.TemplateResponse("index.html", {"request": request})
    else:
        return HTMLResponse("""
        <html>
            <head><title>Mall Flow Test</title></head>
            <body>
                <h1>🏢 Mall Flow 测试服务器</h1>
                <p>模板文件未找到，但服务器正在运行！</p>
                <p>请检查模板目录: {}</p>
            </body>
        </html>
        """.format(templates_dir))

@app.get("/health")
async def health():
    """健康检查"""
    return {"status": "ok", "message": "服务器运行正常"}

if __name__ == "__main__":
    print("🚀 启动测试服务器...")
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        log_level="info"
    )