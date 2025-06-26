"""API网关模块"""

# 注意：现在使用async_main作为主要API网关
try:
    # 优先使用异步版本
    from .async_main import app, gateway as APIGateway
except ImportError:
    # 备用：使用传统版本（如果存在）
    try:
        from .main import app, APIGateway
    except ImportError:
        raise ImportError("无法导入API网关模块")

__all__ = ["app", "APIGateway"]
