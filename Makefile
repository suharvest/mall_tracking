.PHONY: install dev clean test lint format check pack

# 安装依赖
install:
	uv pip install -e .

# 开发环境安装
dev:
	uv pip install -e ".[dev]"
	pre-commit install

# 清理
clean:
	rm -rf build/ dist/ *.egg-info/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

# 运行测试
test:
	pytest tests/ -v

# 代码检查
lint:
	flake8 mall_flow/
	mypy mall_flow/

# 代码格式化
format:
	black mall_flow/ tests/
	isort mall_flow/ tests/

# 完整检查
check: format lint test

# 打包
pack:
	python -m build
	@if [ "$(DOCKER)" = "1" ]; then \
		docker build -t mall-flow:latest .; \
	fi

# 运行各个服务
run-ingest:
	python -m mall_flow.ingest.cam_ingest

run-detector:
	python -m mall_flow.detect.yolo

run-tracker:
	python -m mall_flow.track.bytetrack

run-reid:
	python -m mall_flow.reid.service

run-analytics:
	python -m mall_flow.analytics.core

run-gateway:
	python -m mall_flow.api.main

run-dashboard:
	cd dashboard && npm run dev

# 完整启动
start-all:
	@echo "启动所有服务..."
	@python scripts/start_all.py
