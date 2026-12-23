# Multi-platform slim runtime image for MallFlow (zero torch / ultralytics).
# Targets:
#   - jetson : NVIDIA Jetson Orin (mounts host CUDA/TensorRT runtime & python3.10 tensorrt bindings)
#   - rknn   : Rockchip RK3588 / RK3576 (bundles rknn-toolkit-lite2, mounts host /usr/lib/librknnrt.so)
ARG RUNTIME_BASE=python:3.10-slim-bookworm

FROM ${RUNTIME_BASE} AS core

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgomp1 libgl1 \
    && rm -rf /var/lib/apt/lists/*

ARG PIP_INDEX_URL=https://pypi.org/simple
COPY docker/requirements.docker.txt /tmp/requirements.docker.txt
RUN pip install --no-cache-dir --index-url "${PIP_INDEX_URL}" -r /tmp/requirements.docker.txt \
    && rm -f /tmp/requirements.docker.txt

WORKDIR /opt/mall_tracking
COPY mall_flow ./mall_flow
COPY boards ./boards
COPY configs ./configs
COPY eval ./eval
COPY scripts ./scripts
COPY run_pipeline.py ./run_pipeline.py
COPY docker/entrypoint.sh /usr/local/bin/mallflow-entrypoint.sh
RUN chmod +x /usr/local/bin/mallflow-entrypoint.sh \
    && mkdir -p /opt/mall_tracking/models/reid /opt/mall_tracking/logs

ENV PYTHONPATH=/opt/mall_tracking
EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/mallflow-entrypoint.sh"]

# ---------------------------------------------------------------------- Jetson
FROM core AS jetson
ENV BOARD=jetson_orin \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONPATH=/opt/mall_tracking:/usr/lib/python3.10/dist-packages \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu/tegra:/usr/lib/aarch64-linux-gnu/nvidia:/usr/lib/aarch64-linux-gnu:/lib/aarch64-linux-gnu:/host-arch-libs

# -------------------------------------------------------------- Rockchip RKNN
FROM core AS rknn
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN pip install --no-cache-dir --no-deps --index-url "${PIP_INDEX_URL}" \
        rknn-toolkit-lite2==2.3.2 "psutil>=5.9.0" "ruamel.yaml>=0.18.0"
ENV BOARD=rk3588
