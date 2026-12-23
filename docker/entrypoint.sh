#!/usr/bin/env bash
set -euo pipefail

# On Jetson TensorRT, auto-build missing .engine files from matching .onnx on first boot
if [ "${INFERENCE_BACKEND:-}" = "tensorrt" ] || [[ "${BOARD:-}" == jetson* ]]; then
  TRTEXEC="${TRTEXEC_BIN:-/usr/src/tensorrt/bin/trtexec}"
  if [ -x "$TRTEXEC" ]; then
    for pair in \
      "/opt/mall_tracking/models/yolox_tiny_coco_640.onnx|/opt/mall_tracking/models/yolox_tiny_coco_640.engine" \
      "/opt/mall_tracking/models/yolox_s_coco_640.onnx|/opt/mall_tracking/models/yolox_s_coco_640.engine" \
      "/opt/mall_tracking/models/yolov8n.onnx|/opt/mall_tracking/models/yolov8n.engine" \
      "/opt/mall_tracking/models/yolov8s.onnx|/opt/mall_tracking/models/yolov8s.engine" \
      "/opt/mall_tracking/models/yolo11n.onnx|/opt/mall_tracking/models/yolo11n.engine" \
      "/opt/mall_tracking/models/reid/person_reid_retail_0287.onnx|/opt/mall_tracking/models/reid/person_reid_retail_0287_fp16.engine" \
      "/opt/mall_tracking/models/reid/person-reidentification-retail-0287.onnx|/opt/mall_tracking/models/reid/person-reidentification-retail-0287.engine" \
      "/opt/mall_tracking/models/reid/osnet_x0_5.onnx|/opt/mall_tracking/models/reid/osnet_x0_5_256x128.engine"
    do
      IFS='|' read -r onnx_p eng_p <<< "$pair"
      if [ ! -f "$eng_p" ] && [ -f "$onnx_p" ]; then
        tmp_eng="$(mktemp "${eng_p}.tmp.XXXXXX")"
        echo "[entrypoint] Building TensorRT FP16 engine: $eng_p"
        if "$TRTEXEC" --onnx="$onnx_p" --saveEngine="$tmp_eng" --fp16 \
          --memPoolSize="workspace:${TRT_WORKSPACE_MB:-512}" \
          --builderOptimizationLevel="${TRT_OPT_LEVEL:-0}" \
          --skipInference; then
          mv -f "$tmp_eng" "$eng_p"
        else
          echo "[entrypoint] WARNING: failed to build $eng_p from $onnx_p" >&2
          rm -f "$tmp_eng"
        fi
      fi
    done
  fi
fi

# Warn clearly if mounted /opt/mall_tracking/models is missing required board files
if [ -n "${BOARD:-}" ] && [ -f "/opt/mall_tracking/boards/${BOARD}.yaml" ]; then
  if ! find /opt/mall_tracking/models -maxdepth 2 -type f \( -name '*.engine' -o -name '*.rknn' -o -name '*.pt' -o -name '*.pth' \) 2>/dev/null | grep -q .; then
    echo "[entrypoint] ERROR: /opt/mall_tracking/models contains no runtime models for BOARD=${BOARD}." >&2
    echo "[entrypoint] Run 'python3 scripts/download_models.py --board ${BOARD} --list' or supply a verified model manifest." >&2
  fi
fi

exec python3 /opt/mall_tracking/run_pipeline.py "$@"
