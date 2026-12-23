# LICENSES.md

This repository follows three-layer license disclosure: **Code License / Weights License / Training & Media Data License** are verified and recorded independently. A permissive repository code license (`MIT`) does **not** grant commercial redistribution rights for upstream weights or datasets.

## Three-Layer Model License Matrix

| Component | Layer 1: Code | Layer 2: Weights / Artifacts | Layer 3: Training Data | Commercial CDN Redistribution |
|---|---|---|---|---|
| **YOLOX-Tiny 640** (`yolox_tiny_coco_640.{onnx,rk3576.rknn,rk3588.rknn}`) | Apache-2.0 (`Megvii-BaseDetection/YOLOX`) | Apache-2.0 release `0.1.1rc0` (`yolox_tiny.pth`, disclosed separately from code) | COCO 2017 (annotations CC BY 4.0; images subject to Flickr terms; images are not redistributed) | Permitted with transparent 3-layer disclosure & NOTICE (see `configs/models_manifest.json`) |
| **HistogramReIDExtractor** (`mall_flow/backends/base.py`) | MIT (this repository) | None (zero external weights) | None | **Yes** (default compliant Re-ID backend in `boards/*_compliant.yaml`) |
| **OpenVINO `person-reidentification-retail-0287`** (`0267.onnx`) | Apache-2.0 (`openvinotoolkit/open_model_zoo`) | Apache-2.0 + Intel Global Human Rights Principles notice | Undisclosed ("mainly internal data"; `open_model_zoo` issues #4045/#4059/#4066 open) | **Blocked** (`commercial_redistributable: false`) pending legal sign-off & opset-9 ONNX NaN fix |
| **Ultralytics YOLOv8 / YOLO11** (`yolov8n/s`, `yolo11n`) | AGPL-3.0 | AGPL-3.0 (dual commercial license) | COCO 2017 | **Prohibited** without Ultralytics Enterprise license |
| **OSNet-x0.5 MSMT17** (`osnet_x0_5_msmt17_*`) | MIT (`KaiyangZhou/deep-person-reid`) | Non-commercial / research-only | MSMT17 (Peking Univ., academic research only) | **Prohibited** |

## Demo Videos & Floorplan Assets

| Asset | Provenance | License | Commercial CDN Redistribution |
|---|---|---|---|
| Demo clips (`configs/demo_sources.csv`) | Wikimedia Commons (`Gran Plaza Mazatlán`, `2012 USDA Farmers Market Opening`, `DiagonalCrosswalkYongeDundas`) | **CC0** / **Public domain** | **Yes** (verify SHA256s in `configs/demo_sources.csv`) |
| `mall_flow/api/static/images/demo_floor_plan.png`, `configs/floor_layout_demo.yaml`, `configs/homography/demo_*_h.json` | Original text-free neutral schematic authored for this repository | **MIT** | **Yes** (default in commercial solution & `docker-compose.{jetson,rk}.yml`) |
| Legacy `mall_flow/api/static/images/floor_plan.png`, `configs/floor_layout.yaml`, `configs/homography/{HallWide,HallSeg,PC,PF,Showroom}_h.json`, `eval/datasets/citic_calibrated_bench.json` | Derived from `GTEC-UDC/citic-mtmc-dataset` (`citic_map_765x405_cps.png`) | **CC BY-NC-SA 4.0** (Non-Commercial) | **No — retained in repository for non-commercial research & benchmark archive only**; excluded from commercial solution default demo deployment (`FLOOR_LAYOUT_CONFIG=configs/floor_layout_demo.yaml`, `CAMERAS_CONFIG=configs/cameras_demo.yaml`) |
