"""Unit tests for Apache-2.0 YOLOX decode/backends, MIT Histogram Re-ID, compliant demo configs, and license gating."""

from __future__ import annotations

import csv
import functools
import hashlib
import http.server
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from mall_flow.backends import (
    HistogramReIDExtractor,
    ONNXReIDExtractor,
    create_backend_bundle,
    decode_yolox,
    letterbox_bgr,
    load_board_config,
)
from mall_flow.backends.base import expected_yolox_anchors
from mall_flow.backends.rknn_backend import RKNNPersonDetector, RKNNReIDExtractor
from mall_flow.backends.tensorrt_backend import (
    TRTPersonDetector,
    TRTReIDExtractor,
    _resolve_trt_detector_format,
)
from mall_flow.calib.projector import CoordinateProjector
from mall_flow.utils.config import ConfigManager
from scripts import download_models as dm

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_yolox_letterbox_bgr_and_decode_640_and_416():
    """Verify YOLOX top-left BGR letterbox + raw head decode (decode_in_inference=False) for 640 and 416."""
    assert expected_yolox_anchors(640, 640) == 8400
    assert expected_yolox_anchors(416, 416) == 3549

    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    padded, info = letterbox_bgr(img, 640, 640, pad_value=114, top_left=True)
    assert padded.shape == (640, 640, 3)
    assert info.left == 0 and info.top == 0
    assert abs(info.scale - 0.5) < 1e-6
    assert int(padded[500, 100, 0]) == 114  # bottom padding region

    # Stride 8 has 80x80=6400 cells, stride 16 has 40x40=1600 cells, stride 32 starts at idx 8000 (20x20)
    out = np.zeros((1, 8400, 85), dtype=np.float32)
    # Place a COCO person (class 0 -> channel 5) at stride=32, gx=5, gy=4 -> idx = 8000 + 4*20 + 5 = 8085
    # With dx=0.5, dy=0.5 -> cx = 5.5*32 = 176, cy = 4.5*32 = 144; exp(log(2))*32 = 64, exp(log(4))*32 = 128
    idx = 8000 + 4 * 20 + 5
    out[0, idx, 0] = 0.5
    out[0, idx, 1] = 0.5
    out[0, idx, 2] = np.log(2.0)
    out[0, idx, 3] = np.log(4.0)
    out[0, idx, 4] = 0.90  # objectness
    out[0, idx, 5] = 0.80  # class 0 (person) -> score = 0.72

    # Non-person class (car = class 2 -> channel 7) must NOT trigger person detection
    out[0, 10, 4] = 0.99
    out[0, 10, 7] = 0.99

    # NaN score must be safely ignored
    out[0, 11, 4] = np.nan
    out[0, 11, 5] = 0.99

    boxes = decode_yolox(out, info, conf_thresh=0.25, nms_thresh=0.45, class_id=0)
    assert len(boxes) == 1
    b = boxes[0]
    assert b.class_id == 0
    assert abs(b.score - 0.72) < 1e-4
    # In model space: [144, 80, 208, 208]; scale=0.5 -> orig space [288, 160, 416, 416]
    assert abs(b.x1 - 288.0) < 1e-2 and abs(b.y1 - 160.0) < 1e-2
    assert abs(b.x2 - 416.0) < 1e-2 and abs(b.y2 - 416.0) < 1e-2

    # Wrong anchor count / channel count must fail closed
    with pytest.raises(ValueError, match="锚点"):
        decode_yolox(np.zeros((1, 3549, 85), dtype=np.float32), info, conf_thresh=0.25)
    with pytest.raises(ValueError, match="通道"):
        decode_yolox(np.zeros((1, 8400, 5), dtype=np.float32), info, conf_thresh=0.25)


def test_trt_and_rknn_yolox_format_resolution_and_preprocessing(monkeypatch):
    """Verify TRT/RKNN auto-detect YOLOX vs YOLO shapes and feed BGR raw input for YOLOX."""
    assert _resolve_trt_detector_format((1, 8400, 85), 640, "auto") == "yolox"
    assert _resolve_trt_detector_format((1, 3549, 85), 416, "auto") == "yolox"
    assert _resolve_trt_detector_format((1, 84, 8400), 640, "auto") == "yolo"
    assert _resolve_trt_detector_format((1, 8400, 84), 640, "auto") == "yolo"
    with pytest.raises(ValueError):
        _resolve_trt_detector_format((1, 300, 6), 640, "auto")

    # Mock _TRTEngineRunner to verify TRTPersonDetector feeds BGR 0-255 for YOLOX
    captured = {}

    class FakeTRTRunner:
        def __init__(self, path, expected_in_shape=None, output_validator=None):
            self.in_shape = expected_in_shape
            self.out_shape = (1, 8400, 85)
            if output_validator:
                output_validator(self.out_shape)

        def infer(self, inp):
            captured["trt_det_inp"] = inp.copy()
            return np.zeros(self.out_shape, dtype=np.float32)

        def close(self):
            pass

    import mall_flow.backends.tensorrt_backend as trt_mod

    monkeypatch.setattr(trt_mod, "_TRTEngineRunner", FakeTRTRunner)
    det = TRTPersonDetector("dummy_yolox.engine", input_size=640, detector_format="auto")
    assert det.resolved_format == "yolox"
    # Pure blue BGR frame (B=200, G=10, R=20)
    frame = np.full((640, 640, 3), [200, 10, 20], dtype=np.uint8)
    assert det.detect(frame) == []
    assert abs(float(captured["trt_det_inp"][0, 0, 0, 0]) - 200.0) < 1e-4  # B channel, unscaled 0-255
    assert abs(float(captured["trt_det_inp"][0, 2, 0, 0]) - 20.0) < 1e-4   # R channel

    # Verify TRTReIDExtractor bgr_raw mode for OpenVINO 256-d models
    class FakeTRTReIDRunner:
        def __init__(self, path, expected_in_shape=None, output_validator=None):
            if output_validator:
                output_validator((1, 256))

        def infer(self, inp):
            captured["trt_reid_inp"] = inp.copy()
            return np.ones((1, 256), dtype=np.float32)

        def close(self):
            pass

    monkeypatch.setattr(trt_mod, "_TRTEngineRunner", FakeTRTReIDRunner)
    reid = TRTReIDExtractor("dummy_ov.engine", input_hw=(256, 128), expected_dim=256, preprocess_mode="bgr_raw")
    feat = reid.extract_feature(np.full((100, 50, 3), [180, 90, 30], dtype=np.uint8))
    assert feat is not None and feat.shape == (256,) and abs(float(np.linalg.norm(feat)) - 1.0) < 1e-4
    assert abs(float(captured["trt_reid_inp"][0, 0, 0, 0]) - 180.0) < 1e-4

    # Verify RKNNPersonDetector YOLOX single-tensor path & RKNNReIDExtractor bgr_uint8
    import mall_flow.backends.rknn_backend as rknn_mod

    class FakeRKNN:
        def __init__(self, out_list):
            self.out_list = out_list
            self.last_inp = None

        def inference(self, inputs):
            self.last_inp = inputs[0].copy()
            return self.out_list

        def release(self):
            pass

    fake_rknn_det = FakeRKNN([np.zeros((1, 8400, 85), dtype=np.float32)])
    monkeypatch.setattr(rknn_mod, "_init_rknn_runtime", lambda *a, **kw: fake_rknn_det)
    rdet = RKNNPersonDetector("dummy_yolox.rknn", input_size=640, detector_format="auto")
    assert rdet.resolved_format == "yolox"
    assert rdet.detect(frame) == []
    assert int(fake_rknn_det.last_inp[0, 0, 0, 0]) == 200  # BGR uint8 preserved
    rdet.close()

    fake_rknn_reid = FakeRKNN([np.ones((1, 256), dtype=np.float32)])
    monkeypatch.setattr(rknn_mod, "_init_rknn_runtime", lambda *a, **kw: fake_rknn_reid)
    rreid = RKNNReIDExtractor("dummy_reid.rknn", input_hw=(256, 128), expected_dim=256, preprocess_mode="bgr_uint8")
    rfeat = rreid.extract_feature(np.full((80, 40, 3), [170, 80, 20], dtype=np.uint8))
    assert rfeat is not None and rfeat.shape == (256,)
    assert int(fake_rknn_reid.last_inp[0, 0, 0, 0]) == 170
    rreid.close()


def test_histogram_reid_extractor_discrimination_and_contracts():
    """Verify zero-weight MIT HistogramReIDExtractor produces deterministic L2-normalized discriminative features."""
    reid = HistogramReIDExtractor(expected_dim=256, stripes=4)
    red_top_blue_bot = np.zeros((160, 80, 3), dtype=np.uint8)
    red_top_blue_bot[:80, :] = (20, 30, 220)   # BGR red
    red_top_blue_bot[80:, :] = (220, 40, 20)   # BGR blue

    green_top_yellow_bot = np.zeros((160, 80, 3), dtype=np.uint8)
    green_top_yellow_bot[:80, :] = (30, 210, 30)   # BGR green
    green_top_yellow_bot[80:, :] = (20, 220, 220)  # BGR yellow

    f1 = reid.extract_feature(red_top_blue_bot)
    f1_dup = reid.extract_feature(red_top_blue_bot)
    f2 = reid.extract_feature(green_top_yellow_bot)
    assert f1 is not None and f2 is not None
    assert f1.shape == (256,)
    assert abs(float(np.linalg.norm(f1)) - 1.0) < 1e-4
    assert float(np.dot(f1, f1_dup)) > 0.999
    assert float(np.dot(f1, f2)) < 0.50

    # Invalid / tiny crops return None; batch preserves index alignment
    batch = reid.extract_batch([None, np.zeros((4, 4, 3), dtype=np.uint8), red_top_blue_bot])
    assert batch[0] is None and batch[1] is None and batch[2] is not None

    reid.close()
    assert reid.extract_feature(red_top_blue_bot) is None


def test_onnx_reid_extractor_0287_preprocessing_and_l2_norm(monkeypatch):
    """Verify ONNXReIDExtractor enforces [1,3,256,128]->[1,256], preserves raw BGR 0-255 for 0287, and L2-normalizes."""
    import sys
    import types

    captured = {}

    class FakeIO:
        def __init__(self, name, shape):
            self.name = name
            self.shape = shape

    class FakeSession:
        def __init__(self, path, providers=None):
            self.path = path
            self.providers = providers

        def get_inputs(self):
            return [FakeIO("data", [1, 3, 256, 128])]

        def get_outputs(self):
            return [FakeIO("reid_embedding", [1, 256])]

        def run(self, out_names, feed):
            captured["inp"] = feed["data"].copy()
            vec = np.arange(1, 257, dtype=np.float32).reshape(1, 256)
            return [vec]

    fake_ort = types.SimpleNamespace(InferenceSession=FakeSession)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    reid = ONNXReIDExtractor("dummy_0287.onnx", input_hw=(256, 128), expected_dim=256, preprocess_mode="bgr_raw")
    crop = np.full((120, 60, 3), [185, 95, 25], dtype=np.uint8)
    feat = reid.extract_feature(crop)
    assert feat is not None and feat.shape == (256,)
    assert abs(float(np.linalg.norm(feat)) - 1.0) < 1e-5
    assert captured["inp"].shape == (1, 3, 256, 128)
    assert abs(float(captured["inp"][0, 0, 0, 0]) - 185.0) < 1e-4  # B channel raw 0-255
    assert abs(float(captured["inp"][0, 2, 0, 0]) - 25.0) < 1e-4   # R channel raw 0-255
    assert reid.extract_feature(None) is None
    assert reid.extract_feature(np.zeros((4, 4, 3), dtype=np.uint8)) is None
    reid.close()
    assert reid.extract_feature(crop) is None


def test_compliant_board_profiles_and_demo_configs_load(monkeypatch):
    """Verify compliant board configs default to OpenVINO 0287 Re-ID with histogram fallback, and demo configs load."""
    expected_reid = {
        "jetson_orin_compliant": ("models/reid/person_reid_retail_0287_fp16.engine", "bgr_raw"),
        "rk3576_compliant": ("models/reid/person_reid_retail_0287_rk3576.rknn", "bgr_uint8"),
        "rk3588_compliant": ("models/reid/person_reid_retail_0287_rk3588.rknn", "bgr_uint8"),
    }
    for board_name, (exp_path, exp_prep) in expected_reid.items():
        cfg = load_board_config(board_name)
        assert cfg["detector_format"] == "yolox"
        assert cfg["reid_backend"] == "model"
        assert cfg["reid_model_path"] == exp_path
        assert cfg["reid_preprocess"] == exp_prep
        assert cfg["reid_input_size"] == [256, 128]
        assert cfg["reid_dim"] == 256
        assert "yolox_tiny" in cfg["detector_models"]

    # Verify REID_BACKEND=histogram override works cleanly without touching hardware Re-ID model
    import mall_flow.backends.tensorrt_backend as trt_mod

    class FakeTRTDet:
        def __init__(self, *a, **kw):
            pass

        def close(self):
            pass

    monkeypatch.setattr(trt_mod, "TRTPersonDetector", FakeTRTDet)
    monkeypatch.setenv("REID_BACKEND", "histogram")
    bundle = create_backend_bundle(
        {"EntranceCam": {"model_key": "yolox_tiny"}},
        board="jetson_orin_compliant",
    )
    assert isinstance(bundle.reid_extractor, HistogramReIDExtractor)
    assert bundle.reid_extractor.expected_dim == 256
    bundle.close()
    monkeypatch.delenv("REID_BACKEND", raising=False)

    # Verify demo floor layout and cameras load cleanly via ConfigManager
    monkeypatch.setenv("CAMERAS_CONFIG", str(REPO_ROOT / "configs" / "cameras_demo.yaml"))
    monkeypatch.setenv("FLOOR_LAYOUT_CONFIG", str(REPO_ROOT / "configs" / "floor_layout_demo.yaml"))
    cm = ConfigManager(config_dir=str(REPO_ROOT / "configs"))
    cams = cm.get_cameras_config()
    assert set(cams.keys()) == {"EntranceCam", "CorridorCam", "PromenadeCam"}
    assert all(c["model_key"] == "yolox_tiny" for c in cams.values())

    bounds = cm.get_resolved_floor_bounds()
    assert bounds == (0.0, 0.0, 30.0, 16.0)
    layout = cm.get_floor_layout()
    assert layout["map_image"]["url"] == "/static/images/demo_floor_plan.png"
    assert (REPO_ROOT / "mall_flow/api/static/images/demo_floor_plan.png").is_file()

    # Verify demo homographies project image centers cleanly inside demo floor bounds
    # AND shared source ground points agree across overlapping virtual cameras (< 1e-4 m)
    import mall_flow.calib.projector as proj_mod
    monkeypatch.setattr(proj_mod, "config_manager", cm)
    projector = CoordinateProjector()
    for cam_id in ("EntranceCam", "CorridorCam", "PromenadeCam"):
        res = projector.project_with_covariance((540, 200, 740, 600), cam_id, confidence=0.85, frame_width=1280, frame_height=720)
        assert res is not None
        (wx, wy), cov, q = res
        assert 0.0 <= wx <= 30.0 and 0.0 <= wy <= 16.0
        assert cov.shape == (2, 2) and 0.0 < q <= 1.0

    # Verify exact crop-homography consistency across overlapping pairs
    for src_pt, pair in (
        ((740.0, 800.0), ("EntranceCam", "CorridorCam")),
        ((1180.0, 800.0), ("CorridorCam", "PromenadeCam")),
    ):
        pts = []
        for cam_id in pair:
            h_path = REPO_ROOT / cams[cam_id]["homography_path"]
            h_meta = json.loads(h_path.read_text(encoding="utf-8"))
            x0, y0, cw, ch = h_meta["crop_rect_1920x1080"]
            ow, oh = h_meta["output_size"]
            uc = (src_pt[0] - x0) * (ow / cw)
            vc = (src_pt[1] - y0) * (oh / ch)
            wpos = projector.project_to_world((uc - 10, vc - 40, uc + 10, vc), cam_id)
            assert wpos is not None
            pts.append(wpos)
        err = float(np.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]))
        assert err < 1e-4, f"Overlap projection mismatch {pair}: {err}m"

    # Verify demo_sources.csv records only CC0 / Public domain videos with 64-hex SHA256
    sources_csv = REPO_ROOT / "configs" / "demo_sources.csv"
    assert sources_csv.is_file()
    with sources_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    for row in rows:
        assert row["license"] in ("CC0", "Public domain")
        assert len(row["sha256"]) == 64
        assert int(row["bytes"]) > 0
        assert row["source_url"].startswith("https://")


def test_download_models_commercial_redistributable_gate_and_base_url(tmp_path):
    """Verify commercial_redistributable=false blocks downloads even when commercial_use=true, and --base-url enforces SHA256."""
    serve_dir = tmp_path / "cdn"
    serve_dir.mkdir()
    payload = b"yolox-compliant-onnx-bytes"
    sha = hashlib.sha256(payload).hexdigest()
    (serve_dir / "yolox_tiny_coco_640.onnx").write_bytes(payload)

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(serve_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]

    try:
        manifest_path = tmp_path / "manifest.json"
        manifest_data = {
            "schema_version": "1.1",
            "models": [
                {
                    "id": "yolox_tiny_test",
                    "boards": ["jetson_orin_compliant"],
                    "target_path": "yolox_tiny_coco_640.onnx",
                    "artifact_file": "yolox_tiny_coco_640.onnx",
                    "url": None,
                    "sha256": sha,
                    "bytes": len(payload),
                    "code_license": "Apache-2.0",
                    "weights_license": "Apache-2.0",
                    "dataset_license": "COCO 2017 (CC BY 4.0 annotations)",
                    "commercial_use": True,
                    "commercial_redistributable": True,
                    "status": "staged_local",
                },
                {
                    "id": "eula_non_redistributable",
                    "boards": ["jetson_eula"],
                    "target_path": "reid/tao.onnx",
                    "artifact_file": "yolox_tiny_coco_640.onnx",
                    "url": f"http://127.0.0.1:{port}/yolox_tiny_coco_640.onnx",
                    "sha256": sha,
                    "bytes": len(payload),
                    "code_license": "Proprietary",
                    "weights_license": "NVIDIA EULA (no standalone CDN redistribution)",
                    "dataset_license": "Undisclosed",
                    "commercial_use": True,
                    "commercial_redistributable": False,
                    "status": "blocked_redistribution",
                },
            ],
        }
        manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
        models_dir = tmp_path / "models"

        # 1. commercial_redistributable=false must be blocked even though commercial_use=true
        assert dm.main([
            "--manifest", str(manifest_path),
            "--models-dir", str(models_dir),
            "--board", "jetson_eula",
            "--download",
        ]) == 1
        assert not (models_dir / "reid/tao.onnx").exists()

        # 2. --base-url downloads staged artifact atomically and verifies SHA256
        assert dm.main([
            "--manifest", str(manifest_path),
            "--models-dir", str(models_dir),
            "--board", "jetson_orin_compliant",
            "--base-url", f"http://127.0.0.1:{port}",
            "--download",
        ]) == 0
        assert (models_dir / "yolox_tiny_coco_640.onnx").read_bytes() == payload
        assert dm.main([
            "--manifest", str(manifest_path),
            "--models-dir", str(models_dir),
            "--board", "jetson_orin_compliant",
            "--verify",
        ]) == 0
    finally:
        server.shutdown()
        server.server_close()


def test_default_manifest_compliant_entries_and_blocks():
    """Verify repo configs/models_manifest.json pins YOLOX + owner-approved 0287 while strictly blocking AGPL/NC/legacy-0267."""
    manifest = dm.load_manifest(dm.DEFAULT_MANIFEST)
    by_id = {m["id"]: m for m in manifest["models"]}

    for allowed_id in (
        "yolox_tiny_coco_640_onnx",
        "yolox_tiny_coco_640_rk3576",
        "yolox_tiny_coco_640_rk3588",
        "person_reid_retail_0287_onnx",
        "person_reid_retail_0287_rk3576",
        "person_reid_retail_0287_rk3588",
    ):
        entry = by_id[allowed_id]
        assert entry["commercial_redistributable"] is True
        assert dm.is_entry_commercial_allowed(entry) is True
        assert len(entry["sha256"]) == 64
        assert int(entry["bytes"]) > 0
        assert entry["status"] == "published_cdn"
        assert entry["url"].startswith(
            "https://sensecraft-statics.seeed.cc/solution-app/mall_customer_flow/v1.0.1/models/"
        )

    demo_videos = manifest.get("demo_videos") or []
    assert len(demo_videos) == 4
    for dv in demo_videos:
        assert dv["commercial_redistributable"] is True
        assert dv["status"] == "published_cdn"
        assert len(dv["sha256"]) == 64
        assert int(dv["bytes"]) > 0
        assert dv["url"].startswith(
            "https://sensecraft-statics.seeed.cc/solution-app/mall_customer_flow/v1.0.3/demo-videos/"
        )

    for ov_id in (
        "person_reid_retail_0287_onnx",
        "person_reid_retail_0287_rk3576",
        "person_reid_retail_0287_rk3588",
    ):
        assert by_id[ov_id].get("owner_approved") is True
        assert "#4045" in by_id[ov_id]["dataset_license"]
        assert "Human Rights" in by_id[ov_id]["weights_license"]

    # All AGPL / MSMT17 / legacy broken opset-9 0267 models MUST remain commercial_redistributable=False
    for blocked_id in (
        "yolo11n_pt",
        "yolov8n_onnx",
        "yolo11n_onnx",
        "osnet_x0_5_onnx",
        "yolov8n_rk3576",
        "osnet_x0_5_rk3576",
        "yolov8n_rk3588",
        "osnet_x0_5_rk3588",
        "openvino_reid_retail_0287_onnx",
    ):
        assert by_id[blocked_id]["commercial_redistributable"] is False
        assert dm.is_entry_commercial_allowed(by_id[blocked_id]) is False


def test_web_ui_index_returns_http_200():
    """Regression guard: GET / must render index.html with Starlette 1.x+ compatible TemplateResponse."""
    from fastapi.testclient import TestClient
    from mall_flow.api.async_main import app

    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "main.js" in resp.text

