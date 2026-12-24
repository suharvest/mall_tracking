"""Unit tests for API_HOST configurability, demo/env camera templates, and model verification."""

from __future__ import annotations

import functools
import hashlib
import http.server
import json
import threading
from pathlib import Path

import pytest

from mall_flow.utils.config import (
    ConfigManager,
    DEFAULT_REID_THRESHOLDS_BY_BACKEND,
    expand_env_vars,
    get_env_config,
    resolve_fusion_feature_threshold,
    validate_camera_sources,
)
from run_pipeline import AsyncPipeline, is_loopback_host, resolve_api_bind
from scripts import download_models as dm

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_resolve_api_bind_defaults_and_overrides():
    assert resolve_api_bind(env={}) == ("127.0.0.1", 8000)
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("::1") is True
    assert is_loopback_host("0.0.0.0") is False
    assert is_loopback_host("192.168.1.50") is False

    assert resolve_api_bind(env={"API_HOST": "0.0.0.0", "API_PORT": "9000"}) == ("0.0.0.0", 9000)
    assert resolve_api_bind(
        cli_host="10.0.0.5",
        cli_port=8080,
        env={"API_HOST": "0.0.0.0", "API_PORT": "9000"},
    ) == ("10.0.0.5", 8080)

    with pytest.raises(ValueError, match="API_HOST"):
        resolve_api_bind(cli_host="   ", env={})
    with pytest.raises(ValueError, match="API_PORT"):
        resolve_api_bind(cli_port=70000, env={})


def test_cameras_enhanced_has_no_hardcoded_citic_paths_and_expands_env(monkeypatch):
    raw = (REPO_ROOT / "configs" / "cameras_enhanced.yaml").read_text(encoding="utf-8")
    assert "citic-mtmc-dataset" not in raw

    monkeypatch.setenv("CAM_HALLWIDE_URL", "rtsp://admin:pass@192.168.1.64:554/media/video1")
    monkeypatch.delenv("CAM_HALLSEG_URL", raising=False)
    cm = ConfigManager(config_dir=str(REPO_ROOT / "configs"))
    cams = cm.get_cameras_config()
    assert cams["HallWide"]["url"] == "rtsp://admin:pass@192.168.1.64:554/media/video1"
    assert cams["HallSeg"]["url"] == "data/demo/HallSeg.mp4"


def test_cameras_demo_template_loads_via_env_and_validates_sources(monkeypatch, tmp_path):
    demo_cfg = REPO_ROOT / "configs" / "cameras_demo.yaml"
    assert demo_cfg.is_file()

    monkeypatch.setenv("CAMERAS_CONFIG", str(demo_cfg))
    monkeypatch.setenv("DEMO_CAM1_URL", "rtsp://user:pw@10.0.0.10:554/media/video1")
    local_clip = tmp_path / "corridor.mp4"
    local_clip.write_bytes(b"fake-mp4")
    monkeypatch.setenv("DEMO_CAM2_URL", str(local_clip))

    cm = ConfigManager(config_dir=str(REPO_ROOT / "configs"))
    cams = cm.get_cameras_config()
    assert set(cams.keys()) == {"EntranceCam", "CorridorCam", "PromenadeCam"}
    clip3 = tmp_path / "promenade.mp4"
    clip3.write_bytes(b"fake-mp4-3")
    monkeypatch.setenv("DEMO_CAM3_URL", str(clip3))
    cm.reload()
    cams = cm.get_cameras_config()
    assert validate_camera_sources(cams) == []

    monkeypatch.setenv("DEMO_CAM2_URL", str(tmp_path / "missing.mp4"))
    cm.reload()
    issues = validate_camera_sources(cm.get_cameras_config())
    assert len(issues) == 1 and "CorridorCam" in issues[0]


def test_config_manager_missing_file_does_not_crash(tmp_path):
    cm = ConfigManager(
        config_dir=str(tmp_path),
        cameras_config_path=str(tmp_path / "nonexistent.yaml"),
    )
    assert cm.get_cameras_config() == {}
    assert expand_env_vars("${UNSET_VAR:-fallback}", env={}) == "fallback"
    assert expand_env_vars("${UNSET_NO_DEFAULT}", env={}) == "${UNSET_NO_DEFAULT}"


def test_default_manifest_lists_license_metadata():
    manifest = dm.load_manifest(dm.DEFAULT_MANIFEST)
    entries = dm.select_entries(manifest, board="jetson_orin")
    assert len(entries) >= 2
    assert all("weights_license" in e and "dataset_license" in e for e in entries)
    assert dm.main(["--list", "--board", "jetson_orin"]) == 0


def test_download_models_license_gate_atomic_sha256_and_verify(tmp_path):
    serve_dir = tmp_path / "serve"
    serve_dir.mkdir()
    good_payload = b"commercial-safe-model-bytes-v1"
    good_sha = hashlib.sha256(good_payload).hexdigest()
    (serve_dir / "good.onnx").write_bytes(good_payload)

    bad_payload = b"corrupted-bytes"
    (serve_dir / "bad.onnx").write_bytes(bad_payload)

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(serve_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]

    try:
        manifest_path = tmp_path / "manifest.json"
        manifest_data = {
            "schema_version": "1.0",
            "models": [
                {
                    "id": "good_commercial",
                    "boards": ["jetson_orin"],
                    "target_path": "good.onnx",
                    "url": f"http://127.0.0.1:{port}/good.onnx",
                    "sha256": good_sha,
                    "bytes": len(good_payload),
                    "weights_license": "Apache-2.0",
                    "dataset_license": "Internal Commercial",
                    "commercial_use": True,
                    "status": "published",
                },
                {
                    "id": "agpl_eval",
                    "boards": ["pytorch_cpu"],
                    "target_path": "agpl.pt",
                    "url": f"http://127.0.0.1:{port}/good.onnx",
                    "sha256": good_sha,
                    "bytes": len(good_payload),
                    "weights_license": "AGPL-3.0",
                    "dataset_license": "COCO 2017",
                    "commercial_use": False,
                    "status": "upstream_agpl",
                },
                {
                    "id": "bad_checksum",
                    "boards": ["rk3588"],
                    "target_path": "bad.rknn",
                    "url": f"http://127.0.0.1:{port}/bad.onnx",
                    "sha256": good_sha,
                    "bytes": len(bad_payload),
                    "weights_license": "Apache-2.0",
                    "dataset_license": "Internal Commercial",
                    "commercial_use": True,
                    "status": "published",
                },
            ],
        }
        manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
        models_dir = tmp_path / "models"

        # 1. Verify fails closed when file is missing
        assert dm.main(["--manifest", str(manifest_path), "--models-dir", str(models_dir), "--board", "jetson_orin", "--verify"]) == 1

        # 2. Commercial model downloads atomically and verifies cleanly
        assert dm.main(["--manifest", str(manifest_path), "--models-dir", str(models_dir), "--board", "jetson_orin", "--download"]) == 0
        assert (models_dir / "good.onnx").read_bytes() == good_payload
        assert dm.main(["--manifest", str(manifest_path), "--models-dir", str(models_dir), "--board", "jetson_orin", "--verify"]) == 0

        # 3. Non-commercial/AGPL model is blocked without explicit opt-in, allowed with opt-in
        assert dm.main(["--manifest", str(manifest_path), "--models-dir", str(models_dir), "--board", "pytorch_cpu", "--download"]) == 1
        assert not (models_dir / "agpl.pt").exists()
        assert dm.main([
            "--manifest", str(manifest_path),
            "--models-dir", str(models_dir),
            "--board", "pytorch_cpu",
            "--download",
            "--accept-noncommercial-licenses",
        ]) == 0
        assert (models_dir / "agpl.pt").read_bytes() == good_payload

        # 4. SHA256 mismatch fails and leaves neither target file nor .part leftovers
        assert dm.main(["--manifest", str(manifest_path), "--models-dir", str(models_dir), "--board", "rk3588", "--download"]) == 1
        assert not (models_dir / "bad.rknn").exists()
        assert list(models_dir.glob("*.part")) == []
    finally:
        server.shutdown()
        server.server_close()


def test_env_config_canonical_lowercase_keys_and_pipeline_yolo_confidence(monkeypatch, tmp_path):
    """Regression: run_pipeline.initialize_backends must honor YOLO_CONFIDENCE/YOLO_IOU_THRESHOLD via lowercase env_config keys."""
    import mall_flow.backends as backends_mod
    import mall_flow.utils.config as cfg_mod

    env_file = tmp_path / "empty.env"
    env_file.write_text("", encoding="utf-8")
    monkeypatch.setenv("YOLO_CONFIDENCE", "0.62")
    monkeypatch.setenv("YOLO_IOU_THRESHOLD", "0.42")
    monkeypatch.setenv("REMOTE_TORCH_DEVICE", "cuda")
    monkeypatch.setenv("REID_DEVICE", "cuda:0")
    monkeypatch.setenv("REID_BATCH_SIZE", "16")

    cfg = get_env_config(str(env_file))
    assert cfg["yolo_confidence"] == pytest.approx(0.62)
    assert cfg["yolo_iou_threshold"] == pytest.approx(0.42)
    assert cfg["torch_device"] == "cuda"
    assert cfg["reid_device"] == "cuda:0"
    assert cfg["reid_batch_size"] == 16

    captured = {}

    class FakeBundle:
        backend_name = "tensorrt"
        detectors = {}
        reid_extractor = None

        def close(self):
            pass

    def fake_create_bundle(camera_configs, backend=None, board=None, confidence=0.35, iou_threshold=0.5, **kw):
        captured["confidence"] = confidence
        captured["iou_threshold"] = iou_threshold
        return FakeBundle()

    monkeypatch.setattr(backends_mod, "create_backend_bundle", fake_create_bundle)
    monkeypatch.setattr(cfg_mod.config_manager, "_env_config", cfg)
    pipe = AsyncPipeline(backend="tensorrt", board="jetson_orin_compliant")
    pipe.initialize_backends()
    assert captured["confidence"] == pytest.approx(0.62)
    assert captured["iou_threshold"] == pytest.approx(0.42)
    for trk in pipe.optin_trackers.values():
        assert trk.track_high_thresh >= 0.62
        assert trk.new_track_thresh >= 0.62


def test_resolve_fusion_feature_threshold_per_backend_and_explicit_overrides():
    """Verify calibrated per-backend defaults never override explicit YAML or FUSION_FEATURE_THRESHOLD env."""
    assert DEFAULT_REID_THRESHOLDS_BY_BACKEND["model"] == pytest.approx(0.25)
    assert DEFAULT_REID_THRESHOLDS_BY_BACKEND["histogram"] == pytest.approx(0.90)

    # 1. Per-backend defaults when neither env nor YAML specifies threshold
    assert resolve_fusion_feature_threshold(reid_backend="model", fusion_cfg={}, env={}) == pytest.approx(0.25)
    assert resolve_fusion_feature_threshold(reid_backend="onnx", fusion_cfg={}, env={}) == pytest.approx(0.25)
    assert resolve_fusion_feature_threshold(reid_backend="histogram", fusion_cfg={}, env={}) == pytest.approx(0.90)
    assert resolve_fusion_feature_threshold(reid_backend="osnet", fusion_cfg={}, env={}) == pytest.approx(0.65)
    assert resolve_fusion_feature_threshold(reid_backend=None, fusion_cfg={}, env={"REID_BACKEND": "histogram"}) == pytest.approx(0.90)

    # 2. Explicit YAML fusion.reid_threshold overrides backend default
    assert resolve_fusion_feature_threshold(
        reid_backend="model",
        fusion_cfg={"reid_threshold": 0.48},
        env={},
    ) == pytest.approx(0.48)
    assert resolve_fusion_feature_threshold(
        reid_backend="histogram",
        fusion_cfg={"reid_threshold": 0.77},
        env={},
    ) == pytest.approx(0.77)

    # 3. Explicit FUSION_FEATURE_THRESHOLD env overrides both YAML and backend default
    assert resolve_fusion_feature_threshold(
        reid_backend="model",
        fusion_cfg={"reid_threshold": 0.48},
        env={"FUSION_FEATURE_THRESHOLD": "0.33"},
    ) == pytest.approx(0.33)
