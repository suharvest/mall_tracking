"""多平台视觉基座单元测试（Letterbox/NMS、TRT/RKNN 解码、无 Torch 导入、fail-closed、异维隔离与跨后端一致性）"""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mall_flow.backends import (
    BackendBundle,
    DetectionBox,
    create_backend_bundle,
    load_board_config,
    resolve_backend_name,
    sanitize_embedding,
)
from mall_flow.backends.base import letterbox_rgb, nms_xyxy, unletterbox_xyxy
from mall_flow.backends.rknn_backend import decode_rknn_dfl
from mall_flow.backends.tensorrt_backend import decode_trt_yolo, read_plan
from mall_flow.detect.local_tracker import LocalTracker
from mall_flow.fusion.async_service import AsyncCameraObservation, AsyncFusionCore

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_torch_free_import_in_clean_subprocess():
    """在禁用 torch 与 ultralytics 的环境中应能正常导入 LocalTracker、融合核心与端侧解码器"""
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys; sys.modules['torch']=None; sys.modules['ultralytics']=None; "
            "from mall_flow.detect import LocalTracker; "
            "from mall_flow.fusion.async_service import AsyncFusionCore; "
            "from mall_flow.backends.rknn_backend import decode_rknn_dfl; "
            "from mall_flow.backends.tensorrt_backend import decode_trt_yolo; "
            "print('OK')"
        ),
    ]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    assert "OK" in res.stdout


def test_odd_padding_letterbox_exact_roundtrip():
    """非方形奇数填充 1920x1083 -> 640x640（垂直总填充 279px: top=139, bottom=140）反算无 0.5px 偏移"""
    img = np.zeros((1083, 1920, 3), dtype=np.uint8)
    padded, info = letterbox_rgb(img, 640, 640)
    assert padded.shape == (640, 640, 3)
    assert info.left == 0
    assert info.top == 139  # 640 - 361 = 279 -> 279 // 2 = 139

    # 原图框 (300, 150, 900, 750) 正向映射到模型画布后再反算回原图
    orig = np.array([[300.0, 150.0, 900.0, 750.0]], dtype=np.float32)
    model_boxes = orig.copy()
    model_boxes[:, [0, 2]] = orig[:, [0, 2]] * info.scale + info.left
    model_boxes[:, [1, 3]] = orig[:, [1, 3]] * info.scale + info.top
    recovered = unletterbox_xyxy(model_boxes, info)
    assert np.allclose(recovered, orig, atol=1e-4)


def test_trt_read_plan_and_decode_both_layouts(tmp_path):
    """验证 read_plan 剥离 Ultralytics 4字节+JSON头，且 decode_trt_yolo 支持 [1,84,N] 与 [1,N,84]"""
    eng_path = tmp_path / "test_dummy.engine"
    meta = b'{"imgsz":[640,640]}'
    plan_payload = b"TRT_RAW_PLAN_BYTES"
    eng_path.write_bytes(len(meta).to_bytes(4, "little") + meta + plan_payload)
    raw, parsed = read_plan(str(eng_path))
    assert raw == plan_payload
    assert parsed["imgsz"] == [640, 640]

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _, info = letterbox_rgb(img, 640, 640)
    out = np.zeros((1, 84, 8400), dtype=np.float32)
    # 在模型画布放入 cx=320, cy=320, w=100, h=200, person score=0.9
    out[0, 0, 0], out[0, 1, 0], out[0, 2, 0], out[0, 3, 0], out[0, 4, 0] = 320.0, 320.0, 100.0, 200.0, 0.9
    boxes1 = decode_trt_yolo(out, info, conf_thresh=0.25)
    boxes2 = decode_trt_yolo(out.transpose(0, 2, 1), info, conf_thresh=0.25)
    assert len(boxes1) == 1 and len(boxes2) == 1
    assert abs(boxes1[0].x1 - boxes2[0].x1) < 1e-4
    # 端到端 NMS 导出 [1, 300, 6] 与非声明形状 [1, 300, 84] / [1, 8400, 100] / [1, 84, 1000] 必须被拒绝
    for bad_shape in ((1, 300, 6), (1, 300, 84), (1, 8400, 100), (1, 84, 1000)):
        with pytest.raises(ValueError, match="仅支持"):
            decode_trt_yolo(np.zeros(bad_shape, dtype=np.float32), info, conf_thresh=0.25)

    # 纯 padding 框不得在 NMS 中压制可见框（复现 120x640 场景：高分 padding 框与可见框 IoU=2/3）
    img_pad = np.zeros((120, 640, 3), dtype=np.uint8)
    _, info_pad = letterbox_rgb(img_pad, 640, 640)  # top=260, bottom=260, visible y in [260, 380]
    out_pad = np.zeros((1, 84, 8400), dtype=np.float32)
    # idx 0: 纯 padding 框 y=[240, 260] (cx=300, cy=250, w=100, h=20), score=0.99
    out_pad[0, 0, 0], out_pad[0, 1, 0], out_pad[0, 2, 0], out_pad[0, 3, 0], out_pad[0, 4, 0] = 300.0, 250.0, 100.0, 20.0, 0.99
    # idx 1: 部分可见框 y=[245, 265] (cx=300, cy=255, w=100, h=20), score=0.80 (与 idx 0 IoU=15/25=0.60 > 0.45)
    out_pad[0, 0, 1], out_pad[0, 1, 1], out_pad[0, 2, 1], out_pad[0, 3, 1], out_pad[0, 4, 1] = 300.0, 255.0, 100.0, 20.0, 0.80
    vis_boxes = decode_trt_yolo(out_pad, info_pad, conf_thresh=0.25)
    assert len(vis_boxes) == 1 and abs(vis_boxes[0].score - 0.80) < 1e-4 and abs(vis_boxes[0].y2 - 5.0) < 1e-3

    # 非有限分数/NaN 框不得在 NMS 中压制有效框
    out_nan = out.copy()
    out_nan[0, 0, 1], out_nan[0, 4, 1] = np.nan, 0.99
    boxes_nan = decode_trt_yolo(out_nan, info, conf_thresh=0.25)
    assert len(boxes_nan) == 1 and abs(boxes_nan[0].x1 - 810.0) < 1.0


def test_rknn_dfl_decode_nchw_and_nhwc():
    """验证 RKNN raw DFL head（logits + 64ch box, strides 8/16/32）在 NCHW 与 NHWC 下均可准确解码并反算原图"""
    img = np.zeros((1083, 1920, 3), dtype=np.uint8)
    _, info = letterbox_rgb(img, 640, 640)

    # 构造 3 个 stride (80x80, 40x40, 20x20)；仅在 stride=32 (20x20) 网格 (gx=10, gy=10) 激活
    cls_8 = np.full((1, 1, 80, 80), -10.0, dtype=np.float32)
    box_8 = np.full((1, 64, 80, 80), -10.0, dtype=np.float32)
    cls_16 = np.full((1, 1, 40, 40), -10.0, dtype=np.float32)
    box_16 = np.full((1, 64, 40, 40), -10.0, dtype=np.float32)
    cls_20 = np.full((1, 1, 20, 20), -10.0, dtype=np.float32)
    cls_20[0, 0, 10, 10] = 3.0  # sigmoid(3.0) ≈ 0.9526
    box_20 = np.full((1, 64, 20, 20), -10.0, dtype=np.float32)
    for side in range(4):
        box_20[0, side * 16 + 2, 10, 10] = 10.0

    nchw_outs = [cls_8, box_8, cls_16, box_16, cls_20, box_20]
    nhwc_outs = [t.transpose(0, 2, 3, 1) for t in nchw_outs]
    b1 = decode_rknn_dfl(nchw_outs, info, conf_thresh=0.5)
    b2 = decode_rknn_dfl(nhwc_outs, info, conf_thresh=0.5)
    assert len(b1) == 1 and len(b2) == 1
    assert b1[0].score > 0.9
    assert abs(b1[0].x1 - b2[0].x1) < 1e-4

    # int8 未反量化张量必须被明确拒绝，禁止当成 float32 logits
    with pytest.raises(ValueError, match="float32"):
        decode_rknn_dfl([t.astype(np.int8) for t in nchw_outs], info, conf_thresh=0.5)


def test_backend_precedence_and_fail_closed_cleanup(monkeypatch, tmp_path):
    """验证优先级、缺SDK fail-closed、auto+board回退、严格权重校验以及 CLI 非零退出"""
    monkeypatch.delenv("INFERENCE_BACKEND", raising=False)
    monkeypatch.delenv("BOARD", raising=False)
    assert resolve_backend_name(None, None) == "pytorch"
    assert resolve_backend_name(None, load_board_config("rk3588")) == "rknn"
    assert resolve_backend_name("tensorrt", load_board_config("rk3588")) == "tensorrt"

    with pytest.raises(ValueError, match="冲突"):
        create_backend_bundle({"cam0": {"model_key": "yolov8n"}}, backend="tensorrt", board="rk3588")

    # 显式指定空板卡或非法 backend 的板卡配置必须 fail-closed（即使用 --backend auto 也不得跳过）
    empty_board = tmp_path / "empty_board.yaml"
    empty_board.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="backend"):
        create_backend_bundle({"cam0": {"model_key": "yolov8n"}}, board=str(empty_board))
    bad_board = tmp_path / "bad_board.yaml"
    bad_board.write_text("backend: typo\n", encoding="utf-8")
    with pytest.raises(ValueError, match="不支持"):
        create_backend_bundle({"cam0": {"model_key": "yolov8n"}}, backend="auto", board=str(bad_board))

    # 显式指定 hardware backend 但模型缺失时必须确定性 fail-closed，不得回退到 pytorch
    missing_rknn_board = tmp_path / "missing_rknn.yaml"
    missing_rknn_board.write_text("backend: rknn\ndetector_models:\n  default: /nonexistent/det.rknn\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        create_backend_bundle({"cam0": {}}, backend="rknn", board=str(missing_rknn_board))
    missing_trt_board = tmp_path / "missing_trt.yaml"
    missing_trt_board.write_text("backend: tensorrt\ndetector_models:\n  default: /nonexistent/det.engine\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        create_backend_bundle({"cam0": {}}, backend="tensorrt", board=str(missing_trt_board))

    # AsyncPipeline(backend="pytorch") 必须被显式拒绝，避免在 opt-in 契约之外启用 LocalTracker
    from run_pipeline import AsyncPipeline
    with pytest.raises(ValueError, match="opt-in"):
        AsyncPipeline(backend="pytorch")

    # 空白 backend / 空白 BOARD 参数不得屏蔽环境选择或触发空板卡路径错误
    monkeypatch.setenv("INFERENCE_BACKEND", "rknn")
    monkeypatch.setenv("BOARD", " ")
    p_blank = AsyncPipeline(backend=" ", board=" ")
    assert p_blank._use_backend_bundle is True
    assert p_blank.board_arg is None
    with pytest.raises(FileNotFoundError, match="yolov8n_rk3588.rknn"):
        create_backend_bundle({"cam0": {}}, backend=p_blank.backend_arg, board=p_blank.board_arg)
    monkeypatch.delenv("INFERENCE_BACKEND", raising=False)
    monkeypatch.delenv("BOARD", raising=False)

    # dotenv-only 选择：分别独立验证 INFERENCE_BACKEND=rknn 与 BOARD=<path> 均可单独触发 fail-closed
    import os
    env_clean = os.environ.copy()
    env_clean.pop("INFERENCE_BACKEND", None)
    env_clean.pop("BOARD", None)
    for idx, (env_line, check_fn) in enumerate([
        (
            "INFERENCE_BACKEND=rknn\n",
            lambda out: (
                "FileNotFoundError: RKNN 模型不存在" in out
                or "ModuleNotFoundError: No module named 'rknnlite'" in out
            )
            and ("yolov8n_rk3588.rknn" in out or "rknnlite" in out),
        ),
        (f"BOARD={missing_rknn_board}\n", lambda out: "FileNotFoundError" in out and "/nonexistent/det.rknn" in out),
    ]):
        dotenv_file = tmp_path / f"system_{idx}.env"
        dotenv_file.write_text(env_line, encoding="utf-8")
        sub_code = (
            "import asyncio\n"
            "from mall_flow.utils import config as cfg_mod\n"
            "orig = cfg_mod.get_env_config\n"
            f"cfg_mod.get_env_config = lambda _p=None: orig({str(dotenv_file)!r})\n"
            "from run_pipeline import AsyncPipeline\n"
            "p = AsyncPipeline()\n"
            "assert p._use_backend_bundle is True\n"
            "asyncio.run(p.start())\n"
        )
        proc_env = subprocess.run(
            [sys.executable, "-c", sub_code],
            cwd=str(REPO_ROOT),
            env=env_clean,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc_env.returncode != 0
        assert check_fn(proc_env.stderr + proc_env.stdout)

    # 通过真实 _build_single_backend 回滚路径验证：TRT 检测器成功但 TRT Re-ID 失败时，必须自动 close 检测器
    det_closed = 0
    pt_closed = 0

    class DummyDet:
        def detect(self, f, conf_thresh=None):
            return []
        def close(self):
            nonlocal det_closed
            det_closed += 1

    class DummyPtDet:
        def detect(self, f, conf_thresh=None):
            return []
        def close(self):
            nonlocal pt_closed
            pt_closed += 1

    class DummyPtReid:
        def extract_feature(self, c):
            return None
        def extract_batch(self, cs):
            return [None] * len(cs)
        def close(self):
            nonlocal pt_closed
            pt_closed += 1

    # PyTorchReIDExtractor 指定不存在权重或空 state_dict 权重必须 fail-closed
    from mall_flow.backends.pytorch_backend import PyTorchReIDExtractor
    with pytest.raises(FileNotFoundError):
        PyTorchReIDExtractor(model_path="/nonexistent/reid_weights.pth", device="cpu")
    import torch
    empty_ckpt = tmp_path / "empty_reid.pth"
    torch.save({"state_dict": {}}, empty_ckpt)
    with pytest.raises(RuntimeError, match="权重"):
        PyTorchReIDExtractor(model_path=str(empty_ckpt), device="cpu")
    with pytest.raises(ValueError, match="维度"):
        PyTorchReIDExtractor(device="cpu", expected_dim=128)

    import mall_flow.backends.tensorrt_backend as trt_mod
    import mall_flow.backends.rknn_backend as rknn_mod
    import mall_flow.backends.pytorch_backend as pt_mod

    monkeypatch.setattr(trt_mod, "TRTPersonDetector", lambda *a, **kw: DummyDet())
    monkeypatch.setattr(trt_mod, "TRTReIDExtractor", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("trt reid failed")))
    monkeypatch.setattr(rknn_mod, "RKNNPersonDetector", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no rknn")))
    monkeypatch.setattr(pt_mod, "PyTorchPersonDetector", lambda *a, **kw: DummyPtDet())
    monkeypatch.setattr(pt_mod, "PyTorchReIDExtractor", lambda *a, **kw: DummyPtReid())

    bundle = create_backend_bundle({"cam0": {}}, backend="auto", board="rk3588")
    assert bundle.backend_name == "pytorch"
    assert det_closed == 1
    bundle.close()
    bundle.close()  # 幂等
    assert pt_closed == 2

    # CLI 指定冲突的 backend/board 必须以冲突错误确定性非零退出（不依赖宿主机环境）
    proc = subprocess.run(
        [sys.executable, "run_pipeline.py", "--backend", "rknn", "--board", "pytorch_cpu"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode != 0
    assert "冲突" in (proc.stderr + proc.stdout)


def test_local_tracker_low_score_and_per_camera_isolation(tmp_path):
    """验证 LocalTracker fuse_score=True 下低分框延续、过期后新ID、跨空帧速度与非法YAML拒绝"""
    cfg_fuse = tmp_path / "bt_fuse.yaml"
    cfg_fuse.write_text(
        "track_high_thresh: 0.25\ntrack_low_thresh: 0.05\nnew_track_thresh: 0.25\n"
        "track_buffer: 5\nmatch_thresh: 0.8\nfuse_score: true\n",
        encoding="utf-8",
    )
    t1 = LocalTracker(str(cfg_fuse))
    t2 = LocalTracker(str(cfg_fuse))

    # 第1帧高分建轨
    out1 = t1.update([DetectionBox(100, 100, 160, 260, score=0.85)], timestamp=1.0)
    out2 = t2.update([DetectionBox(500, 100, 560, 260, score=0.90)], timestamp=1.0)
    assert len(out1) == 1 and len(out2) == 1
    tid1 = out1[0]["local_track_id"]

    # 第2帧即使 fuse_score=True，0.10 低分遮挡框仍应延续 tid1
    out1_low = t1.update([DetectionBox(104, 102, 164, 262, score=0.10)], timestamp=1.2)
    assert len(out1_low) == 1
    assert out1_low[0]["local_track_id"] == tid1

    # 连续空帧超过 track_buffer 后过期，再次出现必须分配新 ID
    for k in range(t1.track_buffer + 2):
        assert t1.update([], timestamp=2.0 + k * 0.1) == []
    out1_new = t1.update([DetectionBox(104, 102, 164, 262, score=0.85)], timestamp=4.0)
    assert len(out1_new) == 1 and out1_new[0]["local_track_id"] != tid1

    # 非法 YAML 配置（.nan 或字符串 "false"）必须在初始化即拒绝
    bad_nan = tmp_path / "bad_nan.yaml"
    bad_nan.write_text("track_high_thresh: .nan\n", encoding="utf-8")
    with pytest.raises(ValueError):
        LocalTracker(str(bad_nan))
    bad_bool = tmp_path / "bad_bool.yaml"
    bad_bool.write_text('fuse_score: "false"\n', encoding="utf-8")
    with pytest.raises(ValueError):
        LocalTracker(str(bad_bool))
    with pytest.raises(FileNotFoundError):
        LocalTracker(str(tmp_path / "missing_bt.yaml"))

    # 验证丢失轨迹在低分阶段不得抢占活跃轨迹
    t_steal = LocalTracker(str(cfg_fuse))
    r1 = t_steal.update([
        DetectionBox(100, 100, 160, 260, score=0.90),
        DetectionBox(105, 100, 165, 260, score=0.85),
    ], timestamp=1.0)
    assert [r["local_track_id"] for r in r1] == [1, 2]
    # 第2帧仅 id=2 出现，id=1 进入 lost
    r2 = t_steal.update([DetectionBox(105, 100, 165, 260, score=0.85)], timestamp=1.2)
    assert [r["local_track_id"] for r in r2] == [2]
    # 第3帧仅出现低分框 0.10，必须延续活跃的 id=2，而非被 lost 的 id=1 抢走
    r3 = t_steal.update([DetectionBox(105, 100, 165, 260, score=0.10)], timestamp=1.4)
    assert [r["local_track_id"] for r in r3] == [2]

    # 验证预门控不会被低于阈值的边挤掉有效匹配
    t3 = LocalTracker()
    t3.match_thresh = 0.70  # min_sim = 0.30
    from mall_flow.detect.local_tracker import _STrack
    trks = [
        _STrack(1, np.array([0, 0, 10, 10], dtype=np.float32), np.zeros(2, dtype=np.float32), 0.9, 1),
        _STrack(2, np.array([100, 0, 110, 10], dtype=np.float32), np.zeros(2, dtype=np.float32), 0.9, 1),
    ]
    # 构造 sim 矩阵 [[0.31, 0.29], [0.29, 0.0]]：未预门控会选 (0,1)+(1,0)=0.58 然后全拒；预门控必须选 (0,0)=0.31
    import mall_flow.detect.local_tracker as lt_mod
    orig_iou = lt_mod._iou_matrix
    try:
        lt_mod._iou_matrix = lambda a, b: np.array([[0.31, 0.29], [0.29, 0.0]], dtype=np.float32)
        m, _, _ = t3._associate(trks, np.zeros((2, 4), dtype=np.float32), np.ones(2, dtype=np.float32), 0.70, use_fuse_score=False)
        assert m == [(0, 0)]
    finally:
        lt_mod._iou_matrix = orig_iou


@pytest.mark.asyncio
async def test_reid_sanitize_and_cross_dim_merge_rejection():
    """验证 NaN/零向量/float32溢出被正确处理，且 128维 vs 512维在同批、局部延续与合并时均严格隔离"""
    assert sanitize_embedding(np.zeros(512, dtype=np.float32)) is None
    assert sanitize_embedding(np.array([np.nan, 1.0], dtype=np.float32)) is None
    big = sanitize_embedding(np.array([1e30, 1e30], dtype=np.float32))
    assert big is not None and np.all(np.isfinite(big)) and abs(float(np.linalg.norm(big)) - 1.0) < 1e-4

    core = AsyncFusionCore(max_distance=1.5, min_hits=1, merge_interval_ticks=1)
    f128 = np.ones(128, dtype=np.float32)
    f512 = np.ones(512, dtype=np.float32)

    await core.process_observations([
        AsyncCameraObservation("camA", 1, 10.0, [0, 0, 50, 100], [5.0, 5.0], f128, 0.9),
        AsyncCameraObservation("camB", 2, 10.0, [0, 0, 50, 100], [5.1, 5.0], f512, 0.9),
    ])
    # 两条轨迹分别持有 128 维与 512 维特征，异维不得触发合并也不得抛异常
    assert len(core.global_tracks) == 2

    # 局部连续性也不得让同 (camA, local_id=1) 的 256 维观测直接并入 128 维全局轨迹
    f256 = np.ones(256, dtype=np.float32)
    await core.process_observations([
        AsyncCameraObservation("camA", 1, 10.2, [0, 0, 50, 100], [5.0, 5.0], f256, 0.9),
    ])
    assert len(core.global_tracks) == 3

    # 无特征轨迹同一 tick 收到 128维与 512维关联时，禁止两者同享同一个 GlobalID
    core2 = AsyncFusionCore(max_distance=1.5, min_hits=1, merge_interval_ticks=1)
    await core2.process_observations([
        AsyncCameraObservation("camA", 1, 20.0, [0, 0, 50, 100], [2.0, 2.0], None, 0.9),
    ])
    res_split = await core2.process_observations([
        AsyncCameraObservation("camA", 1, 20.2, [0, 0, 50, 100], [2.0, 2.0], f128, 0.9),
        AsyncCameraObservation("camB", 2, 20.2, [0, 0, 50, 100], [2.05, 2.0], f512, 0.9),
    ])
    assert res_split.id_mapping[("camA", 1)] != res_split.id_mapping[("camB", 2)]
    assert len(core2.global_tracks) == 2


@pytest.mark.asyncio
async def test_cross_backend_shared_fixture_consistency():
    """相同原图人物分别经 TRT raw head 与 RKNN DFL head 解码后，产出完全一致的 GlobalID 映射"""
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _, info = letterbox_rgb(img, 640, 640)

    # TRT 夹具：在模型画布中心 (336, 336, w=64, h=64) 放 1 个人，与 RKNN DFL 完全等价
    trt_out = np.zeros((1, 84, 8400), dtype=np.float32)
    trt_out[0, 0, 0], trt_out[0, 1, 0], trt_out[0, 2, 0], trt_out[0, 3, 0], trt_out[0, 4, 0] = 336.0, 336.0, 64.0, 64.0, 0.95
    trt_boxes = decode_trt_yolo(trt_out, info, conf_thresh=0.25)

    # RKNN 夹具：构造 3 个 stride，在 stride=32 (gx=10, gy=10 -> cx=336, cy=336, dist=1*32=32 -> w=64, h=64)
    c8, b8 = np.full((1, 1, 80, 80), -10.0, np.float32), np.full((1, 64, 80, 80), -10.0, np.float32)
    c16, b16 = np.full((1, 1, 40, 40), -10.0, np.float32), np.full((1, 64, 40, 40), -10.0, np.float32)
    c20, b20 = np.full((1, 1, 20, 20), -10.0, np.float32), np.full((1, 64, 20, 20), -10.0, np.float32)
    c20[0, 0, 10, 10] = 3.0
    for s in range(4):
        b20[0, s * 16 + 1, 10, 10] = 10.0
    rknn_boxes = decode_rknn_dfl([c8, b8, c16, b16, c20, b20], info, conf_thresh=0.25)
    assert len(trt_boxes) == 1 and len(rknn_boxes) == 1
    assert abs(trt_boxes[0].x1 - rknn_boxes[0].x1) < 1e-2
    assert abs(trt_boxes[0].y1 - rknn_boxes[0].y1) < 1e-2
    assert abs(trt_boxes[0].x2 - rknn_boxes[0].x2) < 1e-2
    assert abs(trt_boxes[0].y2 - rknn_boxes[0].y2) < 1e-2

    async def run_seq(boxes_seq):
        t_a, t_b = LocalTracker(), LocalTracker()
        core = AsyncFusionCore(max_distance=1.5, min_hits=2)
        f = np.ones(512, dtype=np.float32)
        mappings = []
        for step in range(3):
            ts = 100.0 + step * 0.2
            b_a = t_a.update(boxes_seq, ts)
            b_b = t_b.update(boxes_seq, ts)
            obs = [
                AsyncCameraObservation("camA", b_a[0]["local_track_id"], ts, list(b_a[0]["bbox"]), [10.0 + step * 0.2, 5.0], f, 0.9),
                AsyncCameraObservation("camB", b_b[0]["local_track_id"], ts, list(b_b[0]["bbox"]), [10.1 + step * 0.2, 5.0], f, 0.85),
            ]
            res = await core.process_observations(obs, frame_time=ts)
            mappings.append(dict(res.id_mapping))
        return mappings

    m_trt = await run_seq(trt_boxes)
    m_rknn = await run_seq(rknn_boxes)
    assert m_trt == m_rknn
    assert m_trt[-1] == {("camA", 1): 1000, ("camB", 1): 1000}


def test_mtmc_metrics_clear_and_identity_edge_cases():
    """验证 evaluate_mtmc_tracks：末尾漏检不计 Frag、跨空帧切换计 IDSW+Frag、多候选全局匹配 IDF1=1.0"""
    from mall_flow.eval.metrics import evaluate_mtmc_tracks

    # 1) 末尾漏检不计 Frag
    res_term = evaluate_mtmc_tracks(
        gt_records=[{"step": 0, "global_id": 1, "x": 0.0, "y": 0.0}, {"step": 1, "global_id": 1, "x": 0.0, "y": 0.0}],
        pred_records=[{"step": 0, "global_id": 10, "x": 0.0, "y": 0.0}],
    )
    assert res_term.fragmentations == 0

    # 2) 跨空帧换 ID：step0=10, step1=miss, step2=20 -> IDSW=1, Frag=1
    res_gap = evaluate_mtmc_tracks(
        gt_records=[
            {"step": 0, "global_id": 1, "x": 0.0, "y": 0.0},
            {"step": 1, "global_id": 1, "x": 0.0, "y": 0.0},
            {"step": 2, "global_id": 1, "x": 0.0, "y": 0.0},
        ],
        pred_records=[
            {"step": 0, "global_id": 10, "x": 0.0, "y": 0.0},
            {"step": 2, "global_id": 20, "x": 0.0, "y": 0.0},
        ],
    )
    assert res_gap.id_switches == 1 and res_gap.fragmentations == 1

    # 3) 多目标互换距离但都在阈值内：全局二分匹配应给 IDF1=1.0
    res_multi = evaluate_mtmc_tracks(
        gt_records=[
            {"step": 0, "global_id": 1, "x": 0.0, "y": 0.0},
            {"step": 0, "global_id": 2, "x": 0.5, "y": 0.0},
            {"step": 1, "global_id": 1, "x": 0.0, "y": 0.0},
            {"step": 1, "global_id": 2, "x": 0.5, "y": 0.0},
        ],
        pred_records=[
            {"step": 0, "global_id": 10, "x": 0.0, "y": 0.0},
            {"step": 0, "global_id": 20, "x": 0.5, "y": 0.0},
            {"step": 1, "global_id": 10, "x": 0.1, "y": 0.0},
            {"step": 1, "global_id": 20, "x": 0.6, "y": 0.0},
        ],
    )
    assert res_multi.idf1 == 1.0
    assert res_multi.id_switches == 0

    # 4) 重复 (step, global_id) 记录必须被拒绝
    with pytest.raises(ValueError, match="重复"):
        evaluate_mtmc_tracks(
            gt_records=[{"step": 0, "global_id": 1, "x": 0.0, "y": 0.0}, {"step": 0, "global_id": 1, "x": 0.0, "y": 0.0}],
            pred_records=[{"step": 0, "global_id": 10, "x": 0.0, "y": 0.0}],
        )

    # 5) 跨漏检帧时 CLEAR 优先级必须失效：step0 匹配 10，step1 漏检，step2 10@1.7m 与 20@0m 同在阈值内，应选 20 且 IDSW=1
    res_stale = evaluate_mtmc_tracks(
        gt_records=[
            {"step": 0, "global_id": 1, "x": 0.0, "y": 0.0},
            {"step": 1, "global_id": 1, "x": 0.0, "y": 0.0},
            {"step": 2, "global_id": 1, "x": 0.0, "y": 0.0},
        ],
        pred_records=[
            {"step": 0, "global_id": 10, "x": 0.0, "y": 0.0},
            {"step": 2, "global_id": 10, "x": 1.7, "y": 0.0},
            {"step": 2, "global_id": 20, "x": 0.0, "y": 0.0},
        ],
    )
    assert res_stale.id_switches == 1 and res_stale.ground_rmse_m == 0.0

    # 6) GT 在 step1 缺席（如盲区），step0 曾匹配 10，step2 重现时 10@1.7m 与 20@0m 竞争，必须选 20 且 IDSW=1
    res_absent = evaluate_mtmc_tracks(
        gt_records=[
            {"step": 0, "global_id": 1, "x": 0.0, "y": 0.0},
            {"step": 1, "global_id": 2, "x": 5.0, "y": 5.0},
            {"step": 2, "global_id": 1, "x": 0.0, "y": 0.0},
        ],
        pred_records=[
            {"step": 0, "global_id": 10, "x": 0.0, "y": 0.0},
            {"step": 1, "global_id": 30, "x": 5.0, "y": 5.0},
            {"step": 2, "global_id": 10, "x": 1.7, "y": 0.0},
            {"step": 2, "global_id": 20, "x": 0.0, "y": 0.0},
        ],
    )
    assert res_absent.id_switches == 1 and res_absent.ground_rmse_m == 0.0

    # 7) step1 完全空步（GT 与 Pred 均无记录），step2 重现时也必须清除上一帧优先级
    res_empty_step = evaluate_mtmc_tracks(
        gt_records=[
            {"step": 0, "global_id": 1, "x": 0.0, "y": 0.0},
            {"step": 2, "global_id": 1, "x": 0.0, "y": 0.0},
        ],
        pred_records=[
            {"step": 0, "global_id": 10, "x": 0.0, "y": 0.0},
            {"step": 2, "global_id": 10, "x": 1.7, "y": 0.0},
            {"step": 2, "global_id": 20, "x": 0.0, "y": 0.0},
        ],
    )
    assert res_empty_step.id_switches == 1 and res_empty_step.ground_rmse_m == 0.0


@pytest.mark.asyncio
async def test_async_fusion_service_default_unix_clock_regression(monkeypatch):
    """验证 AsyncFusionService 与 create_async_fusion_service 默认使用 unix 时钟（事件驱动同步，精确校验时间戳与过期）"""
    import asyncio
    from types import SimpleNamespace
    from mall_flow.fusion import async_service as svc_mod
    from mall_flow.fusion.async_service import AsyncFusionService, create_async_fusion_service

    fake_unix = 1_700_000_000.0
    fake_mono = 100.0
    monkeypatch.setattr(
        svc_mod,
        "time",
        SimpleNamespace(time=lambda: fake_unix, monotonic=lambda: fake_mono),
    )

    ev1 = asyncio.Event()
    results_ctor = []

    def _on_res1(res):
        results_ctor.append(res)
        ev1.set()

    async with AsyncFusionService(fusion_interval=0.01, on_result=_on_res1) as svc:
        svc.fusion_core.min_hits = 1
        svc.fusion_core.max_age_seconds = 2.0
        await svc.add_observation(
            AsyncCameraObservation("camA", 7, fake_unix, [0, 0, 50, 100], [3.0, 4.0], np.ones(128, np.float32), 0.9)
        )
        ev1.clear()
        await asyncio.wait_for(ev1.wait(), timeout=2.0)
        assert abs(results_ctor[-1].timestamp - 1_700_000_000.0) < 1e-6
        assert ("camA", 7) in results_ctor[-1].id_mapping
        fake_unix += 5.0
        ev1.clear()
        await asyncio.wait_for(ev1.wait(), timeout=2.0)
        assert len(svc.fusion_core.global_tracks) == 0

    fake_unix = 1_700_000_100.0
    ev2 = asyncio.Event()
    results_factory = []

    def _on_res2(res):
        results_factory.append(res)
        ev2.set()

    svc_factory = await create_async_fusion_service(fusion_interval=0.01)
    try:
        svc_factory.fusion_core.min_hits = 1
        svc_factory.fusion_core.max_age_seconds = 2.0
        svc_factory.on_result = _on_res2
        await svc_factory.add_observation(
            AsyncCameraObservation("camB", 9, fake_unix, [0, 0, 50, 100], [1.0, 2.0], np.ones(128, np.float32), 0.9)
        )
        ev2.clear()
        await asyncio.wait_for(ev2.wait(), timeout=2.0)
        assert abs(results_factory[-1].timestamp - 1_700_000_100.0) < 1e-6
        assert ("camB", 9) in results_factory[-1].id_mapping
        fake_unix += 5.0
        ev2.clear()
        await asyncio.wait_for(ev2.wait(), timeout=2.0)
        assert len(svc_factory.fusion_core.global_tracks) == 0
    finally:
        await svc_factory.stop()


@pytest.mark.asyncio
async def test_video_benchmark_rejects_short_reid_batch_and_none(monkeypatch):
    """验证 run_video_device_benchmark 对 Re-ID 短缺输出和显式 None 均判定失败"""
    import cv2
    import eval.run_benchmark as rb
    import mall_flow.backends as bk

    class FakeCap:
        def isOpened(self):
            return True
        def read(self):
            return True, np.zeros((320, 320, 3), dtype=np.uint8)
        def release(self):
            pass

    class FakeDet:
        device = "cpu"
        def detect(self, f, conf_thresh=None):
            return [
                DetectionBox(10, 10, 60, 160, 0.9),
                DetectionBox(100, 10, 150, 160, 0.9),
            ]
        def close(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda _p: FakeCap())

    # 1) 短缺返回（2个crop只返回1个向量）必须记入 errors 并携带错误样本
    short_reid = SimpleNamespace(extract_batch=lambda crops: [np.ones(512, np.float32)], close=lambda: None)
    monkeypatch.setattr(
        bk,
        "create_backend_bundle",
        lambda **kw: BackendBundle("pytorch", {c: FakeDet() for c in kw["camera_configs"]}, short_reid),
    )
    res_short = await rb.run_video_device_benchmark(seconds=1, fps=5, device_str="cpu")
    assert res_short["errors"] > 0 and any("长度不匹配" in s for s in res_short["error_samples"])

    # 2) 显式 None（1个有效 + 1个 None）必须记入 per_camera_reid_failures
    none_reid = SimpleNamespace(extract_batch=lambda crops: [np.ones(512, np.float32), None], close=lambda: None)
    monkeypatch.setattr(
        bk,
        "create_backend_bundle",
        lambda **kw: BackendBundle("pytorch", {c: FakeDet() for c in kw["camera_configs"]}, none_reid),
    )
    res_none = await rb.run_video_device_benchmark(seconds=1, fps=5, device_str="cpu")
    assert all(cnt > 0 for cnt in res_none["per_camera_reid_failures"].values())
