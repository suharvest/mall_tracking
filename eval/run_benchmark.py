#!/usr/bin/env python3
"""
跨摄像头融合评测与多平台稳定性基准脚本
用法:
  .venv/bin/python eval/run_benchmark.py --mode calibrated
  .venv/bin/python eval/run_benchmark.py --mode video --seconds 10 --fps 5 --device cpu
"""

import argparse
import asyncio
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from mall_flow.calib.projector import CoordinateProjector
from mall_flow.eval.metrics import evaluate_mtmc_tracks
from mall_flow.fusion.async_service import AsyncCameraObservation, AsyncFusionCore


def _unit_vec(rng: np.random.Generator, dim: int = 128) -> np.ndarray:
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _perturb_vec(rng: np.random.Generator, base: np.ndarray, target_cos: float) -> np.ndarray:
    ortho = _unit_vec(rng, base.shape[0])
    ortho = ortho - np.dot(ortho, base) * base
    ortho /= np.linalg.norm(ortho)
    return (target_cos * base + np.sqrt(max(0.0, 1.0 - target_cos ** 2)) * ortho).astype(np.float32)


def _world_to_pixel(H_world_to_img: np.ndarray, x: float, y: float) -> Tuple[float, float]:
    pt = H_world_to_img @ np.array([x, y, 1.0], dtype=np.float64)
    return float(pt[0] / pt[2]), float(pt[1] / pt[2])


def build_calibrated_dataset(projector: CoordinateProjector, out_path: Path) -> Dict:
    """基于真实CITIC相机标定构建5场景标定评测集（确定性可复现）"""
    rng = np.random.default_rng(2026)
    cams = ["HallWide", "HallSeg", "PC", "PF"]
    cam_sizes = {
        "HallWide": (1280, 720),
        "HallSeg": (720, 576),
        "PC": (1920, 1080),
        "PF": (1920, 1080),
    }

    # 6条真值行人轨迹（覆盖重叠交接、近距离交叉、远距斜视角、边缘截断、盲区接力）
    tracks_spec = [
        {"gid": 1, "start": (28.0, 8.0), "vel": (-0.65, -0.25), "t0": 0.0, "t1": 12.0, "cams": ["HallWide", "HallSeg"]},
        {"gid": 2, "start": (23.0, 6.2), "vel": (0.55, 0.05), "t0": 0.0, "t1": 12.0, "cams": ["HallWide", "HallSeg", "PC"]},
        {"gid": 3, "start": (25.5, 5.8), "vel": (0.0, 0.45), "t0": 1.0, "t1": 11.0, "cams": ["HallWide", "HallSeg"]},
        {"gid": 4, "start": (25.2, 8.2), "vel": (0.08, -0.45), "t0": 1.0, "t1": 11.0, "cams": ["HallWide", "HallSeg"]},
        {"gid": 5, "start": (24.2, 11.5), "vel": (0.35, -0.20), "t0": 0.0, "t1": 12.0, "cams": ["HallWide", "HallSeg"], "edge_cam": "HallSeg"},
        {"gid": 6, "start": (14.5, 6.5), "vel": (-1.35, 0.0), "t0": 0.0, "t1": 12.0, "cams": ["PC", "PF"], "blind_gap": (3.5, 6.5)},
    ]

    base_feats = {t["gid"]: _unit_vec(rng) for t in tracks_spec}
    dt = 0.2  # 5 Hz 基准步长
    n_steps = 60

    gt_records = []
    frames = []

    for step in range(n_steps):
        ts = round(step * dt, 3)
        step_obs = []
        for trk in tracks_spec:
            if not (trk["t0"] <= ts <= trk["t1"]):
                continue
            if "blind_gap" in trk and trk["blind_gap"][0] <= ts <= trk["blind_gap"][1]:
                continue

            gid = trk["gid"]
            x = trk["start"][0] + trk["vel"][0] * (ts - trk["t0"])
            y = trk["start"][1] + trk["vel"][1] * (ts - trk["t0"])
            gt_records.append({"step": step, "global_id": gid, "x": round(x, 4), "y": round(y, 4)})

            for cam_idx, cam in enumerate(trk["cams"]):
                if cam == "PF" and ts < 5.0:
                    continue
                if cam == "PC" and gid == 6 and ts > 4.0:
                    continue
                H_w2i = projector.homography_matrices[cam]
                u, v = _world_to_pixel(H_w2i, x, y)
                w, h = cam_sizes[cam]

                # 模拟真实像素定位噪声 + 跨视角 Re-ID 光照波动 (cos ~ 0.55-0.85)
                u_noisy = u + float(rng.normal(0.0, 4.5))
                v_noisy = v + float(rng.normal(0.0, 5.5))
                box_w, box_h = 56.0, 150.0
                x1 = u_noisy - box_w / 2.0
                x2 = u_noisy + box_w / 2.0
                y2 = v_noisy
                y1 = y2 - box_h
                conf = float(np.clip(0.88 + rng.normal(0, 0.04), 0.55, 0.98))

                # 场景5：模拟边缘截断框（y2贴底边，接地点上移产生约1.2-1.8m真实地面漂移）
                if trk.get("edge_cam") == cam and step % 2 == 0:
                    y2 = float(h - 3)
                    y1 = y2 - 85.0
                    conf = 0.62

                if x2 <= 0.0 or x1 >= float(w) or y2 <= 0.0 or y1 >= float(h):
                    continue

                target_cos = 0.90 if cam_idx == 0 else float(rng.uniform(0.56, 0.78))
                feat = _perturb_vec(rng, base_feats[gid], target_cos)

                step_obs.append({
                    "camera_id": cam,
                    "local_track_id": gid * 10 + cam_idx,
                    "timestamp": ts + (0.015 * cam_idx),  # 模拟多路轻微时钟偏移
                    "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "width": w,
                    "height": h,
                    "confidence": round(conf, 3),
                    "feature": feat.tolist(),
                })

        # 每10帧注入1个单帧误检噪点
        if step % 10 == 3:
            step_obs.append({
                "camera_id": "HallWide",
                "local_track_id": 900 + step,
                "timestamp": ts,
                "bbox": [600.0, 300.0, 650.0, 420.0],
                "width": 1280,
                "height": 720,
                "confidence": 0.42,
                "feature": _unit_vec(rng).tolist(),
            })

        frames.append({"step": step, "timestamp": ts, "observations": step_obs})

    pc_pre_count = sum(
        1 for fr in frames if fr["timestamp"] < 3.5
        for o in fr["observations"] if o["camera_id"] == "PC" and o["local_track_id"] // 10 == 6
    )
    pf_post_count = sum(
        1 for fr in frames if fr["timestamp"] > 6.5
        for o in fr["observations"] if o["camera_id"] == "PF" and o["local_track_id"] // 10 == 6
    )
    if pc_pre_count == 0 or pf_post_count == 0:
        raise RuntimeError(
            f"标定数据集 PC->PF 盲区接力缺少有效可见观测: pc_pre={pc_pre_count}, pf_post={pf_post_count}"
        )

    dataset = {"gt_records": gt_records, "frames": frames}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f)
    return dataset


async def eval_calibrated_mode(dataset: Dict, projector: CoordinateProjector, use_optimized: bool) -> Tuple[Dict, float]:
    if use_optimized:
        core = AsyncFusionCore(
            max_distance=1.5,
            feature_threshold=0.62,
            min_hits=2,
            chi2_gate=9.21,
            merge_interval_ticks=5,
            world_bounds=(0.0, 0.0, 30.6, 16.2),
        )
    else:
        # 对照基线：无协方差传播、无边缘降权、无合并、min_hits=1 放行误检
        core = AsyncFusionCore(
            max_distance=1.2,
            feature_threshold=0.75,
            min_hits=1,
            chi2_gate=1e6,
            merge_interval_ticks=999999,
            world_bounds=(0.0, 0.0, 30.6, 16.2),
        )

    pred_records = []
    t0 = time.time()
    for frame in dataset["frames"]:
        step = frame["step"]
        obs_list = []
        for raw in frame["observations"]:
            bbox = tuple(raw["bbox"])
            cam = raw["camera_id"]
            if use_optimized:
                proj = projector.project_with_covariance(
                    bbox, cam, confidence=raw["confidence"],
                    frame_width=raw["width"], frame_height=raw["height"],
                )
                if proj is None:
                    continue
                wpos, wcov, qual = proj
            else:
                wpos = projector.project_to_world(bbox, cam)
                if wpos is None:
                    continue
                wcov, qual = None, 1.0

            obs_list.append(
                AsyncCameraObservation(
                    camera_id=cam,
                    local_track_id=raw["local_track_id"],
                    timestamp=raw["timestamp"],
                    bbox=list(bbox),
                    world_position=[wpos[0], wpos[1]],
                    feature=np.array(raw["feature"], dtype=np.float32),
                    confidence=raw["confidence"],
                    quality=qual,
                    world_covariance=wcov,
                )
            )

        res = await core.process_observations(obs_list, frame_time=frame["timestamp"])
        for trk in res.global_tracks:
            if trk.world_position is not None:
                pred_records.append({
                    "step": step,
                    "global_id": trk.global_id,
                    "x": trk.world_position[0],
                    "y": trk.world_position[1],
                })

    elapsed_ms = (time.time() - t0) * 1000.0
    metrics = evaluate_mtmc_tracks(dataset["gt_records"], pred_records, match_threshold_m=2.0)
    return {
        "idf1": metrics.idf1,
        "idp": metrics.idp,
        "idr": metrics.idr,
        "idsw": metrics.id_switches,
        "frag": metrics.fragmentations,
        "gt_tracks": metrics.gt_tracks,
        "pred_tracks": metrics.pred_tracks,
        "rmse_m": metrics.ground_rmse_m,
        "p95_m": metrics.ground_p95_m,
        "fusion_total_ms": round(elapsed_ms, 2),
    }, elapsed_ms


async def run_video_device_benchmark(
    seconds: int,
    fps: int,
    device_str: str,
    backend: str = "pytorch",
    board: str | None = None,
) -> Dict:
    """多平台设备稳定性与耗时基准（通过统一后端工厂切换 pytorch / tensorrt / rknn / auto）"""
    from mall_flow.backends import create_backend_bundle
    from mall_flow.detect.local_tracker import LocalTracker

    cameras = ["reid_orig0", "reid_orig1", "reid_orig2", "reid_orig3"]
    video_paths = {c: str(REPO_ROOT / "data" / "backup" / f"{c}.mp4") for c in cameras}
    camera_configs = {c: {"model_key": "yolov8n"} for c in cameras}
    adjacent = {
        "reid_orig0": ["reid_orig1"],
        "reid_orig1": ["reid_orig0", "reid_orig3"],
        "reid_orig2": ["reid_orig3"],
        "reid_orig3": ["reid_orig2", "reid_orig1"],
    }

    if fps < 1 or fps > 30:
        raise ValueError(f"--fps 必须在 [1, 30] 范围内，实际: {fps}")
    import contextlib

    with contextlib.ExitStack() as stack:
        bundle = create_backend_bundle(
            camera_configs=camera_configs,
            backend=backend,
            board=board,
            device=device_str,
            confidence=0.45,
            iou_threshold=0.5,
        )
        stack.callback(bundle.close)
        trackers = {cam: LocalTracker() for cam in cameras}
        fusion = AsyncFusionCore(
            feature_threshold=0.62,
            min_hits=3,
            max_age_seconds=3.0,
            lost_ttl_seconds=12.0,
            adjacent_cameras=adjacent,
        )

        caps = {}
        for cam, path in video_paths.items():
            cap = cv2.VideoCapture(path)
            stack.callback(cap.release)
            if not cap.isOpened():
                raise RuntimeError(f"无法打开基准测试视频: {cam} -> {path}")
            caps[cam] = cap

        stride = max(1, int(round(30 / fps)))
        sample_fps = round(30.0 / stride, 2)
        total_frames_per_cam = seconds * 30
        expected_frames_per_cam = len(range(0, total_frames_per_cam, stride))

        lat_detect, lat_reid, lat_fusion = [], [], []
        errors = 0
        error_samples: List[str] = []
        frames_processed = 0
        per_camera_frames = {cam: 0 for cam in cameras}
        per_camera_read_failures = {cam: 0 for cam in cameras}
        per_camera_reid_failures = {cam: 0 for cam in cameras}
        valid_crops = 0
        reid_successes = 0
        t_wall0 = time.time()
        f_res = None

        for f_idx in range(total_frames_per_cam):
            do_infer = (f_idx % stride == 0)
            ts = f_idx / 30.0
            batch_obs = []

            for cam in cameras:
                ok, frame = caps[cam].read()
                if not ok:
                    if do_infer:
                        per_camera_read_failures[cam] += 1
                    continue
                if not do_infer:
                    continue
                try:
                    td0 = time.time()
                    tracker = trackers[cam]
                    boxes = bundle.detectors[cam].detect(frame, conf_thresh=tracker.track_low_thresh)
                    tracks = tracker.update(boxes, ts)
                    lat_detect.append((time.time() - td0) * 1000.0)

                    tr0 = time.time()
                    h, w = frame.shape[:2]
                    crops, crop_trks = [], []
                    for trk in tracks:
                        x1, y1, x2, y2 = trk["bbox"]
                        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                        ix2, iy2 = min(w, int(x2)), min(h, int(y2))
                        if ix2 - ix1 < 20 or iy2 - iy1 < 40:
                            continue
                        valid_crops += 1
                        crops.append(frame[iy1:iy2, ix1:ix2])
                        crop_trks.append(trk)

                    feats = bundle.reid_extractor.extract_batch(crops) if crops else []
                    if len(feats) != len(crop_trks):
                        raise RuntimeError(
                            f"Re-ID 批量输出长度不匹配 ({cam}): expected={len(crop_trks)}, actual={len(feats)}"
                        )
                    for trk, feat in zip(crop_trks, feats):
                        if feat is not None:
                            reid_successes += 1
                        else:
                            per_camera_reid_failures[cam] += 1
                        batch_obs.append(
                            AsyncCameraObservation(
                                camera_id=cam,
                                local_track_id=trk["local_track_id"],
                                timestamp=ts,
                                bbox=list(trk["bbox"]),
                                world_position=None,
                                feature=feat,
                                confidence=trk["confidence"],
                            )
                        )
                    lat_reid.append((time.time() - tr0) * 1000.0)
                    frames_processed += 1
                    per_camera_frames[cam] += 1
                except Exception as exc:
                    errors += 1
                    if len(error_samples) < 5:
                        error_samples.append(f"{cam}@{f_idx}: {type(exc).__name__}: {exc}")

            if not do_infer:
                continue
            tf0 = time.time()
            f_res = await fusion.process_observations(batch_obs, frame_time=ts)
            lat_fusion.append((time.time() - tf0) * 1000.0)

    wall_s = time.time() - t_wall0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    sample_det = next(iter(bundle.detectors.values()))
    effective_device = str(getattr(sample_det, "device", bundle.backend_name))
    return {
        "backend": bundle.backend_name,
        "device": effective_device,
        "requested_fps": fps,
        "sample_fps": sample_fps,
        "expected_frames_per_cam": expected_frames_per_cam,
        "frames_processed": frames_processed,
        "per_camera_frames": per_camera_frames,
        "per_camera_read_failures": per_camera_read_failures,
        "per_camera_reid_failures": per_camera_reid_failures,
        "valid_crops": valid_crops,
        "reid_successes": reid_successes,
        "wall_seconds": round(wall_s, 2),
        "effective_fps_total": round(frames_processed / max(wall_s, 1e-6), 2),
        "detect_p50_ms": round(float(np.percentile(lat_detect, 50)), 2) if lat_detect else 0.0,
        "detect_p95_ms": round(float(np.percentile(lat_detect, 95)), 2) if lat_detect else 0.0,
        "reid_p50_ms": round(float(np.percentile(lat_reid, 50)), 2) if lat_reid else 0.0,
        "fusion_p95_ms": round(float(np.percentile(lat_fusion, 95)), 2) if lat_fusion else 0.0,
        "peak_rss_mb": round(rss_mb, 1),
        "errors": errors,
        "error_samples": error_samples,
        "fusion_stats": f_res.fusion_info if f_res is not None else {},
    }


async def main():
    parser = argparse.ArgumentParser(description="Multi-Camera Fusion Benchmark")
    parser.add_argument("--mode", choices=["calibrated", "video", "all"], default="calibrated")
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--backend", type=str, default=None)
    parser.add_argument("--board", type=str, default=None)
    args = parser.parse_args()

    if args.mode in ("calibrated", "all"):
        projector = CoordinateProjector()
        ds_path = REPO_ROOT / "eval" / "datasets" / "citic_calibrated_bench.json"
        dataset = build_calibrated_dataset(projector, ds_path)
        baseline_res, _ = await eval_calibrated_mode(dataset, projector, use_optimized=False)
        opt_res, _ = await eval_calibrated_mode(dataset, projector, use_optimized=True)
        print("=== Calibrated CITIC 5-Scenario MTMC Benchmark ===")
        print(f"Dataset: {ds_path} ({len(dataset['frames'])} steps, {len(dataset['gt_records'])} GT points)")
        print("Baseline :", json.dumps(baseline_res, ensure_ascii=False))
        print("Optimized:", json.dumps(opt_res, ensure_ascii=False))

    if args.mode in ("video", "all"):
        vid_res = await run_video_device_benchmark(
            args.seconds, args.fps, args.device, backend=args.backend, board=args.board
        )
        print("=== Real 4-Camera Device Stability Benchmark ===")
        print(json.dumps(vid_res, ensure_ascii=False, indent=2))
        if (
            vid_res["frames_processed"] <= 0
            or vid_res["errors"] > 0
            or vid_res["valid_crops"] <= 0
            or vid_res["reid_successes"] <= 0
            or any(cnt < vid_res["expected_frames_per_cam"] for cnt in vid_res.get("per_camera_frames", {}).values())
            or any(cnt > 0 for cnt in vid_res.get("per_camera_read_failures", {}).values())
            or any(cnt > 0 for cnt in vid_res.get("per_camera_reid_failures", {}).values())
        ):
            sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
