"""标准多摄像头多目标追踪 (MTMC) 评测指标计算：IDF1 / IDSW / Frag / Ground RMSE"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class MTMCEvaluationResult:
    idf1: float
    idp: float
    idr: float
    id_switches: int
    fragmentations: int
    gt_tracks: int
    pred_tracks: int
    matched_points: int
    ground_rmse_m: Optional[float]
    ground_p95_m: Optional[float]


def evaluate_mtmc_tracks(
    gt_records: List[Dict],
    pred_records: List[Dict],
    match_threshold_m: float = 1.8,
) -> MTMCEvaluationResult:
    """
    评测全局轨迹质量：
    gt_records:   [{"step": int, "global_id": int, "x": float, "y": float}, ...]
    pred_records: [{"step": int, "global_id": int, "x": float, "y": float}, ...]
    """
    gt_by_step: Dict[int, List[Dict]] = defaultdict(list)
    pred_by_step: Dict[int, List[Dict]] = defaultdict(list)
    seen_gt = set()
    for r in gt_records:
        key = (int(r["step"]), int(r["global_id"]))
        if key in seen_gt:
            raise ValueError(f"gt_records 存在重复 (step, global_id): {key}")
        seen_gt.add(key)
        gt_by_step[key[0]].append(r)
    seen_pred = set()
    for r in pred_records:
        key = (int(r["step"]), int(r["global_id"]))
        if key in seen_pred:
            raise ValueError(f"pred_records 存在重复 (step, global_id): {key}")
        seen_pred.add(key)
        pred_by_step[key[0]].append(r)

    gt_ids = sorted({int(r["global_id"]) for r in gt_records})
    pred_ids = sorted({int(r["global_id"]) for r in pred_records})
    gt_idx_map = {gid: i for i, gid in enumerate(gt_ids)}
    pred_idx_map = {pid: j for j, pid in enumerate(pred_ids)}

    # 1. 在每个时间步做空间最近邻匹配，统计 (gt_id, pred_id) 共现次数与定位误差
    cooccur = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)
    gt_total_counts = np.zeros(len(gt_ids), dtype=np.int64)
    pred_total_counts = np.zeros(len(pred_ids), dtype=np.int64)

    gt_last_matched_pid: Dict[int, Optional[int]] = {}
    gt_prev_frame_pid: Dict[int, Optional[int]] = {}
    gt_currently_tracked: Dict[int, bool] = {}
    id_switches = 0
    fragmentations = 0
    errors_m: List[float] = []

    all_steps = sorted(set(gt_by_step.keys()) | set(pred_by_step.keys()))
    last_seen_step: Optional[int] = None
    for step in all_steps:
        if last_seen_step is not None and step != last_seen_step + 1:
            gt_prev_frame_pid = {}
        last_seen_step = step
        gts = gt_by_step.get(step, [])
        preds = pred_by_step.get(step, [])
        for g in gts:
            gt_total_counts[gt_idx_map[int(g["global_id"])]] += 1
        for p in preds:
            pred_total_counts[pred_idx_map[int(p["global_id"])]] += 1

        if not gts or not preds:
            for g in gts:
                gt_currently_tracked[int(g["global_id"])] = False
            gt_prev_frame_pid = {}
            continue

        cost = np.full((len(gts), len(preds)), 1e6, dtype=np.float64)
        for i, g in enumerate(gts):
            gid = int(g["global_id"])
            for j, p in enumerate(preds):
                d = float(np.hypot(g["x"] - p["x"], g["y"] - p["y"]))
                if d <= match_threshold_m:
                    cost[i, j] = d
                    # TrackEval Identity 规则：累计所有阈值内候选 (gt_id, pred_id) 共现次数，供全局二分匹配
                    cooccur[gt_idx_map[gid], pred_idx_map[int(p["global_id"])]] += 1

        # TrackEval CLEAR 优先级：若上一帧匹配的预测 ID 本帧仍在阈值内，优先保留该对应关系以防误判 IDSW
        pred_id_to_idx = {int(p["global_id"]): j for j, p in enumerate(preds)}
        matched_pairs: List[Tuple[int, int]] = []
        used_gt_idx = set()
        used_pred_idx = set()
        for i, g in enumerate(gts):
            gid = int(g["global_id"])
            prev_pid = gt_prev_frame_pid.get(gid)
            if prev_pid is not None and prev_pid in pred_id_to_idx:
                j = pred_id_to_idx[prev_pid]
                if j not in used_pred_idx and cost[i, j] <= match_threshold_m:
                    matched_pairs.append((i, j))
                    used_gt_idx.add(i)
                    used_pred_idx.add(j)

        rem_gt = [i for i in range(len(gts)) if i not in used_gt_idx]
        rem_pred = [j for j in range(len(preds)) if j not in used_pred_idx]
        if rem_gt and rem_pred:
            sub_cost = cost[np.ix_(rem_gt, rem_pred)]
            ri, ci = linear_sum_assignment(sub_cost)
            for r_sub, c_sub in zip(ri, ci):
                r, c = rem_gt[r_sub], rem_pred[c_sub]
                if cost[r, c] <= match_threshold_m:
                    matched_pairs.append((r, c))

        matched_gt = set()
        for r, c in matched_pairs:
            gid = int(gts[r]["global_id"])
            pid = int(preds[c]["global_id"])
            matched_gt.add(gid)
            errors_m.append(float(cost[r, c]))

            prev_pid = gt_last_matched_pid.get(gid)
            if prev_pid is not None:
                if prev_pid != pid:
                    id_switches += 1
                if not gt_currently_tracked.get(gid, False):
                    fragmentations += 1
            gt_last_matched_pid[gid] = pid
            gt_currently_tracked[gid] = True

        for g in gts:
            gid = int(g["global_id"])
            if gid not in matched_gt:
                gt_currently_tracked[gid] = False
        gt_prev_frame_pid = {int(gts[r]["global_id"]): int(preds[c]["global_id"]) for r, c in matched_pairs}

    # 2. 全局最优二分匹配计算 IDF1 / IDP / IDR
    if len(gt_ids) == 0 or len(pred_ids) == 0:
        return MTMCEvaluationResult(0.0, 0.0, 0.0, id_switches, fragmentations, len(gt_ids), len(pred_ids), 0, None, None)

    max_co = int(cooccur.max()) if cooccur.size else 0
    ri, ci = linear_sum_assignment(max_co - cooccur)
    idtp = sum(int(cooccur[r, c]) for r, c in zip(ri, ci))
    total_gt = int(gt_total_counts.sum())
    total_pred = int(pred_total_counts.sum())

    idp = idtp / total_pred if total_pred > 0 else 0.0
    idr = idtp / total_gt if total_gt > 0 else 0.0
    idf1 = (2 * idtp) / (total_gt + total_pred) if (total_gt + total_pred) > 0 else 0.0

    rmse = float(np.sqrt(np.mean(np.square(errors_m)))) if errors_m else None
    p95 = float(np.percentile(errors_m, 95)) if errors_m else None

    return MTMCEvaluationResult(
        idf1=round(idf1, 4),
        idp=round(idp, 4),
        idr=round(idr, 4),
        id_switches=id_switches,
        fragmentations=fragmentations,
        gt_tracks=len(gt_ids),
        pred_tracks=len(pred_ids),
        matched_points=len(errors_m),
        ground_rmse_m=round(rmse, 4) if rmse is not None else None,
        ground_p95_m=round(p95, 4) if p95 is not None else None,
    )
