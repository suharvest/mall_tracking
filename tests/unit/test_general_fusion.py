"""通用跨摄像头融合核心单元测试"""

import asyncio
import numpy as np
import pytest

from mall_flow.calib.projector import CoordinateProjector
from mall_flow.fusion.async_service import (
    AsyncCameraObservation,
    AsyncFusionCore,
    AsyncFusionService,
)


def _unit_vec(seed: int, dim: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _similar_vec(base: np.ndarray, noise: float = 0.04, seed: int = 99) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = base + noise * rng.normal(size=base.shape).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.mark.asyncio
async def test_overlapping_cameras_merge_and_reject_single_frame_fp():
    """重叠视野双摄应合并为1个GlobalID，且单帧误检应被min_hits=3过滤"""
    core = AsyncFusionCore(max_distance=1.5, feature_threshold=0.65, min_hits=3)
    feat_a = _unit_vec(1)

    # 第1-3帧：camA与camB看到同一个人，camC第1帧出现1个单帧误检
    for step in range(3):
        ts = 100.0 + step * 0.1
        obs = [
            AsyncCameraObservation(
                camera_id="camA",
                local_track_id=10,
                timestamp=ts,
                bbox=[100, 100, 160, 280],
                world_position=[10.0 + step * 0.1, 5.0],
                feature=feat_a,
                confidence=0.9,
            ),
            AsyncCameraObservation(
                camera_id="camB",
                local_track_id=22,
                timestamp=ts + 0.02,
                bbox=[200, 120, 260, 300],
                world_position=[10.15 + step * 0.1, 5.05],
                feature=_similar_vec(feat_a, noise=0.2, seed=10 + step),
                confidence=0.85,
            ),
        ]
        if step == 0:
            obs.append(
                AsyncCameraObservation(
                    camera_id="camC",
                    local_track_id=99,
                    timestamp=ts,
                    bbox=[10, 10, 40, 80],
                    world_position=[25.0, 12.0],
                    feature=_unit_vec(2),
                    confidence=0.4,
                )
            )
        res = await core.process_observations(obs)

    assert len(res.global_tracks) == 1
    track = res.global_tracks[0]
    assert set(track.cameras) == {"camA", "camB"}
    assert track.hit_streak >= 3


@pytest.mark.asyncio
async def test_cross_camera_moderate_reid_still_associates():
    """跨视角光照差异导致ReID只有0.55时，空间一致仍应成功关联（修复0.65硬断崖）"""
    core = AsyncFusionCore(max_distance=1.5, feature_threshold=0.65, min_hits=2)
    f1 = _unit_vec(7)
    # 构造余弦相似度约 0.55 的特征
    ortho = _unit_vec(8)
    ortho = ortho - np.dot(ortho, f1) * f1
    ortho /= np.linalg.norm(ortho)
    f_moderate = 0.55 * f1 + np.sqrt(1 - 0.55 ** 2) * ortho

    for step in range(2):
        ts = 200.0 + step * 0.1
        await core.process_observations([
            AsyncCameraObservation("HallWide", 1, ts, [100, 100, 150, 250], [15.0, 8.0], f1, 0.9)
        ])

    res = await core.process_observations([
        AsyncCameraObservation("HallSeg", 5, 200.2, [300, 200, 360, 380], [15.2, 8.1], f_moderate, 0.88)
    ])
    assert len(res.global_tracks) == 1
    assert set(res.global_tracks[0].cameras) == {"HallWide", "HallSeg"}


@pytest.mark.asyncio
async def test_edge_truncated_observation_downweighted():
    """边缘截断观测（quality=0.15）不应把融合轨迹拉偏到错误位置"""
    core = AsyncFusionCore(max_distance=1.5, min_hits=1, base_std_meas=0.3)
    f1 = _unit_vec(3)

    await core.process_observations([
        AsyncCameraObservation("camA", 1, 10.0, [500, 300, 560, 500], [10.0, 10.0], f1, 0.95, quality=1.0)
    ])
    # camB 边缘截断框漂移了 1.0m，但 quality=0.15
    res = await core.process_observations([
        AsyncCameraObservation("camA", 1, 10.1, [500, 300, 560, 500], [10.0, 10.0], f1, 0.95, quality=1.0),
        AsyncCameraObservation("camB", 2, 10.1, [0, 600, 60, 718], [11.0, 10.0], f1, 0.6, quality=0.15),
    ])
    x, _ = res.global_tracks[0].world_position
    # 融合后位置应明显靠近高质量的 10.0，而不是均值 10.5
    assert x < 10.25


@pytest.mark.asyncio
async def test_lost_track_reid_prevents_wrong_person_swap():
    """同一位置先后出现外观完全不同的两个人，Lost重连应拒绝错接ID"""
    core = AsyncFusionCore(max_distance=1.5, feature_threshold=0.65, min_hits=2, max_age_seconds=1.0)
    feat_alice = _unit_vec(11)
    feat_bob = -feat_alice  # 明显不同的人

    # Alice 出现2帧后离开
    for step in range(2):
        await core.process_observations([
            AsyncCameraObservation("camA", 1, 1.0 + step * 0.1, [0, 0, 50, 100], [5.0, 5.0], feat_alice, 0.9)
        ])
    alice_gid = list(core.global_tracks.keys())[0]

    # 经过 2.0 秒，Alice 进入 Lost 池
    await core.process_observations([], frame_time=3.1)
    assert alice_gid in core.lost_tracks

    # Bob 在同一位置出现（距 Alice 仅 0.2m，但外观完全相反）
    for step in range(2):
        res = await core.process_observations([
            AsyncCameraObservation("camA", 2, 3.2 + step * 0.1, [0, 0, 50, 100], [5.2, 5.0], feat_bob, 0.9)
        ])
    bob_gid = res.id_mapping[("camA", 2)]
    assert bob_gid != alice_gid


@pytest.mark.asyncio
async def test_non_overlapping_reid_only_mode():
    """无标定世界坐标时，非重叠摄像头应通过邻接拓扑+ReID正确接力"""
    core = AsyncFusionCore(
        feature_threshold=0.65,
        min_hits=2,
        max_age_seconds=2.0,
        lost_ttl_seconds=10.0,
        adjacent_cameras={"F15_Out": ["F15_In"], "F15_In": ["F15_Out", "F16_In"]},
    )
    feat = _unit_vec(42)

    for step in range(2):
        await core.process_observations([
            AsyncCameraObservation("F15_Out", 3, 50.0 + step * 0.2, [100, 100, 200, 400], None, feat, 0.9)
        ])
    gid1 = list(core.global_tracks.keys())[0]

    # 3秒后人在 F15_In 出现
    for step in range(2):
        res = await core.process_observations([
            AsyncCameraObservation(
                "F15_In", 7, 53.0 + step * 0.2, [200, 100, 300, 400], None,
                _similar_vec(feat, noise=0.04, seed=50 + step), 0.88
            )
        ])
    gid2 = res.id_mapping[("F15_In", 7)]
    assert gid2 == gid1


def test_projector_edge_quality_and_citic_calibration():
    """验证CoordinateProjector加载CITIC标定并正确惩罚边缘截断框"""
    proj = CoordinateProjector()
    assert "HallWide" in proj.get_available_cameras()
    pos = proj.project_to_world((600, 300, 660, 500), "HallWide")
    assert pos is not None
    assert -5.0 <= pos[0] <= 40.0 and -5.0 <= pos[1] <= 25.0

    q_center = proj.compute_observation_quality((600, 300, 660, 500), "HallWide", confidence=0.9)
    q_edge = proj.compute_observation_quality((600, 550, 660, 718), "HallWide", confidence=0.9)
    assert q_edge < q_center * 0.4


@pytest.mark.asyncio
async def test_async_fusion_service_time_window_aggregation():
    """验证AsyncFusionService在时间窗内聚合多路观测并触发回调"""
    results = []
    core = AsyncFusionCore(max_distance=1.5, min_hits=2)
    async with AsyncFusionService(fusion_interval=0.05, fusion_core=core, on_result=results.append, clock_domain="monotonic") as svc:
        import time
        feat = _unit_vec(99)
        t_base = time.monotonic()
        for step in range(3):
            await svc.add_observations([
                AsyncCameraObservation("cam1", 1, t_base + step * 0.05, [0, 0, 50, 100], [4.0, 4.0], feat, 0.9),
                AsyncCameraObservation("cam2", 2, t_base + step * 0.05, [0, 0, 50, 100], [4.1, 4.05], feat, 0.9),
            ])
            await asyncio.sleep(0.06)

    assert len(results) >= 1
    assert any(len(r.global_tracks) == 1 for r in results)


@pytest.mark.asyncio
async def test_unobserved_ticks_do_not_accumulate_kalman_drift():
    """连续空帧tick不应重复累加dt导致Kalman位置漂移"""
    core = AsyncFusionCore(max_distance=1.5, min_hits=1, max_age_seconds=5.0)
    f1 = _unit_vec(77)

    # 目标以约 1.0 m/s 沿 x 轴移动
    for step in range(5):
        await core.process_observations([
            AsyncCameraObservation("camA", 1, 10.0 + step * 0.2, [0, 0, 50, 100], [5.0 + step * 0.2, 5.0], f1, 0.9)
        ])

    pos_before = core.global_tracks[1000].world_position[0]
    # 连续 10 个 0.1s 空帧（总计 1.0s）
    for k in range(1, 11):
        await core.process_observations([], frame_time=10.8 + k * 0.1)

    pos_after = core.global_tracks[1000].world_position[0]
    # 1.0s 内匀速外推应 <= 1.5m，绝不会因重复积分漂移 5m+
    assert 0.2 <= (pos_after - pos_before) <= 1.5


def test_jacobian_covariance_and_mtmc_metrics():
    """验证单应性雅可比协方差传播在边缘截断时显著增大R，且IDF1评测指标准确"""
    from mall_flow.eval.metrics import evaluate_mtmc_tracks

    proj = CoordinateProjector()
    _, R_clean, q_clean = proj.project_with_covariance(
        (600, 550, 660, 718), "HallWide", confidence=0.9, frame_width=1280, frame_height=1080
    )
    _, R_edge, q_edge = proj.project_with_covariance(
        (600, 550, 660, 718), "HallWide", confidence=0.9, frame_width=1280, frame_height=720
    )
    assert R_clean.shape == (2, 2)
    assert np.trace(R_edge) > np.trace(R_clean) * 2.0
    assert q_edge < q_clean

    gt = [
        {"step": 0, "global_id": 1, "x": 1.0, "y": 1.0},
        {"step": 1, "global_id": 1, "x": 1.5, "y": 1.0},
    ]
    pred = [
        {"step": 0, "global_id": 100, "x": 1.05, "y": 1.0},
        {"step": 1, "global_id": 100, "x": 1.52, "y": 1.0},
    ]
    res = evaluate_mtmc_tracks(gt, pred)
    assert res.idf1 == 1.0
    assert res.id_switches == 0
    assert res.ground_rmse_m < 0.1


@pytest.mark.asyncio
async def test_expired_backlogged_observation_in_fusion_suite():
    """超过 max_age_seconds 的积压旧观测不得在同一周期创建新轨迹；空批次保持当前时钟域"""
    # 1) 首次空批次不得锁定宿主机 monotonic 时钟，后续 0.0 / 0.2 回放观测必须正常入轨
    f1 = _unit_vec(77)
    core_empty_first = AsyncFusionCore(max_distance=1.5, min_hits=1, max_age_seconds=2.0)
    await core_empty_first.process_observations([])
    assert core_empty_first._last_process_time is None
    r_first = await core_empty_first.process_observations([
        AsyncCameraObservation("camA", 1, 0.0, [0, 0, 50, 100], [5.0, 5.0], f1, 0.9)
    ])
    assert ("camA", 1) in r_first.id_mapping

    # 2) 相对时间 10.0 -> 空批次 -> 10.2 不得跳变到宿主机 monotonic 时钟
    core = AsyncFusionCore(max_distance=1.5, min_hits=1, max_age_seconds=2.0)
    r0 = await core.process_observations([
        AsyncCameraObservation("camA", 1, 10.0, [0, 0, 50, 100], [5.0, 5.0], f1, 0.9)
    ])
    assert ("camA", 1) in r0.id_mapping
    r_empty = await core.process_observations([])
    assert r_empty.timestamp == 10.0 and len(r_empty.global_tracks) == 1
    assert r_empty.fusion_info["confirmed_tracks"] == 1
    r2 = await core.process_observations([
        AsyncCameraObservation("camA", 2, 10.2, [0, 0, 50, 100], [5.1, 5.0], f1, 0.9)
    ])
    assert ("camA", 2) in r2.id_mapping

    # 3) 显式传入 frame_time 超过 max_age_seconds 的空批次才推进时间并过期轨迹
    await core.process_observations([], frame_time=12.7)
    assert len(core.global_tracks) == 0 and len(core.lost_tracks) == 1

    # 显式过期积压观测不得创建新轨迹
    core2 = AsyncFusionCore(max_distance=1.5, min_hits=1, max_age_seconds=2.0)
    r_exp = await core2.process_observations(
        [AsyncCameraObservation("camA", 1, 100.0, [0, 0, 50, 100], [5.0, 5.0], f1, 0.9)],
        frame_time=120.0,
    )
    assert len(r_exp.global_tracks) == 0 and len(core2.global_tracks) == 0


@pytest.mark.asyncio
async def test_lost_reacquisition_scales_with_calibrated_feature_threshold():
    """Calibrated low threshold (0.25 for 0287) allows 0.30 re-ID reacquisition; high threshold (0.90 for histogram) blocks 0.73 false merge."""
    f_base = _unit_vec(101)
    ortho = _unit_vec(102)
    ortho = ortho - np.dot(ortho, f_base) * f_base
    ortho /= np.linalg.norm(ortho)

    # 1) Signed 0287 mode (feature_threshold=0.25): cos=0.30 should reacquire lost track cleanly
    f_030 = 0.30 * f_base + np.sqrt(1.0 - 0.30 ** 2) * ortho
    core_0287 = AsyncFusionCore(max_distance=1.5, feature_threshold=0.25, min_hits=1, max_age_seconds=1.0)
    r0 = await core_0287.process_observations([
        AsyncCameraObservation("camA", 1, 1.0, [0, 0, 50, 100], [5.0, 5.0], f_base, 0.9)
    ])
    gid_orig = r0.id_mapping[("camA", 1)]
    await core_0287.process_observations([], frame_time=2.5)
    assert gid_orig in core_0287.lost_tracks
    r1 = await core_0287.process_observations([
        AsyncCameraObservation("camB", 2, 2.8, [0, 0, 50, 100], [5.3, 5.0], f_030, 0.9)
    ])
    assert r1.id_mapping[("camB", 2)] == gid_orig

    # 2) Histogram mode (feature_threshold=0.90): unrelated pair with cos=0.73 must NOT reacquire
    f_073 = 0.73 * f_base + np.sqrt(1.0 - 0.73 ** 2) * ortho
    core_hist = AsyncFusionCore(max_distance=1.5, feature_threshold=0.90, min_hits=1, max_age_seconds=1.0)
    h0 = await core_hist.process_observations([
        AsyncCameraObservation("camA", 1, 1.0, [0, 0, 50, 100], [5.0, 5.0], f_base, 0.9)
    ])
    hist_orig = h0.id_mapping[("camA", 1)]
    await core_hist.process_observations([], frame_time=2.5)
    h1 = await core_hist.process_observations([
        AsyncCameraObservation("camB", 2, 2.8, [0, 0, 50, 100], [5.3, 5.0], f_073, 0.9)
    ])
    assert h1.id_mapping[("camB", 2)] != hist_orig
