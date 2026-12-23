"""API 契约、时钟一致性、Origin 校验与流水线结构回归测试"""

import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mall_flow.api.async_main import _is_origin_allowed, app, gateway
from run_pipeline import AsyncPipeline, DetectionPacket, FramePacket, GlobalTrackUpdate


def test_origin_validation_strict_cases():
    """验证 WS Origin 严格格式校验：拒绝空串、尾随换行、畸形主机与异常 IPv6"""
    assert _is_origin_allowed(None, "127.0.0.1:8000", "http") is True
    assert _is_origin_allowed("http://127.0.0.1:8000", "127.0.0.1:8000", "http") is True
    assert _is_origin_allowed("http://[::1]:8000", "[::1]:8000", "http") is True

    # 拒绝畸形与绕过
    for bad in [
        "",
        "http://127.0.0.1:8000\n",
        "http://127.0.0.1:8000/",
        "http://127.0.0.1:8000/path",
        "http://user@127.0.0.1:8000",
        "http://[::1",
        "http://.:8000",
        "http://-:8000",
        "http://127.0.0.1:99999",
        "https://127.0.0.1:8000",  # 同源但协议不匹配（非allowlist）
    ]:
        assert _is_origin_allowed(bad, "localhost:9999", "http") is False


def test_frame_packet_wall_timestamp_prevents_mp4_false_expiry():
    """MP4 使用相对 PTS 时，JPEG 帧龄应使用单调 wall_timestamp 并拒绝超过 2 秒的过期帧"""
    pipe = AsyncPipeline()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    pkt_fresh = FramePacket(
        camera_id="HallWide",
        timestamp=12.5,
        frame_number=1,
        frame=frame,
        width=100,
        height=100,
        fps=10.0,
        wall_timestamp=time.monotonic(),
    )
    pkt_stale = FramePacket(
        camera_id="HallSeg",
        timestamp=10.0,
        frame_number=1,
        frame=frame,
        width=100,
        height=100,
        fps=10.0,
        wall_timestamp=time.monotonic() - 5.0,
    )
    pipe.latest_frames["HallWide"] = pkt_fresh
    pipe.latest_frames["HallSeg"] = pkt_stale
    prev_pipe = gateway.pipeline
    try:
        gateway.set_pipeline(pipe)
        jpeg = gateway.get_latest_frame_jpeg("HallWide")
        assert jpeg is not None and len(jpeg) > 100
        assert gateway.get_latest_frame_jpeg("HallSeg") is None
    finally:
        gateway.pipeline = prev_pipe


def test_api_epoch_seq_placeholder_and_same_seq_mapping_update():
    """验证无快照返回 timestamp=0.0，且同一检测 seq 下映射更新能反映到 API 响应"""
    pipe = AsyncPipeline()
    prev_pipe = gateway.pipeline
    try:
        gateway.set_pipeline(pipe)
        client = TestClient(app)

        # 1. 无快照/无检测时返回 timestamp=0.0, seq=0, 且带非空 UUID epoch
        r_trk = client.get("/api/global-tracks")
        assert r_trk.status_code == 200
        d_trk = r_trk.json()
        assert d_trk["timestamp"] == 0.0
        assert d_trk["seq"] == 0
        assert d_trk["epoch"] == pipe.epoch and len(d_trk["epoch"]) == 32

        # 2. 放入 seq=1 的检测包，最初未映射 (global_id=-5)，随后映射更新为 1001（seq 仍为 1）
        det_pkt = DetectionPacket(
            camera_id="HallWide",
            timestamp=time.time(),
            frame_number=1,
            frame=np.zeros((10, 10, 3), dtype=np.uint8),
            detections=[{"local_track_id": 5, "bbox": [10, 10, 50, 90], "confidence": 0.9}],
            width=1280,
            height=720,
            seq=1,
        )
        pipe.latest_detections["HallWide"] = det_pkt

        d1 = client.get("/api/cameras/HallWide/detections").json()
        assert d1["seq"] == 1
        assert d1["global_tracks"][0]["global_id"] == -5

        pipe.id_mapping_cache[("HallWide", 5)] = 1001
        d2 = client.get("/api/cameras/HallWide/detections").json()
        assert d2["seq"] == 1
        assert d2["global_tracks"][0]["global_id"] == 1001
    finally:
        gateway.pipeline = prev_pipe


def test_floor_layout_degraded_when_missing(monkeypatch):
    """楼层配置缺失或为空时，/api/floor-layout 应返回 degraded: true"""
    from mall_flow.utils import config_manager

    monkeypatch.setattr(config_manager, "reload", lambda: None)
    monkeypatch.setattr(config_manager, "get_floor_layout", lambda: {})
    client = TestClient(app)
    resp = client.get("/api/floor-layout")
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("degraded") is True


@pytest.mark.asyncio
async def test_websocket_rejects_duplicate_and_malformed_origin():
    """WebSocket 握手应拒绝畸形与重复 Origin 头并返回 1008"""
    from starlette.websockets import WebSocketDisconnect
    client = TestClient(app)
    with pytest.raises(WebSocketDisconnect) as exc1:
        with client.websocket_connect("/ws", headers={"origin": "http://127.0.0.1:8000/bad"}):
            pass
    assert exc1.value.code == 1008

    # 直接以 ASGI scope 发送两个独立的 origin 头验证拒绝码 1008
    sent = []
    async def receive():
        return {"type": "websocket.connect"}
    async def send(msg):
        sent.append(msg)

    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "ws",
        "path": "/ws",
        "raw_path": b"/ws",
        "query_string": b"",
        "headers": [
            (b"host", b"127.0.0.1:8000"),
            (b"origin", b"http://127.0.0.1:8000"),
            (b"origin", b"http://127.0.0.1:8000"),
        ],
    }
    await app(scope, receive, send)
    assert any(m["type"] == "websocket.close" and m.get("code") == 1008 for m in sent)


@pytest.mark.asyncio
async def test_reid_only_low_projection_quality_updates_ema_and_monotonic_clock():
    """无世界坐标(quality=0.05)仍应更新Re-ID特征，迟到批次不得倒退融合时钟，过期后id_mapping应清除"""
    from mall_flow.fusion.async_service import AsyncCameraObservation, AsyncFusionCore

    core = AsyncFusionCore(feature_threshold=0.65, min_hits=1, max_age_seconds=1.0)
    f1 = np.ones(128, dtype=np.float32)
    f1 /= np.linalg.norm(f1)

    # 首帧低置信度不建特征，第二帧高置信度但 quality=0.05 应补入特征
    await core.process_observations([
        AsyncCameraObservation("camA", 1, 100.0, [0, 0, 50, 100], None, None, confidence=0.3, quality=0.05)
    ])
    assert core.global_tracks[1000].ema_feature is None

    res2 = await core.process_observations([
        AsyncCameraObservation("camA", 1, 100.2, [0, 0, 50, 100], None, f1, confidence=0.9, quality=0.05)
    ])
    assert core.global_tracks[1000].ema_feature is not None
    assert ("camA", 1) in res2.id_mapping

    # 迟到批次带更早时间戳 50.0，不得倒退 _last_process_time
    await core.process_observations([
        AsyncCameraObservation("camB", 2, 50.0, [0, 0, 50, 100], None, -f1, confidence=0.9, quality=0.05)
    ])
    assert core._last_process_time >= 100.2

    # 推进时间超过 max_age_seconds=1.0，id_mapping 中应移除过期条目
    res3 = await core.process_observations([], frame_time=102.0)
    assert ("camA", 1) not in res3.id_mapping


@pytest.mark.asyncio
async def test_lost_reacquisition_enforces_per_camera_uniqueness():
    """同一批次中来自同一摄像头的两个目标不得同时重连到同一条 Lost 轨迹"""
    from mall_flow.fusion.async_service import AsyncCameraObservation, AsyncFusionCore

    core = AsyncFusionCore(max_distance=2.0, feature_threshold=0.5, min_hits=1, max_age_seconds=1.0)
    f = np.ones(128, dtype=np.float32)
    f /= np.linalg.norm(f)

    await core.process_observations([
        AsyncCameraObservation("camA", 1, 1.0, [0, 0, 50, 100], [5.0, 5.0], f, 0.9)
    ])
    await core.process_observations([], frame_time=2.5)
    assert 1000 in core.lost_tracks

    res = await core.process_observations([
        AsyncCameraObservation("camA", 10, 3.0, [0, 0, 50, 100], [5.1, 5.0], f, 0.9),
        AsyncCameraObservation("camA", 11, 3.0, [20, 0, 70, 100], [5.2, 5.0], f, 0.9),
    ])
    assert res.id_mapping[("camA", 10)] != res.id_mapping[("camA", 11)]


def test_resolved_floor_bounds_single_authority(monkeypatch):
    """后端统一解析非零原点与 dimensions 边界"""
    from mall_flow.utils import config_manager

    monkeypatch.setattr(
        config_manager,
        "get_floor_layout",
        lambda: {"map_info": {"real_world_bounds": {"min_x": -5.0, "min_y": 2.0, "max_x": 45.0, "max_y": 22.0}}},
    )
    assert config_manager.get_resolved_floor_bounds() == (-5.0, 2.0, 45.0, 22.0)


@pytest.mark.asyncio
async def test_long_gap_without_empty_ticks_expires_active_id_before_association():
    """长间隔期间无空帧tick时，超时Active轨迹必须在关联前被清理，不得复活旧ID"""
    from mall_flow.fusion.async_service import AsyncCameraObservation, AsyncFusionCore

    core = AsyncFusionCore(max_distance=1.5, min_hits=1, max_age_seconds=1.0, lost_ttl_seconds=3.0)
    f1 = np.ones(128, dtype=np.float32)
    f1 /= np.linalg.norm(f1)

    r1 = await core.process_observations([
        AsyncCameraObservation("camA", 1, 1.0, [0, 0, 50, 100], [5.0, 5.0], f1, 0.9)
    ])
    old_gid = r1.id_mapping[("camA", 1)]

    # 中间没有任何空tick，直接 99 秒后用相同 local_track_id 和相反特征到达
    r2 = await core.process_observations([
        AsyncCameraObservation("camA", 1, 100.0, [0, 0, 50, 100], [5.0, 5.0], -f1, 0.9)
    ])
    assert r2.id_mapping[("camA", 1)] != old_gid


@pytest.mark.asyncio
async def test_inflight_ws_broadcast_cancelled_on_pipeline_switch():
    """切换pipeline时必须取消旧代际在途WS广播，防止旧消息在切换后发出"""
    import asyncio
    from mall_flow.api.async_main import PipelineAPIGateway

    gw = PipelineAPIGateway()
    sent_payloads = []
    send_started = asyncio.Event()

    async def slow_broadcast(msg: str):
        send_started.set()
        await asyncio.sleep(5.0)
        sent_payloads.append(msg)

    gw.websocket_manager.broadcast = slow_broadcast

    q1 = asyncio.Queue()
    p1 = SimpleNamespace(running=True, epoch="epoch-old", fusion_queue=q1)
    gw.set_pipeline(p1)
    broadcaster = asyncio.create_task(gw.start_websocket_broadcaster())

    await q1.put(GlobalTrackUpdate(timestamp=1.0, global_tracks=[], removed_tracks=[], fusion_info={}, id_mapping={}, seq=1))
    await asyncio.wait_for(send_started.wait(), timeout=1.0)

    # 在旧广播挂起期间切换 pipeline
    p2 = SimpleNamespace(running=False, epoch="epoch-new", fusion_queue=asyncio.Queue())
    gw.set_pipeline(p2)
    await asyncio.sleep(0.05)
    broadcaster.cancel()
    try:
        await broadcaster
    except asyncio.CancelledError:
        pass

    assert sent_payloads == []


@pytest.mark.asyncio
async def test_expired_backlogged_observation_does_not_create_track():
    """超过 max_age_seconds 的积压旧观测不得在同一周期创建新轨迹"""
    from mall_flow.fusion.async_service import AsyncCameraObservation, AsyncFusionCore

    core = AsyncFusionCore(max_distance=1.5, min_hits=1, max_age_seconds=2.0)
    f1 = np.ones(128, dtype=np.float32)
    f1 /= np.linalg.norm(f1)

    res = await core.process_observations(
        [AsyncCameraObservation("camA", 1, 100.0, [0, 0, 50, 100], [5.0, 5.0], f1, 0.9)],
        frame_time=120.0,
    )
    assert len(res.global_tracks) == 0
    assert len(core.global_tracks) == 0


@pytest.mark.asyncio
async def test_broadcaster_exits_cleanly_on_lifespan_cancel():
    """外部关停取消 broadcaster 任务时，必须立即退出而不继续循环"""
    import asyncio
    from mall_flow.api.async_main import PipelineAPIGateway

    gw = PipelineAPIGateway()
    send_started = asyncio.Event()

    async def slow_broadcast(msg: str):
        send_started.set()
        await asyncio.sleep(5.0)

    gw.websocket_manager.broadcast = slow_broadcast
    q1 = asyncio.Queue()
    p1 = SimpleNamespace(running=True, epoch="epoch-1", fusion_queue=q1)
    gw.set_pipeline(p1)
    broadcaster = asyncio.create_task(gw.start_websocket_broadcaster())

    await q1.put(GlobalTrackUpdate(timestamp=1.0, global_tracks=[], removed_tracks=[], fusion_info={}, id_mapping={}, seq=1))
    await asyncio.wait_for(send_started.wait(), timeout=1.0)

    broadcaster.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(broadcaster, timeout=1.0)


@pytest.mark.asyncio
async def test_server_side_trajectory_buffer_bounded_ordered_and_ws_serialized():
    """验证后端 AsyncFusedTrack 有界真实历史轨迹缓冲（防静止抖动冲刷、<=60点、JSON 可序列化、WS/REST 零破坏）"""
    import json
    from mall_flow.api.async_main import PipelineAPIGateway
    from mall_flow.fusion.async_service import AsyncCameraObservation, AsyncFusionCore

    core = AsyncFusionCore(max_distance=2.0, min_hits=1, max_age_seconds=5.0)
    feat = np.ones(128, dtype=np.float32)
    feat /= np.linalg.norm(feat)

    # 1. Stationary jitter (< 0.05m) should NOT flood the ring buffer
    for step in range(10):
        await core.process_observations(
            [AsyncCameraObservation("camA", 1, 10.0 + step * 0.1, [0, 0, 50, 100], [2.0 + (step % 2) * 0.005, 3.0], feat, 0.9)],
            frame_time=10.0 + step * 0.1,
        )
    track = next(iter(core.global_tracks.values()))
    assert len(track.trajectory) == 1

    # 2. Continuous movement over 80 steps must be ordered and capped at maxlen=60
    for step in range(1, 85):
        t = 12.0 + step * 0.2
        x = 2.0 + step * 0.15
        y = 3.0 + step * 0.05
        res = await core.process_observations(
            [AsyncCameraObservation("camA", 1, t, [0, 0, 50, 100], [x, y], feat, 0.9)],
            frame_time=t,
        )
    assert len(res.global_tracks) == 1
    tr = res.global_tracks[0]
    traj = list(tr.trajectory)
    assert len(traj) == 60
    assert traj[0][0] < traj[-1][0] and traj[0][1] < traj[-1][1]

    # 3. Verify WS _format_trajectory_update preserves existing contract and adds JSON-serializable trajectory
    gw = PipelineAPIGateway()
    upd = GlobalTrackUpdate(
        timestamp=30.0,
        global_tracks=[{
            "global_id": tr.global_id,
            "world_position": {"x": tr.world_position[0], "y": tr.world_position[1]},
            "velocity": {"vx": tr.velocity[0], "vy": tr.velocity[1]},
            "cameras": tr.cameras,
            "confidence": tr.confidence,
            "age": tr.age,
            "hit_streak": tr.hit_streak,
            "trajectory": traj,
        }],
        removed_tracks=[],
        fusion_info={},
        id_mapping={},
        seq=42,
    )
    msg = gw._format_trajectory_update(upd, epoch="ep-trail")
    encoded = json.dumps(msg)
    decoded = json.loads(encoded)
    assert decoded["type"] == "trajectory_update"
    gt = decoded["data"]["global_tracks"][0]
    assert gt["global_id"] == tr.global_id
    assert "world_position" in gt and "velocity" in gt and "cameras" in gt
    assert len(gt["trajectory"]) == 60
    assert isinstance(gt["trajectory"][0][0], float)
