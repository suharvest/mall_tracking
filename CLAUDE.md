# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Run Commands

```bash
# Run the async pipeline (primary entry point)
uv run python run_pipeline.py

# Run unit tests
uv run pytest tests/unit/

# Run specific test file
uv run pytest tests/unit/test_fusion.py -v

# Run integration tests
uv run pytest tests/integration/

# Run all tests
uv run pytest

# Format code
uv run black mall_flow/
uv run isort mall_flow/

# Type checking
uv run mypy mall_flow/

# Check system health (after starting pipeline)
curl "http://127.0.0.1:8000/healthz" | jq
curl "http://127.0.0.1:8000/api/stats" | jq
```

## Architecture Overview

This is a **multi-camera person tracking system** using a single-process async pipeline architecture.

### Pipeline Data Flow

```
Frame Generators (5 cameras)
        ↓ FramePacket
    [frame_queue]
        ↓
  Detection Worker (YOLO + ByteTrack + Coordinate Projection)
        ↓ DetectionPacket
   [detection_queue]
        ↓
  ReID Feature Worker (OSNet feature extraction)
        ↓ DetectionWithFeature
   [feature_queue]
        ↓
   Fusion Worker (Global ID assignment, Kalman filtering)
        ↓ GlobalTrackUpdate
   [fusion_queue]
        ↓
  FastAPI Server → WebSocket → Web UI
```

### Key Files

| File | Purpose |
|------|---------|
| `run_pipeline.py` | Main entry point. Defines dataclasses (`FramePacket`, `DetectionPacket`, etc.) and `AsyncPipeline` orchestrator |
| `mall_flow/api/async_main.py` | FastAPI app with HTTP/WebSocket endpoints |
| `mall_flow/detect/yolo.py` | YOLOv8 detector with ByteTrack integration |
| `mall_flow/reid/torchreid_extractor.py` | OSNet-based ReID feature extractor |
| `mall_flow/fusion/async_service.py` | `AsyncFusionCore` - global ID assignment, track association, Kalman filtering |
| `mall_flow/calib/projector.py` | Homography-based pixel→world coordinate projection |
| `configs/cameras_enhanced.yaml` | Camera sources, FPS, homography matrices |
| `configs/system.env` | Device settings, thresholds, algorithm parameters |
| `configs/floor_layout.yaml` | Floor regions, overlap areas for multi-camera fusion |

### Data Packet Flow

Each worker transforms data and passes it to the next via `asyncio.Queue`:

1. **FramePacket**: `{camera_id, timestamp, frame (numpy BGR), width, height}`
2. **DetectionPacket**: `{..., detections: [{local_track_id, bbox, world_position, confidence}]}`
3. **DetectionWithFeature**: `{..., detections: [{..., feature (512-dim vector)}]}`
4. **GlobalTrackUpdate**: `{global_tracks: [{global_id, world_position, velocity}], id_mapping}`

**Critical debugging rule**: If data is missing downstream, trace the field back through workers in `run_pipeline.py` to find where it was dropped.

## Configuration

### Environment Variables (configs/system.env)

- `REMOTE_TORCH_DEVICE`: `mps` (Apple Silicon), `cuda`, or `cpu`
- `YOLO_CONFIDENCE`: Detection threshold (default: 0.35)
- `FUSION_MAX_DISTANCE`: Max meters to associate same person (default: 1.5)
- `FUSION_FEATURE_THRESHOLD`: ReID similarity threshold (default: 0.75)

### Camera Configuration (configs/cameras_enhanced.yaml)

Each camera has: `url`, `fps`, `model_key`, `homography_file`, `visibility_polygon`

### Floor Layout (configs/floor_layout.yaml)

Defines world coordinate bounds (30.6m × 16.2m), regions, and camera overlap areas.

## Common Issues

1. **Bounding boxes not showing**: Ensure workers copy all fields when creating new packets (`detection.copy()`)

2. **ID instability (drift)**: Check `mall_flow/fusion/async_service.py` - association scoring should weight spatial distance and feature similarity heavily

3. **No data on frontend**: Check `logs/mall_flow.log` for worker exceptions - any worker failure breaks the pipeline chain

4. **Low performance**:
   - Verify `REMOTE_TORCH_DEVICE` is set correctly
   - Lower camera FPS in `cameras_enhanced.yaml`
   - Check queue size warnings in logs

## API Endpoints

- `GET /healthz` - System health check
- `GET /api/stats` - Performance statistics
- `GET /api/cameras/{id}/frame` - JPEG frame (2 FPS polling)
- `GET /api/cameras/{id}/detections` - Detection boxes with global IDs
- `GET /api/floor-layout` - Floor configuration
- `WebSocket /ws` - Real-time trajectory updates

## Testing

```bash
# Debug spatial association
uv run python debug/debug_spatial_association.py

# Debug ZMQ (legacy)
uv run python debug/debug_zmq.py

# Standalone tests for specific modules
uv run python tests/standalone/test_reid_simple.py
```

## Project Structure

```
run_pipeline.py          # Entry point
mall_flow/
  api/                   # FastAPI server, WebSocket, static files
  detect/                # YOLO detection + ByteTrack
  reid/                  # ReID feature extractors (OSNet, TorchReID)
  fusion/                # Multi-camera fusion, Kalman filter, track management
  calib/                 # Coordinate projection (homography)
  utils/                 # Config, logging, timing utilities
configs/                 # YAML configs, homography matrices
tests/                   # Unit, integration, standalone tests
debug/                   # Debug scripts
logs/                    # Runtime logs
```
