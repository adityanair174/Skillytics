# Product Pipeline (Canonical)

This is the canonical Skillytics product workspace for two-camera football analytics.

Scope:
- Two input videos (`left.mp4`, `right.mp4`)
- RF-DETR + ByteTrack per camera
- Cross-camera global player identity
- Distance covered in meters using manual field calibration
- Output bundle: JSON + CSV + overlay MP4

Experimental additive path:
- single-camera tiled ball tracker with explicit occlusion/reacquire state machine
- entrypoint: `python -m product_pipeline.run_ball_track_v2`

Out of scope:
- Stitching pipeline
- Real-time Colab/ngrok path
- Full auth/multi-tenant cloud API hardening

## Quick Start

1. Create environment and install dependencies (Python 3.11 recommended; Python 3.14 is not supported by pinned NumPy wheel set):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

2. Run one game:

```bash
python -m product_pipeline.run_game \
  --left-video /abs/path/left.mp4 \
  --right-video /abs/path/right.mp4 \
  --calibration-points /abs/path/calibration_points.yaml \
  --field-spec /abs/path/field_template.yaml \
  --right-offset-frames 0 \
  --gap-fill-max-frames 45 \
  --calibration-rmse-hard-fail-m 0.5 \
  --output-dir /abs/path/output/game_001
```

3. Use the shell wrapper (optional):

```bash
./scripts/run_game.sh --left-video ... --right-video ... --calibration-points ... --field-spec ... --output-dir ...
```

## Experimental Ball Tracker V2

This path is separate from the canonical two-camera player pipeline. It is intended for
single-camera ball detection/tracking experiments on raw `cam1` clips.

Run it with:

```bash
python -m product_pipeline.run_ball_track_v2 \
  --input-video /abs/path/cam1_clip.mp4 \
  --weights /abs/path/checkpoint_best_ema.pth \
  --output-dir /abs/path/output/ball_v2
```

Shell wrapper:

```bash
./scripts/run_ball_track_v2.sh --input-video ... --weights ... --output-dir ...
```

Outputs:
- `annotated_balltrack_v2.mp4`
- `detections_coco_balltrack_v2.json`
- `detections_meta_balltrack_v2.json`

The tracker keeps the current tiled RF-DETR search but replaces generic association with
an explicit ball state machine:
- `visible`
- `short_occlusion`
- `reacquire`
- `possession_candidate`

## Required Outputs

Each run writes:
- `player_metrics.csv`
- `player_metrics.json`
- `global_track_map.csv`
- `global_tracks_timeline.json`
- `field_positions_timeline.json`
- `detections_left_tracks.json`
- `detections_right_tracks.json`
- `global_overlay.mp4`
- `run_manifest.json`

Additional 2D map artifacts:
- `field_map_timeline.json`
- `field_map_overlay.mp4`

`run_manifest.json` includes a `distance_quality` section with:
- calibration gate status and RMSE values
- interpolation and segment split counters
- distance speed-clamp counter

## Calibration Inputs

Manual cone-marked correspondences are expected in YAML:
- Image points for each camera
- Matching field points in meters
- Field size in meters

See:
- `calibration/field_template.yaml`
- `calibration/field_37_25x27_75.yaml`
- `calibration/cone_layout.template.yaml`
- `samples/tiny_calibration_points.yaml`
- `calibration/README.md`

### Browser Calibration Tool

Static tool for cone-click calibration:
- `web/calibration_tool/index.html`
- `web/calibration_tool/app.js`

Use it by serving the folder:

```bash
./scripts/run_frontend_demo.sh --app calibration_tool --port 5174
```

Then open `http://localhost:5174`.

## AWS Notes

Primary runtime target is AWS GPU instances. Default model is `rfdetr-large`.

### S3 + SQS Worker

Run the EC2 worker:

```bash
./scripts/run_worker.sh \
  --queue-url "https://sqs.us-east-1.amazonaws.com/123456789012/product-pipeline-jobs" \
  --region us-east-1
```

Job message schema:

```json
{
  "job_id": "game_001",
  "input": {
    "left_video_s3_uri": "s3://my-bucket/uploads/game_001/left.mp4",
    "right_video_s3_uri": "s3://my-bucket/uploads/game_001/right.mp4",
    "calibration_points_s3_uri": "s3://my-bucket/uploads/game_001/calibration_points.yaml",
    "field_spec_s3_uri": "s3://my-bucket/config/field_template.yaml",
    "right_offset_frames": 0
  },
  "output": {
    "s3_uri": "s3://my-bucket/jobs/game_001"
  },
  "settings": {
    "detection_mode": "model",
    "model_name": "rfdetr-large"
  }
}
```

Worker behavior:
- downloads all job inputs from S3
- runs the canonical `run_game` pipeline
- uploads outputs to `s3://.../outputs/`
- writes job status to `s3://.../job_status.json`

### FastAPI Backend

Run backend:

```bash
./scripts/run_api.sh \
  --host 0.0.0.0 \
  --port 8080 \
  --region us-east-1 \
  --queue-url "https://sqs.us-east-1.amazonaws.com/123456789012/product-pipeline-jobs" \
  --bucket "my-bucket"
```

For browser clients hosted on a different origin, pass CORS allow-list entries:

```bash
./scripts/run_api.sh \
  --host 0.0.0.0 \
  --port 8080 \
  --region us-east-1 \
  --queue-url "https://sqs.us-east-1.amazonaws.com/123456789012/product-pipeline-jobs" \
  --bucket "my-bucket" \
  --allow-origin "http://localhost:5173"
```

Endpoints:
- `GET /healthz`
- `POST /v1/jobs/presign-uploads` to get pre-signed S3 upload URLs
- `POST /v1/jobs` to enqueue processing job
- `GET /v1/jobs/{job_id}` to fetch status and artifacts

OpenAPI examples for frontend integration:
- `docs/openapi.examples.yaml`

Frontend reference app:
- `web/frontend_reference/index.html`
- Serve locally with `./scripts/run_frontend_demo.sh --port 5173`

Example create-job request:

```json
{
  "job_id": "game_001",
  "input": {
    "left_video_s3_uri": "s3://my-bucket/uploads/game_001/left/left.mp4",
    "right_video_s3_uri": "s3://my-bucket/uploads/game_001/right/right.mp4",
    "calibration_points_s3_uri": "s3://my-bucket/uploads/game_001/calibration/calibration_points.yaml",
    "field_spec_s3_uri": "s3://my-bucket/uploads/game_001/field/field_spec.yaml",
    "right_offset_frames": 0
  },
  "settings": {
    "model_name": "rfdetr-large",
    "detection_mode": "model"
  }
}
```

### Curl Flow Scripts

Full end-to-end flow (presign, upload, enqueue, poll status):

```bash
API_BASE_URL="http://localhost:8080" \
LEFT_VIDEO_PATH="/abs/path/left.mp4" \
RIGHT_VIDEO_PATH="/abs/path/right.mp4" \
CALIBRATION_POINTS_PATH="/abs/path/calibration_points.yaml" \
FIELD_SPEC_PATH="/abs/path/field_spec.yaml" \
RIGHT_OFFSET_FRAMES=0 \
SETTINGS_JSON_PATH="/abs/path/settings.json" \
./scripts/api_full_flow.sh
```

Individual steps:
- `./scripts/api_presign_uploads.sh`
- `./scripts/api_upload_and_build_create_payload.sh`
- `./scripts/api_create_job.sh`
- `./scripts/api_poll_status.sh`

All scripts are env-driven and write JSON artifacts to `/tmp` by default.

## Locked Product Decisions

See `/Users/adityanair/Dev/skillytics/product_pipeline/PRODUCT_DECISIONS.md` for the locked pipeline rules and non-goals.

## Canonical Note

This folder is now the canonical product workspace:
`/Users/adityanair/Dev/skillytics/product_pipeline`
