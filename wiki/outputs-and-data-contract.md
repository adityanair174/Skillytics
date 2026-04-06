---
title: Outputs And Data Contract
page_type: contract
status: canonical
updated: 2026-04-05
source_paths:
  - product_pipeline/README.md
  - product_pipeline/src/product_pipeline/report_export.py
  - product_pipeline/src/product_pipeline/run_game.py
  - product_pipeline/src/product_pipeline/game_analytics.py
  - product_pipeline/src/product_pipeline/io_models.py
  - product_pipeline/tests/test_e2e_smoke.py
  - product_pipeline/tests/test_game_analytics.py
  - product_pipeline/tests/test_job_worker_contract.py
---

# Outputs And Data Contract

## What It Is

This page captures the main data interfaces around the canonical two-camera pipeline: required inputs, exported artifacts, and the shape and meaning of the run manifest.

## Why It Exists

The pipeline is useful only if downstream consumers can rely on a stable bundle. Local runs, worker jobs, and frontend polling all depend on the same artifact and manifest contract.

## Main Entrypoints

- Local artifact export: [../product_pipeline/src/product_pipeline/report_export.py](../product_pipeline/src/product_pipeline/report_export.py)
- Run assembly: [../product_pipeline/src/product_pipeline/run_game.py](../product_pipeline/src/product_pipeline/run_game.py)
- Worker contract: [../product_pipeline/src/product_pipeline/job_worker.py](../product_pipeline/src/product_pipeline/job_worker.py)

## Inputs

The canonical local run expects:

- left video path
- right video path
- calibration-points YAML
- field-spec YAML
- optional right camera frame offset
- optional runtime settings and thresholds

The cloud job payload mirrors those inputs using S3 URIs instead of local paths.

## Required Outputs

`report_export.py` defines these required files:

- `player_metrics.csv`
- `player_metrics.json`
- `global_track_map.csv`
- `global_tracks_timeline.json`
- `field_positions_timeline.json`
- `detections_left_tracks.json`
- `detections_right_tracks.json`
- `global_overlay.mp4`
- `run_manifest.json`

Current canonical runs also write:

- `field_map_timeline.json`
- `field_map_overlay.mp4`

When ball tracking is enabled in the full pipeline, runs can also write:

- `ball_timeline.json`
- `game_analytics.json`

## Artifact Semantics

- `player_metrics.*`: per-global-player movement summary. Current code can include `team_id`, acceleration extrema, walk/jog/run/sprint distance splits, and possession/pass fields when those analytics are available.
- `global_track_map.csv`: mapping between global player IDs and left/right local track IDs, including camera support and association evidence summary.
- `global_tracks_timeline.json`: aligned cross-camera track timeline.
- `field_positions_timeline.json`: player coordinates on the field plane by aligned frame.
- `detections_left_tracks.json` and `detections_right_tracks.json`: per-camera detections and local tracking outputs.
- `global_overlay.mp4`: side-by-side visual sanity-check overlay.
- `field_map_*`: 2D field-view artifacts for motion playback.
- `ball_timeline.json`: fused aligned-frame ball detections in field coordinates.
- `game_analytics.json`: possession, touch, pass, turnover, and team summary outputs derived from ball timeline plus player field positions.

## Manifest Shape

`run_manifest.json` records:

- input paths and frame offset
- effective runtime settings
- field dimensions
- alignment summary
- counts such as aligned frames and number of global player IDs
- overlay and field-map export metadata
- distance quality counters
- timings
- hardware information
- output paths and required output list

When available, the manifest also records:

- `ball_tracking` summary counts
- `game_analytics_summary`
- `team_stats`
- team count inside `counts`

## Quality Semantics

The `distance_quality` section makes quality gates and cleanup explicit:

- calibration gate pass/fail status
- left and right RMSE values
- RMSE threshold
- gap fill limit
- interpolated point count
- segment split count
- speed clamp event count

This is the main place to look when a run “works” but the metric quality is questionable.

## Important Constraints

- Distance metrics are based on `person` tracks only.
- `camera_support` distinguishes left-only, right-only, and both-camera support.
- The manifest is the summary interface for both local inspection and cloud job polling.
- Tests expect the field-map artifacts and manifest wiring to exist in the canonical flow.
- The player metrics CSV is dynamic: the exporter only includes metric columns that are actually present in the computed rows.
- The API/worker contract still centers on the core batch artifacts; optional ball/game outputs appear when the underlying run enabled those features.

## Source Anchors

- [../product_pipeline/README.md](../product_pipeline/README.md)
- [../product_pipeline/src/product_pipeline/report_export.py](../product_pipeline/src/product_pipeline/report_export.py)
- [../product_pipeline/src/product_pipeline/run_game.py](../product_pipeline/src/product_pipeline/run_game.py)
- [../product_pipeline/src/product_pipeline/game_analytics.py](../product_pipeline/src/product_pipeline/game_analytics.py)
- [../product_pipeline/src/product_pipeline/io_models.py](../product_pipeline/src/product_pipeline/io_models.py)
- [../product_pipeline/tests/test_e2e_smoke.py](../product_pipeline/tests/test_e2e_smoke.py)
- [../product_pipeline/tests/test_game_analytics.py](../product_pipeline/tests/test_game_analytics.py)
- [../product_pipeline/tests/test_job_worker_contract.py](../product_pipeline/tests/test_job_worker_contract.py)
