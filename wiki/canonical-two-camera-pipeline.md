---
title: Canonical Two-Camera Pipeline
page_type: workflow
status: canonical
updated: 2026-04-05
source_paths:
  - product_pipeline/README.md
  - product_pipeline/PRODUCT_DECISIONS.md
  - product_pipeline/src/product_pipeline/run_game.py
  - product_pipeline/src/product_pipeline/associate_global.py
  - product_pipeline/src/product_pipeline/ball_tracking.py
  - product_pipeline/src/product_pipeline/distance_metrics.py
  - product_pipeline/src/product_pipeline/game_analytics.py
  - product_pipeline/tests/test_e2e_smoke.py
  - product_pipeline/tests/test_game_analytics.py
  - product_pipeline/tests/test_calibration_gate.py
  - product_pipeline/tests/test_global_association.py
---

# Canonical Two-Camera Pipeline

## What It Is

The canonical pipeline is the `run_game` batch flow inside `product_pipeline`. It processes one left/right video pair, solves calibration for both cameras, tracks objects per camera, associates players globally, computes movement metrics in meters, and can optionally fuse ball tracks plus lightweight game analytics before exporting the artifact bundle.

## Why It Exists

This is the product system of record. It is the path that the repo’s current docs, decisions, scripts, backend, and worker all assume when they refer to “the product pipeline.”

## Main Entrypoints

- Python entrypoint: `python -m product_pipeline.run_game`
- Shell wrapper: `product_pipeline/scripts/run_game.sh`
- Packaged script: `product-run`
- Main implementation: [../product_pipeline/src/product_pipeline/run_game.py](../product_pipeline/src/product_pipeline/run_game.py)

## Inputs

- `--left-video`: absolute path to left camera video
- `--right-video`: absolute path to right camera video
- `--calibration-points`: YAML with per-camera image/field correspondences
- `--field-spec`: YAML with field dimensions
- `--right-offset-frames`: integer frame offset used during alignment
- `--output-dir`: output directory for local artifacts

Optional integrated analytics inputs:

- `--ball-weights`: enables full-pipeline ball tracking
- `--ball-model-name`: ball detector model name
- `--ball-config`: ball tracker preset/config JSON
- `--ball-proximity-m`: proximity threshold for possession assignment
- `--skip-team-detection`: disables jersey-color team assignment

Common override knobs:

- detection model name, mode, threshold, and class filter
- association distance threshold and minimum matches
- distance metrics controls such as gap fill, min step, and speed clamp
- calibration RMSE hard-fail threshold
- overlay and field-map rendering settings

## Outputs

The pipeline exports:

- per-camera detections and local tracks
- global track map and aligned global timeline
- player metrics in CSV and JSON, now with richer movement fields when available
- field position timeline
- global overlay MP4
- field-map artifacts
- optional `ball_timeline.json`
- optional `game_analytics.json`
- run manifest with counts, timings, hardware, settings, and quality counters, plus optional ball/team/game summaries

See [[outputs-and-data-contract]] for the detailed artifact contract.

## End-To-End Flow

1. Validate the required input paths.
2. Load config and resolve effective runtime settings.
3. Solve both image-to-field homographies and enforce the calibration RMSE gate.
4. Run RF-DETR + ByteTrack per camera through `VideoDetectorTracker`.
5. Project per-camera detections into field coordinates.
6. Build the left/right alignment plan from video lengths and frame offset.
7. Associate left and right player tracks into global player IDs using shared metric-space evidence.
8. Fuse, smooth, interpolate, segment, and clamp player trajectories before distance accumulation.
9. Optionally run ball tracking on each camera, fuse the aligned ball timeline, and compute possession/pass analytics.
10. Optionally detect teams and merge `team_id` plus player-level game analytics into the player metrics.
11. Export overlays, field-map artifacts, optional ball/game artifacts, and the full output bundle.

## Important Constraints

- The canonical flow is batch-oriented, not real-time.
- Stitching is explicitly out of scope for this pipeline.
- Distance is computed for `person` tracks only.
- Same-frame dual-camera observations are fused in shared field space.
- Gaps longer than the configured limit split trajectory segments instead of being interpolated through.
- Calibration fails hard when either camera exceeds the configured reprojection RMSE threshold.
- Ball tracking is optional in the canonical run and only activates when `--ball-weights` is provided.
- The cloud API/worker path is still documented primarily around the core batch inputs; newer local ball/team options are part of the code path but are not yet prominently surfaced in the API examples.

## Living Spec Signals

- `test_e2e_smoke.py` asserts the main output bundle exists and includes field-map artifacts.
- `test_game_analytics.py` covers possession, touches, passes, and team-level summary behavior.
- `test_calibration_gate.py` asserts bad calibration hard-fails the run.
- `test_global_association.py` asserts mutual-best global association behavior for paired tracks.

## Source Anchors

- [../product_pipeline/README.md](../product_pipeline/README.md)
- [../product_pipeline/PRODUCT_DECISIONS.md](../product_pipeline/PRODUCT_DECISIONS.md)
- [../product_pipeline/src/product_pipeline/run_game.py](../product_pipeline/src/product_pipeline/run_game.py)
- [../product_pipeline/src/product_pipeline/associate_global.py](../product_pipeline/src/product_pipeline/associate_global.py)
- [../product_pipeline/src/product_pipeline/ball_tracking.py](../product_pipeline/src/product_pipeline/ball_tracking.py)
- [../product_pipeline/src/product_pipeline/distance_metrics.py](../product_pipeline/src/product_pipeline/distance_metrics.py)
- [../product_pipeline/src/product_pipeline/game_analytics.py](../product_pipeline/src/product_pipeline/game_analytics.py)
- [../product_pipeline/tests/test_e2e_smoke.py](../product_pipeline/tests/test_e2e_smoke.py)
- [../product_pipeline/tests/test_game_analytics.py](../product_pipeline/tests/test_game_analytics.py)
- [../product_pipeline/tests/test_calibration_gate.py](../product_pipeline/tests/test_calibration_gate.py)
- [../product_pipeline/tests/test_global_association.py](../product_pipeline/tests/test_global_association.py)
