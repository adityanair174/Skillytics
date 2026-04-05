---
title: Ball Tracker Baseline And GT
page_type: workflow
status: canonical
updated: 2026-04-05
source_paths:
  - product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md
  - product_pipeline/README.md
  - product_pipeline/src/product_pipeline/ball_track_manager_v2.py
  - product_pipeline/src/product_pipeline/run_ball_track_v2.py
  - product_pipeline/src/product_pipeline/sweep_ball_track_v2.py
  - product_pipeline/tests/test_run_ball_track_v2.py
  - product_pipeline/tests/test_evaluate_ball_track_v2_gt.py
  - product_pipeline/tests/test_evaluate_ball_track_v2_gt_pack.py
---

# Ball Tracker Baseline And GT

## What It Is

This is the current single-camera ball-tracking workflow inside the canonical workspace. It is intentionally separate from the two-camera player analytics pipeline and is used for evaluation, comparison, GT labeling, and miss mining.

## Why It Exists

Ball tracking has a different iteration loop from player tracking. The repo keeps that work isolated so the main product path stays stable while ball-tracker tuning, benchmarking, and GT work can move independently.

## Main Entrypoints

- Frozen baseline launcher: `product_pipeline/scripts/run_ball_track_v2_hybrid_moderate.sh`
- Generic runner: `python -m product_pipeline.run_ball_track_v2`
- Sweep runner: `python -m product_pipeline.sweep_ball_track_v2`
- Benchmark runner: `python -m product_pipeline.benchmark_ball_track_v2`
- Single-clip GT eval: `python -m product_pipeline.evaluate_ball_track_v2_gt`
- GT pack bootstrap: `python -m product_pipeline.bootstrap_ball_track_v2_gt_pack`
- GT frame export: `python -m product_pipeline.export_ball_track_v2_gt_frames`
- GT pack eval: `python -m product_pipeline.evaluate_ball_track_v2_gt_pack`

## Inputs

- one camera clip
- detector weights
- frozen preset config or custom overrides
- optional baseline outputs for comparison
- GT JSON or GT pack manifest for evaluation

## Outputs

- annotated overlay MP4
- COCO-style detections JSON
- tracker metadata JSON
- sweep report JSON for multi-preset comparisons
- per-clip GT reports
- GT pack summary and ranked miss windows
- exported still frames for labeling

## Current Default

- Default preset: `hybrid_moderate`
- Main comparison preset: `continuity`
- Current benchmark center: `paired_benchmark_v2`
- Current process guidance: do GT and miss mining before more blind retuning

## Tracker Behavior

The current tracker keeps tiled RF-DETR search but wraps it in an explicit state machine with modes such as:

- `visible`
- `short_occlusion`
- `reacquire`
- `possession_candidate`

The `hybrid_moderate` preset combines continuity behavior with full-frame fallback and rejoin logic to reduce track fragmentation on unfamiliar or out-of-ROI clips.

## Important Constraints

- This path is single-camera, not the canonical two-camera product flow.
- The detector is still cam1-oriented, so cross-camera transfer is a validation question rather than a solved default.
- The paired benchmark is now the primary benchmark; older clips remain useful diagnostics but are secondary.
- The dedicated `hybrid_moderate` launcher is the preferred default unless the task specifically needs debug overlays or custom config overrides.

## Go Next

- [[canonical-two-camera-pipeline]]
- [[legacy-and-adjacent-r-and-d]]

## Source Anchors

- [../product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md](../product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md)
- [../product_pipeline/README.md](../product_pipeline/README.md)
- [../product_pipeline/src/product_pipeline/ball_track_manager_v2.py](../product_pipeline/src/product_pipeline/ball_track_manager_v2.py)
- [../product_pipeline/src/product_pipeline/run_ball_track_v2.py](../product_pipeline/src/product_pipeline/run_ball_track_v2.py)
- [../product_pipeline/src/product_pipeline/sweep_ball_track_v2.py](../product_pipeline/src/product_pipeline/sweep_ball_track_v2.py)
- [../product_pipeline/tests/test_run_ball_track_v2.py](../product_pipeline/tests/test_run_ball_track_v2.py)
- [../product_pipeline/tests/test_evaluate_ball_track_v2_gt.py](../product_pipeline/tests/test_evaluate_ball_track_v2_gt.py)
- [../product_pipeline/tests/test_evaluate_ball_track_v2_gt_pack.py](../product_pipeline/tests/test_evaluate_ball_track_v2_gt_pack.py)

