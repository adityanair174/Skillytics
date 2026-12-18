---
title: Ball Tracker And Game Analytics
page_type: workflow
status: mixed
updated: 2026-12-18
summary: Boundary between the separate ball-tracker program and the optional ball/game analytics path inside the canonical product run, including fisheye-aware ball projection and source-footage overlay validation.
source_paths:
  - product_pipeline/README.md
  - product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md
  - product_pipeline/src/product_pipeline/research/run_ball_track_v2.py
  - product_pipeline/src/product_pipeline/ball_track_manager_v2.py
  - product_pipeline/src/product_pipeline/ball_tracking.py
  - product_pipeline/src/product_pipeline/run_game.py
  - product_pipeline/src/product_pipeline/game_analytics.py
  - product_pipeline/src/product_pipeline/team_detection.py
  - scripts/render_per_camera_overlays.py
artifact_paths:
  - product_pipeline/configs/ball_track_v2.hybrid_moderate.json
  - product_pipeline/configs/profiles/calibration-b.yaml
aliases:
  - Ball And Game Analytics
---

# Ball Tracker And Game Analytics

## What This Page Answers

This page answers a common source of confusion: what belongs to the separate single-camera ball program, and what now lives inside the main two-camera product run.

## Current Truth

There are two related but distinct ball contexts in this repo.

### 1. Separate single-camera ball program

This is the experimental and evaluation lane built around:

- `run_ball_track_v2`
- `ball_track_manager_v2.py`
- frozen `hybrid_moderate`
- GT packs and miss mining

Its job is to improve dedicated ball detection and tracking behavior.

### 2. Optional integrated product path

The canonical `run_game` flow can now use ball weights to:

- track the ball per camera
- fuse a ball timeline
- run seeded team identification when `--team-seeds` is supplied
- assign possession
- export `game_analytics.json`

This is an additive extension inside the main product run, not a replacement for the separate ball program.

Integrated ball projection is now calibration-profile aware. The ball detector/tracker still produces per-camera image detections, but the handoff from image pixel to shared field space goes through the same per-camera image-point transform used by player projection. For the default pinhole calibration path, that transform preserves the legacy undistort behavior. For calibration B, it accepts fisheye intrinsics and the fisheye 10-point profile instead of assuming every camera has a pinhole `K` matrix.

The practical result is that calibration-B product runs can include both players and ball without the ball path crashing on fisheye intrinsics. This does not promote a new ball detector, change the frozen `hybrid_moderate` baseline, or make calibration B the default runtime profile. It only makes the optional integrated ball projection compatible with the calibration profile selected by the run.

## Source-Footage Overlay Validation

The branch also adds `scripts/render_per_camera_overlays.py` as an inspection tool for validating players and ball on the original left/right footage.

The renderer writes separate per-camera overlay videos from saved run artifacts:

- player boxes come from the saved per-camera detections
- the ball comes from the fused field timeline, then projects back through inverse homography and the camera transform
- the ball is drawn only on the camera that detected it

This complements `global_overlay.mp4`, which is useful for combined player inspection but does not show whether the fused ball position still makes sense on each raw camera view. The per-camera renderer is therefore a QA/debug surface for checking that player boxes, ball detections, fisheye projection, and calibration-B geometry agree on source footage.

## Why This Approach Won

The boundary exists because the iteration loops are different.

- The player analytics product path needs stability and artifact consistency.
- The ball program needs benchmark iteration, GT labeling, and candidate comparison.

By keeping the ball program separate but reusable, the repo can improve ball logic without constantly destabilizing the main player pipeline.

The integrated analytics layer now also depends on the seeded team-ID contract. Team possession and pass summaries only trust the filtered competitive labels from `analytics_team_map`; goalkeeper, non-player, and low-confidence inferred labels do not enter those rollups.

## What Is Frozen Vs What Is Experimental

- frozen baseline: `hybrid_moderate`
- main comparison preset: `continuity`
- benchmark of record: `paired_benchmark_v2`
- candidate example that was not promoted: `phase2d_anchor_pair_tinyfar_v1`
- pilot grounds only: ball tracker V3 (`ball_v3/`, `--ball-tracker v3`). It failed its gates and runs by the owner's
  decision (ADR-0012); `run_game` defaults to V2 everywhere else

## Important Files

- [../../product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md](../../product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md)
- [../../product_pipeline/src/product_pipeline/research/run_ball_track_v2.py](../../product_pipeline/src/product_pipeline/research/run_ball_track_v2.py)
- [../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py](../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py)
- [../../product_pipeline/src/product_pipeline/ball_tracking.py](../../product_pipeline/src/product_pipeline/ball_tracking.py)
- [../../product_pipeline/src/product_pipeline/run_game.py](../../product_pipeline/src/product_pipeline/run_game.py)
- [../../product_pipeline/src/product_pipeline/game_analytics.py](../../product_pipeline/src/product_pipeline/game_analytics.py)
- [../../product_pipeline/src/product_pipeline/team_detection.py](../../product_pipeline/src/product_pipeline/team_detection.py)
- [../../scripts/render_per_camera_overlays.py](../../scripts/render_per_camera_overlays.py)

## Key Constraints

- single-camera ball-tracker results should not be mistaken for the main product output contract
- integrated ball/game outputs only appear when the canonical run enables them
- calibration B remains opt-in; the default pinhole runtime path is unchanged by the fisheye-aware ball projection fix
- integrated team analytics only become meaningful when a seed JSON is supplied and team identification reports healthy margins / holdout behavior
- candidate detector improvements must be judged on GT-pack behavior, not just anchor-clip wins
- the ball program is still cam1-oriented, even though transfer to cam0 is now part of evaluation

## Read Next

- [[ball-tracker-program]]
- [[team-identification]]
- [[benchmarks-and-gt]]
- [[models-and-weights]]
