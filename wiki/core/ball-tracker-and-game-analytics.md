---
title: Ball Tracker And Game Analytics
page_type: workflow
status: mixed
updated: 2026-04-17
summary: Boundary between the separate ball-tracker program and the optional ball/game analytics path inside the canonical product run.
source_paths:
  - product_pipeline/README.md
  - product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md
  - product_pipeline/src/product_pipeline/run_ball_track_v2.py
  - product_pipeline/src/product_pipeline/ball_track_manager_v2.py
  - product_pipeline/src/product_pipeline/ball_tracking.py
  - product_pipeline/src/product_pipeline/game_analytics.py
  - product_pipeline/src/product_pipeline/team_detection.py
artifact_paths:
  - product_pipeline/configs/ball_track_v2.hybrid_moderate.json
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

## Important Files

- [../../product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md](../../product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md)
- [../../product_pipeline/src/product_pipeline/run_ball_track_v2.py](../../product_pipeline/src/product_pipeline/run_ball_track_v2.py)
- [../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py](../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py)
- [../../product_pipeline/src/product_pipeline/ball_tracking.py](../../product_pipeline/src/product_pipeline/ball_tracking.py)
- [../../product_pipeline/src/product_pipeline/game_analytics.py](../../product_pipeline/src/product_pipeline/game_analytics.py)
- [../../product_pipeline/src/product_pipeline/team_detection.py](../../product_pipeline/src/product_pipeline/team_detection.py)

## Key Constraints

- single-camera ball-tracker results should not be mistaken for the main product output contract
- integrated ball/game outputs only appear when the canonical run enables them
- integrated team analytics only become meaningful when a seed JSON is supplied and team identification reports healthy margins / holdout behavior
- candidate detector improvements must be judged on GT-pack behavior, not just anchor-clip wins
- the ball program is still cam1-oriented, even though transfer to cam0 is now part of evaluation

## Read Next

- [[ball-tracker-program]]
- [[team-identification]]
- [[benchmarks-and-gt]]
- [[models-and-weights]]
