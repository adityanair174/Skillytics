---
type: concept
title: Experiment History
slug: wiki/research/experiment-history
tags:
- skillytics
- wiki
- research
- mixed
wiki_title: Experiment History
wiki_page_type: research
wiki_status: mixed
wiki_updated: 2026-04-06
wiki_summary: Chronological narrative of the major Skillytics repo phases from stitching to the current metric-space product.
wiki_source_paths:
- README.md
- product_pipeline/README.md
- product_pipeline/PRODUCT_DECISIONS.md
- product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md
- pipelines/stitching/README.md
- multi-cam-tracker/Association/README.md
- notebooks/RFDETR_BALL_FINETUNE_RUNBOOK.md
wiki_artifact_paths:
- data_output/ball_track_v2_gt/paired_benchmark_v2/gt_pack_summary.json
- product_pipeline/calibration/calibration_points_16pt.yaml
- product_pipeline/calibration/calibration_points.yaml
wiki_source_path: wiki/research/experiment-history.md
---

# Experiment History

## What This Page Answers

This page answers how Skillytics evolved over time and why the current repo contains a mix of product code, local research assets, and older pipelines.

## Current Truth

Skillytics did not start as the current two-camera metric-space batch system. The repo shows a progression from earlier geometry-heavy stitching work and tracker experiments toward a simpler, more operationally reliable product pipeline.

## Phase 1: Stitching And Fisheye Geometry

An earlier major direction was fisheye stitching. The repo still contains a substantial stitching toolkit under `pipelines/stitching/`, including camera calibration, homography tools, and panorama generation scripts.

This phase mattered because it proved the team could align the cameras geometrically, but it also highlighted how much system complexity stitching added before analytics could even begin.

## Phase 2: Earlier Detection, Tracking, And Association Utilities

The repo also contains older tracking and association surfaces:

- `pipelines/tracking/`
- `pipelines/detection-tracking/`
- `multi-cam-tracker/Association/`
- archived `~/Desktop/Footy-videos-Adi/legacy_code/third_party/YOLOX/`
- archived `~/Desktop/Footy-videos-Adi/legacy_code/third_party/ByteTrack/`

These paths capture earlier detector/tracker utilities, older ByteTrack-centered experimentation, and a previous offline association flow. They are important historically because they contain the groundwork for what later moved into `product_pipeline/`.

## Phase 3: Canonical Product Pipeline Consolidation

The repo then consolidated around `product_pipeline/`. This was the biggest product-level decision shift:

- no stitching in the canonical path
- two fixed cameras only
- per-camera RF-DETR + ByteTrack
- association after projection into shared field coordinates
- movement analytics in meters

This is the phase where the product stopped being “all CV experiments” and became a more opinionated system.

## Phase 4: Ball Tracker As A Separate Program

Ball tracking evolved in parallel rather than inside the player pipeline. That produced:

- `run_ball_track_v2`
- `ball_track_manager_v2.py`
- frozen `hybrid_moderate`
- GT-pack evaluation
- miss-mining and targeted detector finetune loops

The important historical lesson is that ball tracking became rigorous only after the repo moved from clip-by-clip impressions to GT-pack evaluation.

## Phase 5: Dataset And Finetune Discipline

The `data/finetune/cam1_open_ground_v1` tree shows the next maturity step:

- review-set generation
- manual triage
- reviewed export folders
- merged dataset lineages
- hard-negative reduction
- RF-DETR packaging
- frozen checkpoints and candidate evaluations

This is where the ball program began acting like a controlled detector-improvement program instead of loose notebook iteration.

The balanced cleanup pass kept that history intact but moved the heaviest review, merge, and raw-run subtrees to `~/Desktop/Footy-videos-Adi/ball_training/` so the live repo workspace stays focused on the product path.

## Phase 5.5: Sidecar Activity Pipeline Archive

The old pose, drill, and activity line remains part of Skillytics history, but its working copy now lives under `~/Desktop/Footy-videos-Adi/legacy_code/pipelines/activity/` instead of the live repo root.

## Phase 6: Calibration Workflow Refinement

Calibration also evolved. Older practice leaned toward broad manual clicking and larger point sets. The current repo state shows a more conservative pattern:

- trusted 5-point seed
- seeded guidance JSON
- browser validation logic
- explicit negative example in the noisy 16-point file
- validated undistorted 8-point calibration now installed in the workspace, with the older 10-point set retained as comparison evidence

## Phase 7: Integrated Optional Ball And Game Analytics

The latest shift is integration. The main `run_game` flow can now produce:

- `ball_timeline.json`
- `game_analytics.json`
- team detection outputs

This does not collapse the separate ball program. Instead, it reflects the reuse of a stabilized ball component inside the main product run.

## Why This History Matters

The repo only makes sense when you see it as layered history:

- old geometry-heavy attempts
- old tracking utilities
- product consolidation
- separate ball program
- more disciplined benchmark and finetune loops
- calibration hardening

Without that history, agents tend to misread the repo as inconsistent rather than deliberately evolved.

## Read Next

- [[rejected-and-superseded-approaches]]
- [[ball-tracker-program]]
- [[calibration-evolution]]
