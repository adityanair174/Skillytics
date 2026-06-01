---
type: concept
title: Architecture And Finalized Approach
slug: wiki/core/architecture-and-finalized-approach
tags:
- skillytics
- wiki
- core
- architecture
- canonical
wiki_title: Architecture And Finalized Approach
wiki_page_type: architecture
wiki_status: canonical
wiki_updated: 2026-04-17
wiki_summary: Why Skillytics settled on its current two-camera metric-space architecture instead of older alternatives.
wiki_source_paths:
- product_pipeline/README.md
- product_pipeline/PRODUCT_DECISIONS.md
- product_pipeline/src/product_pipeline/run_game.py
- product_pipeline/src/product_pipeline/detect_track.py
- product_pipeline/src/product_pipeline/associate_global.py
- product_pipeline/src/product_pipeline/distance_metrics.py
- product_pipeline/src/product_pipeline/ball_tracking.py
- product_pipeline/src/product_pipeline/game_analytics.py
wiki_source_path: wiki/core/architecture-and-finalized-approach.md
---

# Architecture And Finalized Approach

## What This Page Answers

This page answers which architecture the repo finally settled on, why that choice won, and how optional ball and game analytics fit without changing the product core.

## Current Truth

The finalized product architecture is:

1. detect and track per camera using RF-DETR plus ByteTrack
2. project detections into field coordinates using manual calibration
3. align the two cameras in time
4. associate players across cameras in shared metric space
5. accumulate player movement in meters after smoothing, gap handling, and speed clamping
6. optionally add ball fusion, team detection, and game analytics during the same run

## Why This Approach Won

This approach won because it trades theoretical elegance for operational reliability.

- It avoids panorama stitching, which adds another brittle geometric layer before analytics can even begin.
- It keeps each camera’s detection and tracking problem local and understandable.
- It moves the hard multi-camera problem into shared field coordinates, which is closer to the product’s real output space anyway.
- It lets calibration quality act as an explicit gate instead of silently polluting downstream metrics.
- It supports a thin cloud wrapper because the batch run is self-contained and artifact-oriented.

## Architectural Decisions That Matter Most

### Two-camera batch over stitched panorama

The repo explicitly chose two-camera batch with no stitching as the canonical product. Stitching still exists historically, but it is not the operational center of the system.

### Metric-space association over image-space hacks

Cross-camera identity is resolved after projection into field coordinates. This matters because the product wants player movement in meters, not just image-space track continuity.

### Distance as a derived analytics layer, not a raw tracker output

Distance is not taken directly from noisy detections. The pipeline fuses, smooths, interpolates short gaps, splits long gaps, and clamps implausible speeds before accumulating distance.

### Ball tracking as an additive lane

The single-camera ball tracker matured separately, but parts of it are now reused by the canonical run when ball weights are supplied. That keeps the player analytics path stable while still allowing richer outputs.

## Optional Extensions That Now Fit The Main Flow

- fused `ball_timeline.json`
- `game_analytics.json`
- seeded team identification and per-player `team_id` when a seed JSON is supplied
- possession, touches, passes, and turnover summaries

These are integrated extensions, not a separate replacement architecture.

## Important Files

- [../../product_pipeline/PRODUCT_DECISIONS.md](../../product_pipeline/PRODUCT_DECISIONS.md)
- [../../product_pipeline/src/product_pipeline/run_game.py](../../product_pipeline/src/product_pipeline/run_game.py)
- [../../product_pipeline/src/product_pipeline/detect_track.py](../../product_pipeline/src/product_pipeline/detect_track.py)
- [../../product_pipeline/src/product_pipeline/associate_global.py](../../product_pipeline/src/product_pipeline/associate_global.py)
- [../../product_pipeline/src/product_pipeline/distance_metrics.py](../../product_pipeline/src/product_pipeline/distance_metrics.py)
- [../../product_pipeline/src/product_pipeline/ball_tracking.py](../../product_pipeline/src/product_pipeline/ball_tracking.py)
- [../../product_pipeline/src/product_pipeline/game_analytics.py](../../product_pipeline/src/product_pipeline/game_analytics.py)

## Key Constraints

- the architecture depends on good field-plane calibration
- the default detector name is `rfdetr-large`, but the code is written around the RF-DETR family rather than a hardcoded local checkpoint path
- the cloud layer should stay thin; `run_game` is still the real system
- old stitching and legacy association code should not be treated as equal alternatives unless the product scope changes

## Read Next

- [[canonical-two-camera-pipeline]]
- [[calibration]]
- [[team-identification]]
- [[ball-tracker-and-game-analytics]]
