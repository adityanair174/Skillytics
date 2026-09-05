---
title: Canonical Two-Camera Pipeline
page_type: workflow
status: canonical
updated: 2026-07-26
summary: End-to-end explanation of the canonical `run_game` product flow.
source_paths:
  - product_pipeline/README.md
  - product_pipeline/PRODUCT_DECISIONS.md
  - product_pipeline/src/product_pipeline/run_game.py
  - product_pipeline/src/product_pipeline/detect_track.py
  - product_pipeline/src/product_pipeline/associate_global.py
  - product_pipeline/src/product_pipeline/associate_global_reid.py
  - product_pipeline/src/product_pipeline/distance_metrics.py
  - product_pipeline/src/product_pipeline/ball_tracking.py
  - product_pipeline/src/product_pipeline/team_detection.py
  - product_pipeline/src/product_pipeline/game_analytics.py
  - product_pipeline/tests/test_e2e_smoke.py
  - product_pipeline/tests/test_game_analytics.py
  - product_pipeline/tests/test_global_association.py
  - product_pipeline/tests/test_associate_global_reid.py
  - product_pipeline/tests/test_calibration_gate.py
---

# Canonical Two-Camera Pipeline

## What This Page Answers

This page answers how the main product run works from input videos to final artifacts, including where calibration, association, distance, and optional ball/game analytics plug in.

## Current Truth

The canonical product run is `python -m product_pipeline.run_game`. It expects two videos, one calibration-points YAML, one field specification, and an output directory. The result is a reproducible artifact bundle centered on player movement in metric field space.

If you want the same system as a visual render instead of a prose walkthrough, open [[pipeline-visual-map]].

## Why This Approach Won

This flow won because it keeps the run deterministic and inspectable:

- each stage has a concrete input and output
- calibration can fail fast before expensive downstream work is trusted
- tracking and association remain debuggable per camera and in fused field space
- outputs are export-first, which works well for local debugging and worker jobs

## Main Entrypoints

- `python -m product_pipeline.run_game`
- `product_pipeline/scripts/run_game.sh`
- packaged CLI alias: `product-run`

## Inputs

Required inputs:

- `--left-video`
- `--right-video`
- `--calibration-points`
- `--field-spec`
- `--output-dir`

Common runtime controls:

- `--right-offset-frames`
- detection model and threshold settings
- association thresholds
- `--identity-mode reid` with optional de-crossing overrides; its validated recipe is
  OSNet at `0.20` with guarded handoff refinement
- distance cleanup thresholds
- calibration hard-fail threshold

Optional additive inputs:

- `--ball-weights`
- `--ball-model-name`
- `--ball-config`
- `--ball-proximity-m`
- `--team-seeds`
- `--skip-team-detection`

## Current Run Flow

1. Validate input paths and resolve effective configuration. ReID mode also
   preflights the pinned OSNet checkpoint and checksum before creating output
   artifacts or starting expensive model work.
2. Solve per-camera image-to-field homographies from the calibration points.
3. Enforce the calibration RMSE hard-fail gate.
4. Run RF-DETR plus ByteTrack independently on left and right videos.
5. Project detections to metric field coordinates. For point-and-line
   calibrations, `support_image_points` preserve the full manually observed
   field-line coverage for trust classification without changing the
   homography solve.
6. Compute the aligned frame window between the two cameras.
7. Associate left and right player tracks into global player IDs. Geometry association is the overall default. When ReID is explicitly selected, the validated recipe uses OSNet de-crossing at `0.20`, guarded handoff refinement, and OSNet appearance plus field evidence. It rejects a proposed cluster union if any newly combined simultaneous cross-camera member pair either violates the 2.5 m median field gate or sustains 15 consecutive bad frames above it. Only verified goal-zone links may use the relaxed 9 m keeper ceiling.
8. Smooth and segment player trajectories, interpolate short gaps, and clamp implausible motion before accumulating distance.
9. Optionally run per-camera ball tracking, fuse the aligned ball timeline, run seeded team identification when `--team-seeds` is provided, and compute possession/pass analytics from the filtered competitive team map. The promoted ball preset searches every frame during a short acquisition/reacquisition burst, then bounds prolonged idle global sweeps to one in five frames.
10. Export the artifact bundle, trust-gated post-game report, analytics visuals,
    and run manifest.

The field-map exporter expires both player and ball trail points by aligned video-frame age.
An intermittent identity therefore cannot connect observations separated by more than the
configured trail window merely because its deque still contains a small number of points.

## Outputs

Core outputs:

- `player_metrics.csv`
- `player_metrics.json`
- `global_track_map.csv`
- `global_tracks_timeline.json`
- `field_positions_timeline.json`
- `detections_left_tracks.json`
- `detections_right_tracks.json`
- `global_overlay.mp4`
- `run_manifest.json`

Current canonical runs also export:

- `field_map_timeline.json`
- `field_map_overlay.mp4`

Optional integrated outputs:

- `ball_timeline.json`
- `ball_timeline_display.json`
- `game_analytics.json`
- `team_identification.json`
- `post_game_report.json`
- `analytics_visuals/` heatmaps, leaderboards, possession/passing charts, and
  touch/pass CSVs
- `field_map_overlay_debug.mp4`
- `review_combo_overlay.mp4`

The trust-aware display timeline is the default ball input for the product
minimap. The raw sanitized timeline remains the analytics and debug input.

## Important Files

- [../../product_pipeline/src/product_pipeline/run_game.py](../../product_pipeline/src/product_pipeline/run_game.py)
- [../../product_pipeline/src/product_pipeline/detect_track.py](../../product_pipeline/src/product_pipeline/detect_track.py)
- [../../product_pipeline/src/product_pipeline/associate_global.py](../../product_pipeline/src/product_pipeline/associate_global.py)
- [../../product_pipeline/src/product_pipeline/associate_global_reid.py](../../product_pipeline/src/product_pipeline/associate_global_reid.py)
- [../../product_pipeline/src/product_pipeline/distance_metrics.py](../../product_pipeline/src/product_pipeline/distance_metrics.py)
- [../../product_pipeline/src/product_pipeline/ball_tracking.py](../../product_pipeline/src/product_pipeline/ball_tracking.py)
- [../../product_pipeline/src/product_pipeline/team_detection.py](../../product_pipeline/src/product_pipeline/team_detection.py)
- [../../product_pipeline/src/product_pipeline/game_analytics.py](../../product_pipeline/src/product_pipeline/game_analytics.py)

## Key Constraints

- this is the system of record for the product, not a notebook convenience path
- calibration failure is a hard stop
- distances are for `person` tracks only
- same-frame dual-camera evidence is fused rather than double-counted
- optional ball features should not be assumed unless ball weights were provided
- team identification is skipped when no seed JSON is supplied; the canonical run does not silently fall back to older unsupervised clustering

## Read Next

- [[pipeline-visual-map]]
- [[calibration]]
- [[team-identification]]
- [[outputs-and-data-contract]]
- [[api-and-worker-flow]]
