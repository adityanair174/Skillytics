---
title: Legacy And Adjacent R&D
page_type: legacy
status: mixed
updated: 2026-04-05
source_paths:
  - pipelines/activity/README.md
  - pipelines/stitching/README.md
  - multi-cam-tracker/Association/README.md
  - pipelines/CANONICAL_PRODUCT_PIPELINE.md
  - README.md
---

# Legacy And Adjacent R&D

## What It Is

This page marks the parts of the repo that are useful context but are not the canonical product implementation path. It exists to prevent accidental drift back into older workflows just because their folders still exist.

## Legacy Systems

### `pipelines/stitching/`

Status: legacy.

This is the older fisheye stitching pipeline. It includes camera calibration, homography estimation, and panorama/video stitching tools. The current product docs explicitly exclude stitching from canonical scope, so this folder is historical unless the product is intentionally reopened in that direction.

Canonical replacement: none. The product chose to drop stitching rather than relocate it.

### `multi-cam-tracker/Association/`

Status: legacy.

This is an older offline association workflow that consumed per-camera tracker JSON plus calibration assets to assign global IDs across cameras.

Canonical replacement: global association inside `product_pipeline`, especially `associate_global.py` and the `run_game` flow.

### `pipelines/tracking/` and `pipelines/detection-tracking/`

Status: legacy.

These folders capture earlier detector/tracker utilities, ByteTrack experiments, and notebook-era execution paths.

Canonical replacement: `product_pipeline/src/product_pipeline/detect_track.py` and the current canonical batch flow.

## Adjacent Systems

### `pipelines/activity/`

Status: adjacent.

This is not stale, but it is a different product/R&D line: off-field workouts, pose-based drill tracking, virtual cones, reaction bubbles, and a structured activity tracker.

Canonical replacement: none. It is adjacent rather than superseded.

### `notebooks/`

Status: adjacent historical context.

These notebooks document training, finetuning, and experimental runs, especially around RF-DETR and ball tracking. They are useful for research memory, but scripts and docs in `product_pipeline/` should win for repeatable product workflows.

Canonical replacement: scripted flows in `product_pipeline/` and selected dataset utilities in `pipelines/datasets/`.

## Supporting But Non-Canonical Areas

- `data/`, `data_output/`, `datasets/`: local assets, benchmark clips, outputs, and GT workspaces.
- `models/`: model assets and supporting resources.
- `src/`: small root-level helpers, not the product package.
- `_archive/`: retired material kept for reference.

## How To Use These Areas Safely

- Read them for context, not for default behavior.
- Confirm whether a canonical replacement exists before changing anything there.
- If you learn something still relevant from a legacy area, propagate the insight into the canonical docs or code path instead of treating the old folder as active by default.

## Source Anchors

- [../pipelines/activity/README.md](../pipelines/activity/README.md)
- [../pipelines/stitching/README.md](../pipelines/stitching/README.md)
- [../multi-cam-tracker/Association/README.md](../multi-cam-tracker/Association/README.md)
- [../pipelines/CANONICAL_PRODUCT_PIPELINE.md](../pipelines/CANONICAL_PRODUCT_PIPELINE.md)
- [../README.md](../README.md)

