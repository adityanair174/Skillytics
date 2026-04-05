---
title: Repo Map
page_type: map
status: mixed
updated: 2026-04-05
source_paths:
  - README.md
  - product_pipeline/README.md
  - pipelines/CANONICAL_PRODUCT_PIPELINE.md
  - SKILLYTICS_PRODUCT_PIPELINE.skill.md
---

# Repo Map

## What It Is

This page is the repo-level navigation map. It exists to answer one question quickly: which folders should you trust as current, and which ones should you read as historical context or adjacent work.

## Canonical Areas

- `product_pipeline/`: current product workspace, including the main batch pipeline, calibration tooling, API/worker path, configs, scripts, tests, and the ball-tracker evaluation lane.
- `product_pipeline/src/product_pipeline/`: canonical Python package.
- `product_pipeline/tests/`: living behavior spec for the canonical workspace.
- `skills/skillytics-product-pipeline/` and `SKILLYTICS_PRODUCT_PIPELINE.skill.md`: repo onboarding and agent guidance aligned with the canonical path.

## Supporting Areas

- `data/`, `data_output/`, `datasets/`: local data, runs, benchmark clips, and GT workspaces. Useful for evaluation, but not the main design spec.
- `models/`: model assets and related resources.
- `third_party/`: vendored dependencies such as ByteTrack and YOLOX.
- `product_pipeline/web/`: browser tools and a frontend reference client for calibration and job submission flow.

## Legacy Or Historical Areas

- `pipelines/stitching/`: older fisheye stitching pipeline. Historical and explicitly out of canonical product scope.
- `multi-cam-tracker/Association/`: older offline cross-camera association workflow, superseded by canonical association inside `product_pipeline`.
- `pipelines/tracking/` and `pipelines/detection-tracking/`: earlier detector/tracker experiments and utilities.
- `pipelines/CANONICAL_PRODUCT_PIPELINE.md`: a pointer that now redirects readers to `product_pipeline/`.

## Adjacent Areas

- `pipelines/activity/`: off-field drill, workout, and activity tracking. Useful, but separate from the match analytics core.
- `notebooks/`: Colab notebooks and runbooks, especially around training and ball-tracker experimentation.
- `src/`: small root-level helper utilities, not the main product package.

## How To Re-enter The Repo

1. Read [../README.md](../README.md).
2. Read [../product_pipeline/README.md](../product_pipeline/README.md).
3. Read [../product_pipeline/PRODUCT_DECISIONS.md](../product_pipeline/PRODUCT_DECISIONS.md).
4. Use [[legacy-and-adjacent-r-and-d]] before reviving older directories.

## Source Anchors

- [../README.md](../README.md)
- [../product_pipeline/README.md](../product_pipeline/README.md)
- [../pipelines/CANONICAL_PRODUCT_PIPELINE.md](../pipelines/CANONICAL_PRODUCT_PIPELINE.md)
- [../SKILLYTICS_PRODUCT_PIPELINE.skill.md](../SKILLYTICS_PRODUCT_PIPELINE.skill.md)

