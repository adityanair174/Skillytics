---
title: Repo Map
page_type: catalog
status: mixed
updated: 2026-04-06
summary: Map of the major repo areas with canonical, adjacent, legacy, and local-only labels.
source_paths:
  - README.md
  - SKILLYTICS_PRODUCT_PIPELINE.skill.md
  - product_pipeline/README.md
  - pipelines/CANONICAL_PRODUCT_PIPELINE.md
artifact_paths:
  - product_pipeline/calibration/calibration_points.yaml
---

# Repo Map

## Canonical

### `product_pipeline/`

The real product workspace. This is where the current two-camera batch system, calibration flow, API/worker path, configs, and tests live.

### `wiki/`

The synthesized knowledge and audit layer for humans and agents. It is not higher authority than code, but it is the fastest orientation path and now also the official decision and change record.

### `.obsidian/`

The root-vault Obsidian configuration for the repo. This is what makes the repo root the official working surface instead of the older standalone wiki-folder vault.

### `skills/` and `SKILLYTICS_PRODUCT_PIPELINE.skill.md`

Agent-orientation material aligned with the canonical product path.

## Adjacent

### `pipelines/activity/`

A separate but still meaningful product/R&D line around workouts, drills, virtual cones, and pose-based activity tracking.

### `notebooks/`

Research memory and training notebooks, especially around RF-DETR and ball tracking. Useful context, but not the default execution layer.

### `pipelines/datasets/`

Dataset and review utilities that support the ball-detector program. Important, but not the product run path itself.

## Legacy

### `pipelines/stitching/`

Historical fisheye stitching system. Valuable for context, not the current product.

### `multi-cam-tracker/Association/`

Older offline cross-camera association flow superseded by the logic inside `product_pipeline`.

### `pipelines/tracking/` and `pipelines/detection-tracking/`

Earlier tracker and detector utilities that predate the consolidated product workspace.

## Local-Only Support Areas

### `data/`

Local videos, calibration assets, dataset workspaces, and finetune trees.

### `data_output/`

Benchmark outputs, GT packs, comparison summaries, and refined run artifacts.

### `datasets/`

Local dataset snapshots such as `datasets/nairstats`.

### `output/`

Recent local product runs, including the current `smoke_test_10pt` output bundle.

## How To Re-enter Safely

1. Start in `product_pipeline/`
2. Read this wiki before reviving older folders
3. Use local artifact trees as evidence and context, not as implicit product contracts

## Read Next

- [[wiki/audit/index|Audit And Traceability]]
- [[models-and-weights]]
- [[local-artifact-index]]
- [[rejected-and-superseded-approaches]]
