---
title: Local Artifact Index
page_type: catalog
status: local-only
updated: 2026-04-06
summary: Quick map of the highest-value local artifact trees in this workspace and what each one is used for.
source_paths:
  - README.md
  - data/finetune/cam1_open_ground_v1/README.md
  - data_output/ball_track_v2_runs/README.md
artifact_paths:
  - product_pipeline/calibration
---

# Local Artifact Index

These trees are valuable context in this workspace, but they are local artifacts rather than stable repo interfaces.

## `data/`

What it holds:

- local test and source videos
- calibration image assets
- finetune workspaces
- mined clip windows
- detector dataset curation material

Why it matters:

This is where much of the ball-detector and calibration evidence actually lives.

## `data_output/`

What it holds:

- ball-tracker run outputs
- GT packs
- compare-vs-baseline summaries
- refined historical ball-track outputs

Why it matters:

This is the main evidence layer for the ball program. If you want to know what happened empirically, start here.

## `datasets/`

What it holds:

- local dataset snapshots such as `nairstats`

Why it matters:

Useful for understanding data provenance, but secondary to the more actively used `data/finetune/` tree.

## `output/`

What it holds:

- local product run outputs

Current high-value example:

- `output/smoke_test_10pt/`

Why it matters:

This is the clearest current proof that the integrated canonical run is producing the full artifact bundle in this workspace.

## `product_pipeline/calibration/`

What it holds:

- field specs
- cone layouts
- seed and active calibration files
- guidance JSON and reference images

Why it matters:

This directory is both config and research evidence. It now documents the transition from old manual clicking to seeded guidance.

## Last-Seen Framing

These trees are documented because they exist in this workspace as of `2026-04-06`. They are useful for agent orientation, but they are also the most likely areas to drift locally over time.

## Read Next

- [[current-state]]
- [[benchmarks-and-gt]]
- [[datasets-and-training-artifacts]]
