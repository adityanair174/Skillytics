---
title: Current State
page_type: overview
status: mixed
updated: 2026-04-06
summary: Snapshot of the current Skillytics project state and notable signals in this workspace.
source_paths:
  - product_pipeline/README.md
  - product_pipeline/PRODUCT_DECISIONS.md
  - product_pipeline/src/product_pipeline/ball_tracking.py
  - product_pipeline/src/product_pipeline/distance_metrics.py
  - wiki/audit/index.md
artifact_paths:
  - product_pipeline/calibration/calibration_points.yaml
  - product_pipeline/calibration/calibration_points_5pt_backup.yaml
  - product_pipeline/calibration/calibration_guidance.json
aliases:
  - Project State
---

# Current State

## What This Page Answers

This page answers one question: what is true about the project and this workspace right now, before you dive into deeper docs.

## Current Truth

Skillytics is currently centered on a canonical two-camera football analytics pipeline in `product_pipeline/`. The product path is batch-oriented, uses RF-DETR plus ByteTrack per camera, resolves global player identity in shared field coordinates, and exports JSON, CSV, and overlay artifacts. Optional ball tracking, team detection, and game analytics now live inside the same canonical run when the right inputs are provided.

## Active Defaults

- product path: `python -m product_pipeline.run_game`
- detection model default: `rfdetr-large`
- tracking stack: ByteTrack
- calibration hard fail threshold: `0.5m` RMSE
- ball-tracker baseline: frozen `hybrid_moderate`
- ball comparison preset: `continuity`
- benchmark of record for ball-tracker decisions: `paired_benchmark_v2`

## Active Bets

- keep the main product path simple and metric-space based rather than revisiting stitching
- improve calibration reliability through guided point selection rather than larger noisy point sets
- improve ball tracking through GT-driven miss mining and narrow detector updates rather than broad preset sweeps
- keep the cloud wrapper thin and let `run_game` remain the real system of record

## Live Workspace Signals

These are current workspace facts, not timeless product rules:

- the repo root is now the official Obsidian vault, with `.obsidian/` configured to use `wiki/templates/` and `wiki/audit/daily/`
- `wiki/audit/` is now the official audit layer for major product, infra, model, benchmark, and process changes
- local git hooks are now installed to auto-generate review-gated audit drafts after major commits and to verify the wiki/audit contract before push
- `product_pipeline/calibration/calibration_points.yaml` is currently a validated 10-point calibration, expanded from the older trusted 5-point seed
- the older 5-point calibration is still preserved in `product_pipeline/calibration/calibration_points_5pt_backup.yaml`
- the noisy 16-point calibration remains in `product_pipeline/calibration/calibration_points_16pt.yaml` as a negative example
- seeded calibration guidance now exists in `product_pipeline/calibration/calibration_guidance.json`
- a successful integrated smoke run exists at `output/smoke_test_10pt/`
- `product_pipeline/src/product_pipeline/ball_tracking.py` and `product_pipeline/src/product_pipeline/distance_metrics.py` currently have local working-tree edits, so treat them as active implementation surfaces rather than frozen history
- future integrated runs now persist exact ball checkpoint provenance in `run_manifest.json`; the existing `output/smoke_test_10pt/` manifest predates that update and still requires inference for the exact checkpoint path

## Recent Evidence

The latest smoke run in `output/smoke_test_10pt/run_manifest.json` shows:

- calibration gate passed
- left RMSE `0.2489m`
- right RMSE `0.3417m`
- 33 global player IDs
- optional ball tracking and `game_analytics.json` present
- 2 teams detected

This matters because it confirms the current workspace is not just theory; it already contains a successful integrated run using the newer calibration and the expanded artifact bundle.

## Important Risks

- the repo still has many historical paths that can distract new agents if they do not start in `product_pipeline/`
- the ball program has strong local artifact evidence, but candidate detector experiments should not be treated as promoted just because their evaluation traces exist
- the workspace contains local-only artifacts and untracked data that are useful for context but not stable product interfaces

## Read Next

- [[agent-start-here]]
- [[wiki/audit/index|Audit And Traceability]]
- [[architecture-and-finalized-approach]]
- [[ball-tracker-program]]
- [[local-artifact-index]]

## Source Anchors

- [../product_pipeline/README.md](../product_pipeline/README.md)
- [../product_pipeline/PRODUCT_DECISIONS.md](../product_pipeline/PRODUCT_DECISIONS.md)
- [../product_pipeline/src/product_pipeline/ball_tracking.py](../product_pipeline/src/product_pipeline/ball_tracking.py)
- [../product_pipeline/src/product_pipeline/distance_metrics.py](../product_pipeline/src/product_pipeline/distance_metrics.py)
