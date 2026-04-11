---
type: concept
title: Current State
slug: wiki/current-state
tags:
- skillytics
- wiki
- overview
- mixed
wiki_title: Current State
wiki_page_type: overview
wiki_status: mixed
wiki_updated: 2026-04-12
wiki_summary: Snapshot of the current Skillytics project state, notable workspace signals, and the repo-local experiment brain workflow.
wiki_source_paths:
- product_pipeline/README.md
- product_pipeline/PRODUCT_DECISIONS.md
- product_pipeline/src/product_pipeline/ball_tracking.py
- product_pipeline/src/product_pipeline/distance_metrics.py
- wiki/audit/index.md
wiki_artifact_paths:
- product_pipeline/calibration/calibration_points.yaml
- product_pipeline/calibration/calibration_points_5pt_backup.yaml
- product_pipeline/calibration/calibration_guidance.json
wiki_aliases:
- Project State
wiki_source_path: wiki/current-state.md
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
- add a repo-local experiment brain that records run history without coupling Bun or gBrain into the canonical pipeline

## Live Workspace Signals

These are current workspace facts, not timeless product rules:

- the repo root is now the official Obsidian vault, with `.obsidian/` configured to use `wiki/templates/` and `wiki/audit/daily/`
- `wiki/audit/` is now the official audit layer for major product, infra, model, benchmark, and process changes
- `brain/` is now the generated experiment-memory layer built from `run_manifest.json` files and a fixed mirror of selected wiki pages
- local git hooks are now installed to auto-generate review-gated audit drafts after major commits and to verify the wiki/audit contract before push
- `product_pipeline/calibration/calibration_points.yaml` is currently a validated 10-point calibration, expanded from the older trusted 5-point seed
- the older 5-point calibration is still preserved in `product_pipeline/calibration/calibration_points_5pt_backup.yaml`
- the noisy 16-point calibration remains in `product_pipeline/calibration/calibration_points_16pt.yaml` as a negative example
- seeded calibration guidance now exists in `product_pipeline/calibration/calibration_guidance.json`
- repo-local brain refresh happens manually through `product-brain bootstrap` or `product-brain record-run --manifest ...`; the core pipeline does not call it directly in v1
- the current run-memory seed set is the five checked-in smoke manifests under `output/`, including `smoke_30s_undistorted`
- successful integrated smoke runs exist under `output/smoke_30s*/`
- `product_pipeline/src/product_pipeline/ball_tracking.py` and `product_pipeline/src/product_pipeline/distance_metrics.py` currently have local working-tree edits, so treat them as active implementation surfaces rather than frozen history
- integrated runs now persist exact ball checkpoint provenance in `run_manifest.json`, which is also the source record for brain run pages

## Recent Evidence

The latest checked-in undistorted smoke run in `output/smoke_30s_undistorted/run_manifest.json` shows:

- calibration gate passed
- left RMSE `0.3132m`
- right RMSE `0.1412m`
- 30 global player IDs
- 23 player metric rows
- optional ball tracking and `game_analytics.json` present
- 2 teams detected

This matters because it confirms the current workspace is not just theory; it already contains successful integrated runs, a stronger undistorted calibration candidate, and enough checked-in manifest evidence to seed the v1 experiment brain immediately.

## Important Risks

- the repo still has many historical paths that can distract new agents if they do not start in `product_pipeline/`
- the ball program has strong local artifact evidence, but candidate detector experiments should not be treated as promoted just because their evaluation traces exist
- the workspace contains local-only artifacts and untracked data that are useful for context but not stable product interfaces
- the brain is memory-backed, not self-improving; automated promotion, regression alerts, and retraining decisions still need a separate telemetry layer

## Read Next

- [[agent-start-here]]
- [[wiki/audit/index|Audit And Traceability]]
- [[architecture-and-finalized-approach]]
- [[ball-tracker-program]]
- [[local-artifact-index]]
- [[outputs-and-data-contract]]

## Source Anchors

- [../product_pipeline/README.md](../product_pipeline/README.md)
- [../product_pipeline/PRODUCT_DECISIONS.md](../product_pipeline/PRODUCT_DECISIONS.md)
- [../product_pipeline/src/product_pipeline/ball_tracking.py](../product_pipeline/src/product_pipeline/ball_tracking.py)
- [../product_pipeline/src/product_pipeline/distance_metrics.py](../product_pipeline/src/product_pipeline/distance_metrics.py)
