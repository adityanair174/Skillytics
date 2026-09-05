---
title: Current State
page_type: overview
status: mixed
updated: 2026-07-26
summary: Snapshot of the current Skillytics project state, notable workspace signals, and the repo-local experiment brain workflow.
source_paths:
  - product_pipeline/README.md
  - product_pipeline/PRODUCT_DECISIONS.md
  - product_pipeline/src/product_pipeline/ball_tracking.py
  - product_pipeline/src/product_pipeline/associate_global_reid.py
  - product_pipeline/src/product_pipeline/distance_metrics.py
  - scripts/validate_pipeline_health.sh
  - ruff.toml
  - docs/agent-playbooks/global-reid-v2-2026-07-12.md
  - brain/decisions/ADR-0007-validated-opt-in-reid-recipe.md
  - wiki/audit/index.md
artifact_paths:
  - product_pipeline/calibration/calibration_points.yaml
  - product_pipeline/calibration/calibration_points_5pt_backup.yaml
  - product_pipeline/calibration/calibration_guidance.json
  - evidence/benchmarks/reid-osnet-default-promotion-2026-07-19.json
aliases:
  - Project State
---

# Current State

## What This Page Answers

This page answers one question: what is true about the project and this workspace right now, before you dive into deeper docs.

## Current Truth

Skillytics is currently centered on a canonical two-camera football analytics pipeline in `product_pipeline/`. The product path is batch-oriented, uses RF-DETR plus ByteTrack per camera, resolves global player identity in shared field coordinates, and exports JSON, CSV, and overlay artifacts. Optional ball tracking, seeded team identification, and game analytics now live inside the same canonical run when the right inputs are provided.

## Active Defaults

- human-facing local launcher: `./scripts/run_skillytics.sh`
- system-of-record engine: `python -m product_pipeline.run_game`
- detection model default: `rfdetr-large`
- tracking stack: ByteTrack
- calibration hard fail threshold: `0.5m` RMSE
- ball-tracker baseline: frozen `hybrid_moderate`
- promoted ball-search preset: five-frame acquisition burst, then one idle
  global sweep every five frames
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
- `brain/` is now the canonical decision-memory layer plus generated run memory, all stored as repo Markdown and readable directly in Obsidian
- `evidence/pipeline-runs/` is now the tracked manifest seed surface for the canonical smoke and validation runs
- root `output/` is now the canonical local destination for end-to-end product runs launched through `./scripts/run_skillytics.sh`
- `product_pipeline/output/` remains the local calibration/projection QA surface for now
- `data_output/` remains the local research and benchmark surface for the ball program
- large raw videos, calibration captures, merged ball-training datasets, and archived legacy code have been externalized to `~/Desktop/Footy-videos-Adi`
- local git hooks are now installed to auto-generate review-gated audit drafts after major commits and to verify the wiki/audit contract before push
- `./scripts/validate_pipeline_health.sh` is the canonical repository gate: it runs
  the scoped Ruff lint/format contract, all `product_pipeline/tests`, launcher
  dry-run resolution, and patch-whitespace validation
- the tiny left/right MP4 fixtures are tracked repository assets, so the complete
  product-pipeline suite and wiki audit are hermetic on a clean checkout
- `product_pipeline/calibration/calibration_undistorted_8pt.yaml` is currently the live runtime calibration for the fused field-map path
- `product_pipeline/calibration/calibration_points.yaml` remains the older validated 10-point baseline for comparison and fallback
- the older 5-point calibration is still preserved in `product_pipeline/calibration/calibration_points_5pt_backup.yaml`
- the noisy 16-point calibration remains in `product_pipeline/calibration/calibration_points_16pt.yaml` as a negative example
- seeded calibration guidance now exists in `product_pipeline/calibration/calibration_guidance.json`
- `product_pipeline/calibration/run_newpose_lower_band_audit.py` reconstructs
  and gates the newer-pose lower-band candidate; its current pass is explicitly
  in-sample and still requires a held-out truth pack before promotion
- the core engine still does not call the brain directly, but the canonical local launcher now runs `product-brain record-run` and `product-brain import-gbrain --embed-stale` automatically after successful local runs
- when the local git hooks are installed, post-commit and post-merge also trigger a best-effort `sync-memory` refresh so `brain/` and gBrain stay closer to repo reality between runs
- the current run-memory seed set is the six tracked manifests under `evidence/pipeline-runs/`, including `smoke_30s_fused`
- `run_game` keeps geometry as its overall identity default. When the opt-in ReID mode is selected, its validated default recipe is OSNet de-crossing at `0.20` plus guarded overlap-handoff refinement. Every proposed cluster union rechecks simultaneous cross-camera members at the normal 2.5 m field gate and rejects sustained 15-frame disagreement tails even when the overall median passes; the relaxed 9 m ceiling remains restricted to verified goal-zone links. The recipe passes the identity gate on labeled Game4 and candidate-blind high-confidence provisional QF2 GT; a third fully labeled game is still required before ReID can replace geometry globally.
- seeded team identification is now part of the product surface when `team_seeds` are supplied, with separate analytics labels, weak neutral render labels, holdout accuracy, goalkeeper/non-player handling, and seed/holdout goal-zone warnings
- the product minimap render now uses a polished render style with per-identity gap bridging, production-readiness metrics, and a separate debug overlay for projection trust review; player trails expire by aligned video-frame age, so intermittent observations cannot fabricate a line across a long identity gap
- successful integrated smoke runs exist under `output/smoke_30s*/`
- the paired benchmark and hard-mining helper scripts now auto-resolve externalized assets from `~/Desktop/Footy-videos-Adi` when the old in-repo trees are absent
- `product_pipeline/src/product_pipeline/field_map_export.py`, `product_pipeline/src/product_pipeline/ball_tracking.py`, and `product_pipeline/src/product_pipeline/brain_writer.py` are active implementation surfaces in this workspace, so re-read them before assuming older docs match code
- integrated runs now persist exact ball checkpoint provenance in `run_manifest.json`, which is also the source record for brain run pages
- ReID runs now fail before output creation when the pinned OSNet checkpoint is
  absent or has the wrong SHA-256; the ignored local alias is
  `models/osnet-ibn-x1-0-msmt17.pth`
- point-and-line calibrations may preserve their manually observed line-click
  coverage as `support_image_points`; this changes the projection trust hull,
  not the homography correspondences
- a fresh synchronized 30-frame QF1 run exercised both detectors, per-camera
  tracking, metric projection, identity fusion, team assignment, ball fusion,
  player metrics, post-game gating, 17 analytics PNGs, CSV/JSON outputs, and
  four rendered videos; short evidence is correctly withheld from
  production-ready report claims
- gBrain is now the intended query surface for repo memory because it indexes `brain/`, while `brain/decisions/` is the canonical source of truth for major decisions
- gBrain embeddings read `OPENAI_API_KEY` from `~/.config/skillytics/gbrain.env` or repo-local `.env.gbrain.local`; the MCP server itself does not require the key just to run

## Recent Evidence

The latest tracked fused smoke run in `evidence/pipeline-runs/smoke_30s_fused/run_manifest.json` shows:

- calibration gate passed
- left RMSE `0.3132m`
- right RMSE `0.1412m`
- 30 global player IDs
- 25 player metric rows
- field-map fusion mode `dual_camera_confidence_weighted`
- optional ball tracking and `game_analytics.json` present
- 2 teams detected

This matters because it confirms the current workspace is not just theory; it already contains successful integrated runs, a stronger undistorted calibration path, a validated fused field map, and enough tracked manifest evidence to seed the v1 experiment brain deterministically.

## Important Risks

- repository engineering gates passing does not mean a match is pilot-ready; the
  latest Game4 90-second evidence still fails the production presence/max-gap
  gates and exceeds the 2% per-camera projection-clamp target
- the repo still has many historical paths that can distract new agents if they do not start in `product_pipeline/`
- the ball program has strong local artifact evidence, but candidate detector experiments should not be treated as promoted just because their evaluation traces exist
- the workspace contains local-only artifacts and untracked data that are useful for context but not stable product interfaces
- the brain is memory-backed and auto-refreshed, not self-improving; automated promotion, regression alerts, and retraining decisions still need a separate telemetry layer
- wiki remains valuable as backup and explainer context, but it should not outrank a canonical decision page in `brain/decisions/`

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
