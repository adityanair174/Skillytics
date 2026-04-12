---
type: concept
title: Outputs And Data Contract
slug: wiki/core/outputs-and-data-contract
tags:
- skillytics
- wiki
- core
- workflow
- canonical
wiki_title: Outputs And Data Contract
wiki_page_type: workflow
wiki_status: canonical
wiki_updated: 2026-04-12
wiki_summary: Stable meaning of the main artifacts produced by the canonical product run and how manifests feed the repo-local experiment brain.
wiki_source_paths:
- product_pipeline/README.md
- product_pipeline/src/product_pipeline/report_export.py
- product_pipeline/src/product_pipeline/io_models.py
- product_pipeline/src/product_pipeline/run_game.py
- product_pipeline/src/product_pipeline/game_analytics.py
- product_pipeline/tests/test_e2e_smoke.py
- product_pipeline/tests/test_game_analytics.py
- product_pipeline/tests/test_job_worker_contract.py
wiki_artifact_paths:
- product_pipeline/calibration/calibration_points.yaml
wiki_source_path: wiki/core/outputs-and-data-contract.md
---

# Outputs And Data Contract

## What This Page Answers

This page answers which artifacts the canonical run produces, what they mean, and which parts of the manifest are the main quality and lifecycle interface.

## Current Truth

The canonical run is artifact-first. Its main contract is not a Python object in memory; it is the set of exported files plus `run_manifest.json`.

For local human usage, the canonical launcher is now `./scripts/run_skillytics.sh`. It still delegates to `product_pipeline.run_game`, but it standardizes where the output bundle lands and then refreshes the repo brain on success.

## Why This Approach Won

Artifact-first design works for both local debugging and cloud execution:

- local runs can be inspected directly
- worker jobs can upload the same bundle to S3
- downstream tools can reason from a manifest instead of scraping logs

## Main Artifact Bundle

Required outputs:

- `player_metrics.csv`
- `player_metrics.json`
- `global_track_map.csv`
- `global_tracks_timeline.json`
- `field_positions_timeline.json`
- `detections_left_tracks.json`
- `detections_right_tracks.json`
- `global_overlay.mp4`
- `run_manifest.json`

Current canonical runs also produce:

- `field_map_timeline.json`
- `field_map_overlay.mp4`

Optional additive outputs:

- `ball_timeline.json`
- `game_analytics.json`

## Manifest Semantics

`run_manifest.json` is the highest-value summary file. It records:

- inputs and frame offset
- effective settings
- field dimensions
- alignment summary
- counts such as frames, global players, and teams
- calibration quality metrics
- timing breakdown
- hardware info
- output paths
- optional ball and game analytics summaries

When ball tracking is enabled, the `ball_tracking` section now records provenance as well as counts:

- `weights_path`
- `model_name`
- `config_path`
- per-camera and fused detected-frame totals

## Brain Feed Semantics

`run_manifest.json` is also the source record for Skillytics Brain v1. The canonical local launcher now records successful runs into the brain automatically, and the manual `product-brain` workflow still reads tracked manifests from `evidence/pipeline-runs/` first, then falls back to local `output/` manifests when needed. That process turns manifests into:

- one run page per output directory under `brain/sources/pipeline-runs/`
- rollup pages for calibration, model, and benchmark history under `brain/concepts/`
- a searchable experiment-memory layer that stays outside the canonical runtime path

This does not change the run output contract. `wiki/` remains the canonical human-maintained record, the brain is downstream of manifests, and gBrain is only an optional retrieval layer on top.

## Output Surface Split

- root `output/`: canonical local destination for end-to-end product run bundles
- `product_pipeline/output/`: local calibration and projection QA outputs
- `data_output/`: ball-program research and benchmark evidence
- `data/output/`: legacy scratch, not part of the live product contract
- `~/Desktop/Footy-videos-Adi`: externalized bulk archive for raw videos, calibration captures, heavy ball-training subtrees, and archived legacy code

## What To Read First When A Run Looks Wrong

1. `distance_quality`
2. `alignment`
3. `counts`
4. optional `ball_tracking` and `game_analytics_summary`

This order matters because a run can “finish” while still being analytically weak.

## Important Files

- [../../product_pipeline/src/product_pipeline/report_export.py](../../product_pipeline/src/product_pipeline/report_export.py)
- [../../product_pipeline/src/product_pipeline/io_models.py](../../product_pipeline/src/product_pipeline/io_models.py)
- [../../product_pipeline/src/product_pipeline/run_game.py](../../product_pipeline/src/product_pipeline/run_game.py)
- [../../product_pipeline/src/product_pipeline/game_analytics.py](../../product_pipeline/src/product_pipeline/game_analytics.py)

## Key Constraints

- the player metrics schema is partly dynamic and only includes columns that actually exist in the computed rows
- optional ball/game outputs are presence-dependent; do not assume they exist in every run
- the manifest is the main status surface for both humans and the worker/API flow
- the manifest is also the stable import surface for `product-brain`; if its shape changes, the brain writer should be updated deliberately
- exact ball-weight provenance is only guaranteed for runs produced after the 2026-04-06 manifest update
- tests treat this artifact bundle as part of the living product contract

## Read Next

- [[api-and-worker-flow]]
- [[canonical-two-camera-pipeline]]
- [[local-artifact-index]]
