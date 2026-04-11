---
type: concept
title: Calibration
slug: wiki/core/calibration
tags:
- skillytics
- wiki
- core
- workflow
- canonical
wiki_title: Calibration
wiki_page_type: workflow
wiki_status: canonical
wiki_updated: 2026-04-06
wiki_summary: Purpose, current workflow, and practical constraints of field-plane calibration in Skillytics.
wiki_source_paths:
- product_pipeline/calibration/README.md
- product_pipeline/src/product_pipeline/calibrate_field.py
- product_pipeline/src/product_pipeline/calibration_builder.py
- product_pipeline/src/product_pipeline/calibration_guidance.py
- product_pipeline/web/calibration_tool/index.html
- product_pipeline/tests/test_calibration.py
- product_pipeline/tests/test_calibration_gate.py
- product_pipeline/tests/test_calibration_guidance.py
wiki_artifact_paths:
- product_pipeline/calibration/calibration_points.yaml
- product_pipeline/calibration/calibration_points_5pt_backup.yaml
- product_pipeline/calibration/calibration_points_16pt.yaml
- product_pipeline/calibration/calibration_guidance.json
- product_pipeline/calibration/existing_clicks.json
wiki_source_path: wiki/core/calibration.md
---

# Calibration

## What This Page Answers

This page answers why calibration is central to the product, what the current calibration workflow is, and why the repo now prefers guided high-confidence point selection over bigger but noisier click sets.

## Current Truth

Calibration is the bridge between image detections and metric football analytics. Each camera gets its own image-to-field homography, and the rest of the product only makes sense if those homographies are trustworthy.

The current workflow is no longer “click as many cones as possible.” It is a guided minimal-click workflow built around a trusted seed and validation logic.

## Why This Approach Won

The repo learned that wider coverage does not automatically mean better calibration. Ambiguous cone identity, far-field distortion, and noisy manual clicking can degrade the solve even when the point count goes up.

The current philosophy is:

- start from a trusted seed
- project guidance from that seed
- add only visible, high-confidence cones
- prefer 8 to 10 clean points over a noisy 16-point spread

## Current Workflow

1. Extract representative frames for left and right cameras.
2. Load the seed click payload or trusted calibration.
3. Generate guidance with `product_pipeline.calibration_guidance prepare`.
4. Open the browser calibration tool and load images, seed clicks, and guidance JSON.
5. Reclick only the recommended cones that are visible and geometrically sensible.
6. Validate the result with `product_pipeline.calibration_guidance validate`.
7. Use the resulting `calibration_points.yaml` in `run_game`.

## Current Workspace State

The workspace currently contains a strong calibration narrative:

- `calibration_points_5pt_backup.yaml`: older trusted 5-point seed
- `existing_clicks.json`: the trusted seed click payload
- `calibration_points_16pt.yaml`: noisy over-extended set kept as a negative example
- `calibration_guidance.json`: seeded guidance output
- `calibration_points.yaml`: current validated 10-point active calibration

The current active 10-point set keeps the 5 seed cones and adds `C01`, `C05`, `C07`, `C09`, and `C15`.

## Evidence From The Current Workspace

The current active calibration improved the seed solve from:

- left RMSE `0.345m` -> `0.249m`
- right RMSE `0.476m` -> `0.342m`

This is exactly why the wiki treats calibration as an evolving workflow rather than a one-time config file.

## Important Files

- [../../product_pipeline/calibration/README.md](../../product_pipeline/calibration/README.md)
- [../../product_pipeline/src/product_pipeline/calibrate_field.py](../../product_pipeline/src/product_pipeline/calibrate_field.py)
- [../../product_pipeline/src/product_pipeline/calibration_builder.py](../../product_pipeline/src/product_pipeline/calibration_builder.py)
- [../../product_pipeline/src/product_pipeline/calibration_guidance.py](../../product_pipeline/src/product_pipeline/calibration_guidance.py)
- [../../product_pipeline/web/calibration_tool/index.html](../../product_pipeline/web/calibration_tool/index.html)

## Key Constraints

- field dimensions in the calibration points file must match the field spec
- at least four point pairs per camera are required to solve a homography
- the browser tool collects points, but the solver and validator are the authoritative truth
- calibration RMSE is not advisory; it is a product gate

## Read Next

- [[calibration-evolution]]
- [[canonical-two-camera-pipeline]]
- [[outputs-and-data-contract]]
