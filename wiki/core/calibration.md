---
title: Calibration
page_type: workflow
status: canonical
updated: 2026-07-26
summary: Purpose, current workflow, and practical constraints of field-plane calibration in Skillytics.
source_paths:
  - product_pipeline/calibration/README.md
  - product_pipeline/src/product_pipeline/calibrate_field.py
  - product_pipeline/src/product_pipeline/calibration_builder.py
  - product_pipeline/src/product_pipeline/calibration_guidance.py
  - product_pipeline/src/product_pipeline/metric_projection.py
  - scripts/solve_qf1_calibration.py
  - product_pipeline/web/calibration_tool/index.html
  - product_pipeline/tests/test_calibration.py
  - product_pipeline/tests/test_calibration_gate.py
  - product_pipeline/tests/test_calibration_guidance.py
artifact_paths:
  - product_pipeline/calibration/calibration_undistorted_8pt.yaml
  - product_pipeline/calibration/calibration_points.yaml
  - product_pipeline/calibration/calibration_points_5pt_backup.yaml
  - product_pipeline/calibration/calibration_points_16pt.yaml
  - product_pipeline/calibration/calibration_guidance.json
  - product_pipeline/calibration/existing_clicks.json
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
- prefer an undistorted clean 8-point solve over larger noisy point spreads

That does not mean lower-band truth is solved. The current repo now distinguishes:

- a good solve fit
- a promotable full-field calibration

Promotion requires lower-band audit truth, not just a cleaner RMSE.

## Current Workflow

1. Extract representative frames for left and right cameras.
2. Load the seed click payload or trusted calibration.
3. Generate guidance with `product_pipeline.calibration_guidance prepare`.
4. Open the browser calibration tool and load images, seed clicks, and guidance JSON.
5. Reclick only the recommended cones that are visible and geometrically sensible.
6. Validate the result with `product_pipeline.calibration_guidance validate`.
7. Use the resulting `calibration_undistorted_8pt.yaml` in `run_game`.

## Current Workspace State

The workspace currently contains a strong calibration narrative:

- `calibration_points_5pt_backup.yaml`: older trusted 5-point seed
- `existing_clicks.json`: the trusted seed click payload
- `calibration_points_16pt.yaml`: noisy over-extended set kept as a negative example
- `calibration_guidance.json`: seeded guidance output
- `calibration_points.yaml`: older validated 10-point comparison baseline
- `calibration_undistorted_8pt.yaml`: current live runtime calibration for fused field-map runs

The current active path uses undistortion plus a tighter 8-point markings solve. The older 10-point set remains useful comparison evidence, but it is no longer the live default.

Per-game point-and-line solves such as QF1 may use synthetic bridge
correspondences to serialize an already solved homography. They now also
preserve every genuine manual line click as `support_image_points` in the same
fisheye-undistorted coordinate space. Runtime projection support uses that
observed coverage as the complete trust hull, while the homography still uses
only the declared `image_points`/`field_points_m` pairs. A non-empty support set
must contain at least three finite, non-collinear `[x, y]` points; invalid sets
fail fast instead of silently falling back to the exact anchors. This prevents
a bridged calibration from appearing less supported merely because its line
constraints were omitted from the runtime quality reference.

## Evidence From The Current Workspace

The current active calibration story is no longer just about lowering one aggregate RMSE number. The undistorted 8-point path materially improved the right-camera solve and widened usable field-map coverage compared with the older 10-point baseline.

This is exactly why the wiki treats calibration as an evolving workflow rather than a one-time config file.

## Important Files

- [../../product_pipeline/calibration/README.md](../../product_pipeline/calibration/README.md)
- [../../product_pipeline/src/product_pipeline/calibrate_field.py](../../product_pipeline/src/product_pipeline/calibrate_field.py)
- [../../product_pipeline/src/product_pipeline/calibration_builder.py](../../product_pipeline/src/product_pipeline/calibration_builder.py)
- [../../product_pipeline/src/product_pipeline/calibration_guidance.py](../../product_pipeline/src/product_pipeline/calibration_guidance.py)
- [../../product_pipeline/src/product_pipeline/metric_projection.py](../../product_pipeline/src/product_pipeline/metric_projection.py)
- [../../scripts/solve_qf1_calibration.py](../../scripts/solve_qf1_calibration.py)
- [../../product_pipeline/web/calibration_tool/index.html](../../product_pipeline/web/calibration_tool/index.html)

## Key Constraints

- field dimensions in the calibration points file must match the field spec
- at least four point pairs per camera are required to solve a homography
- the browser tool collects points, but the solver and validator are the authoritative truth
- calibration RMSE is not advisory; it is a product gate
- the live undistorted calibration path must be audited in undistorted runtime space, not raw image space
- lower-band truth is mandatory for claiming full-field minimap trust

## Lower-Band Truth

The current calibration truth bottleneck is the lower field, especially the lower corners and the weaker camera.

The repo now carries a canonical lower-band truth pack:

- [../../product_pipeline/calibration/lower_band_truth_pack.template.yaml](../../product_pipeline/calibration/lower_band_truth_pack.template.yaml)
- [../../product_pipeline/calibration/lower_band_truth_pack_layout.yaml](../../product_pipeline/calibration/lower_band_truth_pack_layout.yaml)

This pack exists to answer a different question from the sparse solve workflow:

- sparse solve workflow: what is the cleanest calibration we can solve from trusted anchors?
- lower-band truth workflow: does the chosen calibration still map the bottom of the field correctly?

The lower-band truth pack should include:

- lower left: `C10`
- lower center-left: `C11`
- lower center: `C12`
- lower center-right: `C13`
- lower right: `C14`

Plus upper and mid checks:

- `C01`
- `C03`
- `C05`
- `C06`
- `C08`
- `C09`
- `C15`
- `C16`

The audit rule is strict:

- at least `2` far-lower-band markers are mandatory for promotion
- `4+` are preferred so median lower-band error and signed bias are meaningful
- a candidate that wins on solve RMSE but fails lower-band truth is not promotable

## Read Next

- [[calibration-evolution]]
- [[canonical-two-camera-pipeline]]
- [[outputs-and-data-contract]]
