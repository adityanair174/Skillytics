---
title: Calibration
page_type: workflow
status: canonical
updated: 2026-04-05
source_paths:
  - product_pipeline/calibration/README.md
  - product_pipeline/src/product_pipeline/calibrate_field.py
  - product_pipeline/src/product_pipeline/calibration_builder.py
  - product_pipeline/tests/test_calibration.py
  - product_pipeline/tests/test_calibration_gate.py
---

# Calibration

## What It Is

Calibration is the manual field-plane correspondence step that lets the canonical pipeline convert image-space detections into metric field coordinates. Each camera gets its own image-to-field homography.

## Why It Exists

Cross-camera identity and player distance only make sense if both cameras are mapped into the same field coordinate system. Calibration is therefore the bridge between raw detections and metric analytics.

## Main Entrypoints

- Browser workflow: `product_pipeline/web/calibration_tool/index.html`
- Frame extraction helper: `product_pipeline/scripts/extract_calibration_frames.sh`
- Click-payload conversion: `python -m product_pipeline.calibration_builder`
- Calibration solve: `python -m product_pipeline.calibrate_field`

## Inputs

The canonical calibration YAML carries:

- `left_camera.image_points`
- `left_camera.field_points_m`
- `right_camera.image_points`
- `right_camera.field_points_m`
- field dimensions in meters

Minimum requirements:

- at least 4 point pairs per camera
- matching counts of image and field points
- both point arrays shaped as `Nx2`

Recommended production practice:

- 12 to 16 cone correspondences
- spread across near, mid, and far field
- fixed-camera capture from representative frames

## Outputs

- `calibration_points.yaml` from the browser or conversion flow
- optional solved calibration JSON with:
  - `homography_img_to_field`
  - `reprojection_rmse_m`
  - `inliers`

The canonical `run_game` flow uses the calibration solution internally and carries the RMSE summary into `run_manifest.json`.

## Coordinate Convention

- `x_m`: along field length
- `y_m`: along field width
- origin `(0, 0)`: top-left of the field template

## Important Constraints

- Field dimensions in `calibration_points.yaml` must agree with the selected field spec.
- Calibration is a hard gate for the main product pipeline.
- If either camera exceeds the configured RMSE threshold, the run fails before tracking results are exported.
- The browser tool is for point collection; the solver in code is the authoritative validation step.

## Useful Canonical Files

- `product_pipeline/calibration/field_template.yaml`
- `product_pipeline/calibration/field_37_25x27_75.yaml`
- `product_pipeline/calibration/cone_layout.template.yaml`
- `product_pipeline/samples/tiny_calibration_points.yaml`

## Source Anchors

- [../product_pipeline/calibration/README.md](../product_pipeline/calibration/README.md)
- [../product_pipeline/src/product_pipeline/calibrate_field.py](../product_pipeline/src/product_pipeline/calibrate_field.py)
- [../product_pipeline/src/product_pipeline/calibration_builder.py](../product_pipeline/src/product_pipeline/calibration_builder.py)
- [../product_pipeline/tests/test_calibration.py](../product_pipeline/tests/test_calibration.py)
- [../product_pipeline/tests/test_calibration_gate.py](../product_pipeline/tests/test_calibration_gate.py)

