# Calibration Audit Workflow

Purpose: rebuild per-camera geometry from old cone/marking videos in one consistent image coordinate space.

Important rule:
- use the same coordinate space for frame extraction, clicking, homography solve, and later runtime projection
- do not click raw/distorted frames and then solve against undistorted frames
- later player projection should use bbox footpoint / bottom-center, not bbox center

## Inputs

Required:
- one world-points CSV with columns:
  - `ConeID,WorldX_m,WorldY_m`
- one clicked-points CSV per camera with columns:
  - `ConeID,WorldX_m,WorldY_m,PixelX,PixelY`

The repo includes a starter subset CSV for the old marking videos:
- `product_pipeline/calibration/markings_audit_subset_world_points.csv`

## 1) Extract a representative click frame

Fisheye candidate path:

```bash
cd /Users/adityanair/Dev/skillytics

python scripts/calibration_audit.py extract-frame \
  --camera cam0 \
  --video /Users/adityanair/Desktop/Footy-videos-Adi/Markings/cam0_2026-01-12_03-11-10.mp4 \
  --camera-calib multi-cam-tracker/Association/calib/left_fisheye_calib.npz \
  --undistort-mode fisheye \
  --fisheye-balance 0.0 \
  --anchor-frame 480 \
  --search-radius 120 \
  --step 10 \
  --out-dir output/calibration_audit/cam0
```

Repeat for `cam1` with the right video + right NPZ.

Outputs include:
- `representative_cam0_raw.png`
- `representative_cam0.png`
- `representative_cam0_manifest.json`

Use `representative_cam0.png` for clicking if you extracted with undistortion enabled.

## 2) Click cone centers manually

```bash
python scripts/calibration_audit.py click \
  --camera cam0 \
  --image output/calibration_audit/cam0/representative_cam0.png \
  --world-points product_pipeline/calibration/markings_audit_subset_world_points.csv \
  --out-csv output/calibration_audit/cam0/clicked_points_cam0.csv
```

Controls:
- left click = select point
- Enter = save current point
- `S` = skip point
- `Q` = abort

The tool prints the coordinate-space contract at startup and always saves original source-image pixel coordinates, even if the display is scaled.

## 3) Re-run homography + audit

```bash
python scripts/calibration_audit.py audit \
  --camera cam0 \
  --world-points product_pipeline/calibration/markings_audit_subset_world_points.csv \
  --clicked-points output/calibration_audit/cam0/clicked_points_cam0.csv \
  --calibration-frame output/calibration_audit/cam0/representative_cam0.png \
  --validation-frame output/calibration_audit/cam0_validation/representative_cam0.png \
  --out-dir output/calibration_audit/cam0
```

Repeat for `cam1`.

Main outputs:
- `calibration_cam0.json`
- `reprojection_audit_cam0.csv`
- `visual_overlay_cam0.png`

## 4) Reading the reprojection table

Columns:
- `ConeID`
- `ActualWorldX`, `ActualWorldY`
- `ProjectedWorldX`, `ProjectedWorldY`
- `ErrorMeters`
- `Inlier/Outlier`

Interpretation:
- low error across the full grid = good geometry
- one or two high-error cones with otherwise stable fit = likely bad click or wrong ConeID assignment
- many high-error cones or one-sided lower-band drift = calibration is not trustworthy

## Candidate-screening thresholds

The `audit` command measures the same clicks used to fit or screen the
candidate. These thresholds reject weak geometry and guide re-clicking; they
are **not** an accuracy-validation or publication gate.

Treat a candidate screen as FAILED when either is true:
- mean reprojection error > `1.0m`
- lower-band mean reprojection error > `1.0m`

Practical guidance:
- `<= 0.5m` mean error: strong
- `0.5m - 1.0m`: usable but inspect overlays carefully
- `> 1.0m`: fail and re-click / verify IDs

## Publication gate

Publishing metre-denominated metrics requires a separate held-out truth set:

- the observations must be independent of the homography solve
- both cameras must supply at least 4 held-out observations
- the visual evidence must be a real image/video artifact that actually decodes
- each camera's mean error must be `<= 1.0m` under the project-owned policy

Only accepted evidence earns `held_out_validated`. A low in-sample mean, median,
p90, or RMSE cannot substitute for that decision. See the
[Calibration Quality Evidence Contract](README.md#calibration-quality-evidence-contract).

## Notes

- `audit` uses RANSAC before exporting the final table.
- The overlay image projects the solved field/grid back onto both:
  - the old calibration frame
  - the validation frame
- If validation videos move the cameras, the overlay is not comparable; this workflow assumes same geometry.
