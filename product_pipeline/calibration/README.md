# Calibration Guide

The canonical pipeline requires manual field-plane calibration for both cameras.

## Inputs

Provide a calibration YAML with:
- image points per camera (`image_points`)
- corresponding field points in meters (`field_points_m`)
- field dimensions in meters (`field.length_m`, `field.width_m`)

Minimum: 4 point pairs per camera.

For production with fixed cameras, use 12-16 cone correspondences spread across near/mid/far field.

## Canonical Venue Templates

- `calibration/field_37_25x27_75.yaml`
- `calibration/cone_layout.template.yaml`

## Recommended Workflow (Cam0 Left, Cam1 Right)

1. Extract one representative frame from each camera:

```bash
./scripts/extract_calibration_frames.sh \
  --left-video /abs/path/cam0.mp4 \
  --right-video /abs/path/cam1.mp4 \
  --frame-index 300 \
  --out-dir /tmp/skillytics_calibration_frames
```

2. Open the browser calibration tool:

```bash
python3 -m http.server 5174 --directory /Users/adityanair/Dev/skillytics/product_pipeline/web/calibration_tool
```

Then open `http://localhost:5174` and:
- load left/right extracted images
- load cone layout YAML with measured `x_m`, `y_m`
- click cone IDs on both camera views
- export `calibration_points.yaml`

### Guided Minimal-Click Workflow

When the raw images make cone identity ambiguous, start from a trusted seed click payload and generate guidance first.

Prepare guidance JSON and optional annotated guide images:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.calibration_guidance prepare \
  --left-image /Users/adityanair/Dev/skillytics/product_pipeline/calibration/cam0_marking_frame.png \
  --right-image /Users/adityanair/Dev/skillytics/product_pipeline/calibration/cam1_marking_frame.png \
  --out-json /tmp/calibration_guidance.json \
  --left-guide-image /tmp/cam0_guide.png \
  --right-guide-image /tmp/cam1_guide.png
```

Defaults for this helper:
- cone layout: `calibration/cone_layout.template.yaml`
- field spec: `calibration/field_37_25x27_75.yaml`
- trusted seed clicks: `calibration/existing_clicks.json`

Then in the browser tool:
- load the cone layout YAML
- load the seed click payload
- load the guidance JSON
- load the left/right images
- use `Next Target` to jump only through recommended missing cones

The tool now:
- keeps the same cone selected until both cameras are clicked
- overlays predicted positions from the seed calibration
- warns when a click is far from the predicted position
- blocks export on suspicious clicks unless you explicitly enable the override checkbox

Validate a candidate click payload before trusting it:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.calibration_guidance validate \
  --guidance-json /tmp/calibration_guidance.json \
  --candidate-click-points /abs/path/calibration_click_points.json
```

This reports:
- matched cone IDs
- suspicious cones
- outlier distances from the seed prediction
- whether the expanded set improves, keeps, or degrades the provisional solve

Practical recommendation:
- start from the trusted 5-point seed
- add only recommended visible cones
- prefer 8-10 high-confidence points over a noisy 16-point set
- treat far-sideline cones as non-targets unless guidance explicitly marks them usable

3. Optional CLI conversion from click payload to canonical YAML:

```bash
python -m product_pipeline.calibration_builder \
  --cone-layout /abs/path/cone_layout.yaml \
  --click-points /abs/path/calibration_click_points.json \
  --out /abs/path/calibration_points.yaml
```

## Solve Calibration

```bash
./scripts/calibrate_from_points.sh \
  --calibration-points /abs/path/calibration_points.yaml \
  --field-spec /abs/path/field_template.yaml \
  --out /abs/path/output/calibration_solution.json
```

## Coordinate Convention

Field coordinates use meters:
- `x`: along field length (`0` to `length_m`)
- `y`: along field width (`0` to `width_m`)
- origin `(0,0)` is top-left of field
