# Skillytics minimap/projection debugging runbook

When to use
- Minimap projection drift/bias/curvature
- Implausible distance metrics after calibration change
- 8pt vs 10pt or baseline-vs-candidate calibration decisions

Critical first check
- Confirm coordinate-space contract before any conclusion:
  - raw_image_space
  - undistorted_runtime_space

Triage commands
```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.calibration_debug \
  --left-video /abs/path/cam0.mp4 \
  --right-video /abs/path/cam1.mp4 \
  --frame-index 300 \
  --calibration-points /abs/path/calibration_points.yaml \
  --field-spec /abs/path/field_37_25x27_75.yaml \
  --out-dir /tmp/skillytics_calibration_debug \
  --detection-mode mock
```

Projection audit commands
```bash
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.projection_audit \
  --left-image /abs/path/cam0_frame.png \
  --right-image /abs/path/cam1_frame.png \
  --calibration-points /abs/path/calibration.yaml \
  --field-spec /Users/adityanair/Dev/skillytics/product_pipeline/calibration/field_37_25x27_75.yaml \
  --projection-mode raw_image_space \
  --out-dir /abs/path/output/projection_audit
```

Verification
- Inspect reprojection overlays and field projection image
- Check projection_audit.json (median, p90, signed bias)
- Do not promote calibration without both numeric + visual proof

Common mistakes
- Wrong projection mode for the calibration under test
- Comparing different clips/windows for A/B
- Blaming detector/tracker when geometry is the root cause
