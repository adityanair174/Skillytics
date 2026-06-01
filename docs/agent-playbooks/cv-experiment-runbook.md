# Skillytics CV experiment runbook

When to use
- Controlled trials of the two-camera pipeline
- Ball-tracker baseline/sweep/benchmark comparisons
- Baseline vs candidate calibration/projection experiments

Core workflow
1. Define hypothesis and acceptance criteria
2. Validate all input paths and coordinate-space assumptions
3. Run a small smoke test first
4. Run full experiment
5. Collect artifacts and compare like-for-like
6. Write decision summary (pass/fail + why)

Canonical commands
```bash
cd /Users/adityanair/Dev/skillytics
./scripts/run_skillytics.sh
./scripts/run_skillytics.sh --dry-run

python -m product_pipeline.run_game \
  --left-video /abs/path/left.mp4 \
  --right-video /abs/path/right.mp4 \
  --calibration-points /abs/path/calibration_points.yaml \
  --field-spec /abs/path/field_spec.yaml \
  --output-dir /abs/path/output/run_x
```

Ball tracker commands
```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline
./scripts/run_ball_track_v2_hybrid_moderate.sh \
  --input-video /abs/path/cam_clip.mp4 \
  --weights /abs/path/checkpoint_best_ema.pth \
  --output-dir /abs/path/output/ball_v2

./scripts/run_ball_track_v2_sweep.sh \
  --input-video /abs/path/cam_clip.mp4 \
  --weights /abs/path/checkpoint_best_ema.pth \
  --output-dir /abs/path/output/ball_v2_sweep
```

Expected artifacts
- run_manifest.json
- player_metrics.csv/json
- field_map_timeline.json, global_tracks_timeline.json
- field_map_overlay.mp4, global_overlay.mp4
- benchmark reports for tracker runs

Rules
- Never overwrite prior runs unintentionally
- Keep clip/settings constant for A/B comparisons
- Always pair metrics with visual evidence
