---
type: source
title: 'Pipeline Run: Game4 10s Reid Validation'
slug: game4_10s_reid_validation
tags:
- skillytics
- pipeline-run
- game4_10s_reid_validation
- calibration_game4_bridged
- rfdetr-large
run_slug: game4_10s_reid_validation
manifest_source_path: output/game4_10s_reid_validation/run_manifest.json
output_dir: output/game4_10s_reid_validation
created_at_utc: '2026-07-04T20:19:49.822927+00:00'
---

# Executive Summary

`game4_10s_reid_validation` used `calibration_game4_bridged.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.000m` and right RMSE `0.000m`. It produced `19` global player IDs and `16` player metric rows.

## Inputs

- `left_video`: `data/test_clips/game4_cam0_10s.mp4`
- `right_video`: `data/test_clips/game4_cam1_10s.mp4`
- `calibration_points`: `product_pipeline/calibration/calibration_game4_bridged.yaml`
- `field_spec`: `product_pipeline/calibration/field_37_25x27_75.yaml`
- `right_offset_frames`: `0`

## Calibration Summary

- gate_passed: `True`
- left_rmse_m: `0.000`
- right_rmse_m: `0.000`
- matched_point_count: `8`
- x_coverage_ratio: `0.725`
- y_coverage_ratio: `0.613`
- quality_warnings: `limited_length_coverage`

## Model And Config Summary

- player_model: `rfdetr-large`
- detection_threshold: `0.35`
- fusion_mode: `confidence_weighted`
- ball_model: `not recorded`
- ball_config_path: `not recorded`
- ball_weights_path: `not recorded`

## Counts And Quality Signals

- aligned_frames: `300`
- global_player_ids: `19`
- player_metrics_rows: `16`
- teams_detected: `n/a`
- projection_exact_pct: `73.9%`
- projection_degraded_pct: `20.6%`
- projection_unsupported_pct: `5.5%`

## Analytics

Ball tracking and game analytics were not recorded for this run.

## Key Outputs

- [output/game4_10s_reid_validation/run_manifest.json](../../../output/game4_10s_reid_validation/run_manifest.json)
- [output/game4_10s_reid_validation/player_metrics.csv](../../../output/game4_10s_reid_validation/player_metrics.csv)
- [output/game4_10s_reid_validation/player_metrics.json](../../../output/game4_10s_reid_validation/player_metrics.json)
- [output/game4_10s_reid_validation/field_map_timeline.json](../../../output/game4_10s_reid_validation/field_map_timeline.json)
- [output/game4_10s_reid_validation/field_map_overlay.mp4](../../../output/game4_10s_reid_validation/field_map_overlay.mp4)

---

## 2026-07-04T20:19:49.822927+00:00 | `output/game4_10s_reid_validation/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.000m`, right `0.000m`, warnings `limited_length_coverage`.
- Counts: `19` global players, `16` metric rows, `n/a` passes.
