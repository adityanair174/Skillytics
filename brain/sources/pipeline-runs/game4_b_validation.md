---
type: source
title: 'Pipeline Run: Game4 B Validation'
slug: game4_b_validation
tags:
- skillytics
- pipeline-run
- game4_b_validation
- calibration_b_fisheye_10pt
- rfdetr-large
run_slug: game4_b_validation
manifest_source_path: output/game4_prokick_90s/game4_b_validation/run_manifest.json
output_dir: output/game4_prokick_90s/game4_b_validation
created_at_utc: '2026-06-06T17:56:09.152263+00:00'
---

# Executive Summary

`game4_b_validation` used `calibration_b_fisheye_10pt.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.273m` and right RMSE `0.151m`. It produced `20` global player IDs and `17` player metric rows.

## Inputs

- `left_video`: `output/game4_prokick_90s/validation_inputs/game4_cam0_10s.mp4`
- `right_video`: `output/game4_prokick_90s/validation_inputs/game4_cam1_10s.mp4`
- `calibration_points`: `product_pipeline/calibration/calibration_b_fisheye_10pt.yaml`
- `field_spec`: `product_pipeline/calibration/field_37_25x27_75.yaml`
- `right_offset_frames`: `0`

## Calibration Summary

- gate_passed: `True`
- left_rmse_m: `0.273`
- right_rmse_m: `0.151`
- matched_point_count: `8`
- x_coverage_ratio: `1.000`
- y_coverage_ratio: `0.721`
- quality_warnings: `none`

## Model And Config Summary

- player_model: `rfdetr-large`
- detection_threshold: `0.35`
- fusion_mode: `confidence_weighted`
- ball_model: `not recorded`
- ball_config_path: `not recorded`
- ball_weights_path: `not recorded`

## Counts And Quality Signals

- aligned_frames: `300`
- global_player_ids: `20`
- player_metrics_rows: `17`
- teams_detected: `n/a`
- projection_exact_pct: `68.8%`
- projection_degraded_pct: `15.2%`
- projection_unsupported_pct: `16.0%`

## Analytics

Ball tracking and game analytics were not recorded for this run.

## Key Outputs

- [output/game4_prokick_90s/game4_b_validation/run_manifest.json](../../../output/game4_prokick_90s/game4_b_validation/run_manifest.json)
- [output/game4_prokick_90s/game4_b_validation/player_metrics.csv](../../../output/game4_prokick_90s/game4_b_validation/player_metrics.csv)
- [output/game4_prokick_90s/game4_b_validation/player_metrics.json](../../../output/game4_prokick_90s/game4_b_validation/player_metrics.json)
- [output/game4_prokick_90s/game4_b_validation/field_map_timeline.json](../../../output/game4_prokick_90s/game4_b_validation/field_map_timeline.json)
- [output/game4_prokick_90s/game4_b_validation/field_map_overlay.mp4](../../../output/game4_prokick_90s/game4_b_validation/field_map_overlay.mp4)

---

## 2026-06-06T17:56:09.152263+00:00 | `output/game4_prokick_90s/game4_b_validation/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.273m`, right `0.151m`, warnings `none`.
- Counts: `20` global players, `17` metric rows, `n/a` passes.
