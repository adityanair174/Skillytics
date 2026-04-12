---
type: source
title: 'Pipeline Run: Smoke 30s Support Aware'
slug: smoke_30s_support_aware
tags:
- skillytics
- pipeline-run
- smoke_30s_support_aware
- calibration_points
- rfdetr-large
- smoke-run
run_slug: smoke_30s_support_aware
manifest_source_path: evidence/pipeline-runs/smoke_30s_support_aware/run_manifest.json
output_dir: output/smoke_30s_support_aware
created_at_utc: '2026-04-07T10:57:56.401869+00:00'
---

# Executive Summary

`smoke_30s_support_aware` used `calibration_points.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.249m` and right RMSE `0.342m`. It produced `33` global player IDs and `15` player metric rows.

## Inputs

- `left_video`: `data/test_clips/cam0_30s_smoke.mp4`
- `right_video`: `data/test_clips/cam1_30s_smoke.mp4`
- `calibration_points`: `product_pipeline/calibration/calibration_points.yaml`
- `field_spec`: `product_pipeline/calibration/field_37_25x27_75.yaml`
- `right_offset_frames`: `0`

## Calibration Summary

- gate_passed: `True`
- left_rmse_m: `0.249`
- right_rmse_m: `0.342`
- matched_point_count: `10`
- x_coverage_ratio: `1.000`
- y_coverage_ratio: `0.500`
- quality_warnings: `limited_width_coverage`

## Model And Config Summary

- player_model: `rfdetr-large`
- detection_threshold: `0.35`
- fusion_mode: `confidence_weighted`
- ball_model: `not recorded`
- ball_config_path: `not recorded`
- ball_weights_path: `not recorded`

## Counts And Quality Signals

- aligned_frames: `900`
- global_player_ids: `33`
- player_metrics_rows: `15`
- teams_detected: `2`
- projection_exact_pct: `35.7%`
- projection_degraded_pct: `24.8%`
- projection_unsupported_pct: `39.6%`

## Analytics

Ball tracking and game analytics were not recorded for this run.

## Key Outputs

- [evidence/pipeline-runs/smoke_30s_support_aware/run_manifest.json](../../../evidence/pipeline-runs/smoke_30s_support_aware/run_manifest.json)
- [output/smoke_30s_support_aware/run_manifest.json](../../../output/smoke_30s_support_aware/run_manifest.json)
- [output/smoke_30s_support_aware/player_metrics.csv](../../../output/smoke_30s_support_aware/player_metrics.csv)
- [output/smoke_30s_support_aware/player_metrics.json](../../../output/smoke_30s_support_aware/player_metrics.json)
- [output/smoke_30s_support_aware/field_map_timeline.json](../../../output/smoke_30s_support_aware/field_map_timeline.json)
- [output/smoke_30s_support_aware/field_map_overlay.mp4](../../../output/smoke_30s_support_aware/field_map_overlay.mp4)

---

## 2026-04-07T10:57:56.401869+00:00 | `evidence/pipeline-runs/smoke_30s_support_aware/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.249m`, right `0.342m`, warnings `limited_width_coverage`.
- Counts: `33` global players, `15` metric rows, `n/a` passes.
