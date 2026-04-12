---
type: source
title: 'Pipeline Run: Smoke 30s Fused'
slug: smoke_30s_fused
tags:
- skillytics
- pipeline-run
- smoke_30s_fused
- calibration_undistorted_8pt
- rfdetr-large
- smoke-run
run_slug: smoke_30s_fused
manifest_source_path: evidence/pipeline-runs/smoke_30s_fused/run_manifest.json
output_dir: output/smoke_30s_fused
created_at_utc: '2026-04-12T06:29:57.009814+00:00'
---

# Executive Summary

`smoke_30s_fused` used `calibration_undistorted_8pt.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.313m` and right RMSE `0.141m`. It produced `30` global player IDs and `25` player metric rows.

## Inputs

- `left_video`: `data/test_clips/cam0_30s_smoke.mp4`
- `right_video`: `data/test_clips/cam1_30s_smoke.mp4`
- `calibration_points`: `product_pipeline/calibration/calibration_undistorted_8pt.yaml`
- `field_spec`: `product_pipeline/calibration/field_37_25x27_75.yaml`
- `right_offset_frames`: `0`

## Calibration Summary

- gate_passed: `True`
- left_rmse_m: `0.313`
- right_rmse_m: `0.141`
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

- aligned_frames: `900`
- global_player_ids: `30`
- player_metrics_rows: `25`
- teams_detected: `2`
- projection_exact_pct: `73.5%`
- projection_degraded_pct: `8.5%`
- projection_unsupported_pct: `18.0%`

## Analytics

Ball tracking and game analytics were not recorded for this run.

## Key Outputs

- [evidence/pipeline-runs/smoke_30s_fused/run_manifest.json](../../../evidence/pipeline-runs/smoke_30s_fused/run_manifest.json)
- [output/smoke_30s_fused/run_manifest.json](../../../output/smoke_30s_fused/run_manifest.json)
- [output/smoke_30s_fused/player_metrics.csv](../../../output/smoke_30s_fused/player_metrics.csv)
- [output/smoke_30s_fused/player_metrics.json](../../../output/smoke_30s_fused/player_metrics.json)
- [output/smoke_30s_fused/field_map_timeline.json](../../../output/smoke_30s_fused/field_map_timeline.json)
- [output/smoke_30s_fused/field_map_overlay.mp4](../../../output/smoke_30s_fused/field_map_overlay.mp4)

---

## 2026-04-12T06:29:57.009814+00:00 | `evidence/pipeline-runs/smoke_30s_fused/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.313m`, right `0.141m`, warnings `none`.
- Counts: `30` global players, `25` metric rows, `n/a` passes.
