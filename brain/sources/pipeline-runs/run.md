---
type: source
title: 'Pipeline Run: Run'
slug: run
tags:
- skillytics
- pipeline-run
- run
- calibration_qf1_fisheye
- rfdetr-large
- ball-tracking
- game-analytics
run_slug: run
manifest_source_path: output/ce_full_pipeline_qf1_3s_20260725/run/run_manifest.json
output_dir: output/ce_full_pipeline_qf1_3s_20260725/run
created_at_utc: '2026-07-25T09:45:50.768706+00:00'
---

# Executive Summary

`run` used `calibration_qf1_fisheye.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.000m` and right RMSE `0.000m`. It produced `18` global player IDs and `12` player metric rows. Game analytics recorded `0` passes, `0` touches, and `0` turnovers.

## Inputs

- `left_video`: `output/ce_full_pipeline_qf1_3s_20260725/inputs/left_3s.mp4`
- `right_video`: `output/ce_full_pipeline_qf1_3s_20260725/inputs/right_3s.mp4`
- `calibration_points`: `product_pipeline/calibration/calibration_qf1_fisheye.yaml`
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
- ball_model: `rfdetr-base`
- ball_config_path: `product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json`
- ball_weights_path: `models/ball-rfdetr-base-phase2i.pth`

## Counts And Quality Signals

- aligned_frames: `90`
- global_player_ids: `18`
- player_metrics_rows: `12`
- teams_detected: `2`
- projection_exact_pct: `60.3%`
- projection_degraded_pct: `33.5%`
- projection_unsupported_pct: `6.3%`

## Analytics

- ball_detected_frames: `38`
- total_passes: `0`
- successful_passes: `0`
- total_touches: `0`
- turnovers: `0`

## Key Outputs

- [output/ce_full_pipeline_qf1_3s_20260725/run/run_manifest.json](../../../output/ce_full_pipeline_qf1_3s_20260725/run/run_manifest.json)
- [output/ce_full_pipeline_qf1_3s_20260725/run/player_metrics.csv](../../../output/ce_full_pipeline_qf1_3s_20260725/run/player_metrics.csv)
- [output/ce_full_pipeline_qf1_3s_20260725/run/player_metrics.json](../../../output/ce_full_pipeline_qf1_3s_20260725/run/player_metrics.json)
- [output/ce_full_pipeline_qf1_3s_20260725/run/field_map_timeline.json](../../../output/ce_full_pipeline_qf1_3s_20260725/run/field_map_timeline.json)
- [output/ce_full_pipeline_qf1_3s_20260725/run/field_map_overlay.mp4](../../../output/ce_full_pipeline_qf1_3s_20260725/run/field_map_overlay.mp4)
- [output/ce_full_pipeline_qf1_3s_20260725/run/ball_timeline.json](../../../output/ce_full_pipeline_qf1_3s_20260725/run/ball_timeline.json)
- [output/ce_full_pipeline_qf1_3s_20260725/run/ball_timeline_display.json](../../../output/ce_full_pipeline_qf1_3s_20260725/run/ball_timeline_display.json)
- [output/ce_full_pipeline_qf1_3s_20260725/run/game_analytics.json](../../../output/ce_full_pipeline_qf1_3s_20260725/run/game_analytics.json)

---

## 2026-07-25T09:45:50.768706+00:00 | `output/ce_full_pipeline_qf1_3s_20260725/run/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.000m`, right `0.000m`, warnings `limited_length_coverage`.
- Counts: `18` global players, `12` metric rows, `0` passes.
