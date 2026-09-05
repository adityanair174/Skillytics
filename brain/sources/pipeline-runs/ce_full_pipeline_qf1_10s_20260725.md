---
type: source
title: 'Pipeline Run: Ce Full Pipeline Qf1 10s 20260725'
slug: ce_full_pipeline_qf1_10s_20260725
tags:
- skillytics
- pipeline-run
- ce_full_pipeline_qf1_10s_20260725
- calibration_qf1_fisheye
- rfdetr-large
- ball-tracking
- game-analytics
run_slug: ce_full_pipeline_qf1_10s_20260725
manifest_source_path: output/ce_full_pipeline_qf1_10s_20260725/run_manifest.json
output_dir: output/ce_full_pipeline_qf1_10s_20260725
created_at_utc: '2026-07-25T10:05:51.139698+00:00'
---

# Executive Summary

`ce_full_pipeline_qf1_10s_20260725` used `calibration_qf1_fisheye.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.000m` and right RMSE `0.000m`. It produced `16` global player IDs and `13` player metric rows. Game analytics recorded `0` passes, `1` touches, and `0` turnovers.

## Inputs

- `left_video`: `data/test_clips/qf1_cam0_10s.mp4`
- `right_video`: `data/test_clips/qf1_cam1_10s.mp4`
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

- aligned_frames: `299`
- global_player_ids: `16`
- player_metrics_rows: `13`
- teams_detected: `2`
- projection_exact_pct: `67.3%`
- projection_degraded_pct: `26.0%`
- projection_unsupported_pct: `6.7%`

## Analytics

- ball_detected_frames: `145`
- total_passes: `0`
- successful_passes: `0`
- total_touches: `1`
- turnovers: `0`

## Key Outputs

- [output/ce_full_pipeline_qf1_10s_20260725/run_manifest.json](../../../output/ce_full_pipeline_qf1_10s_20260725/run_manifest.json)
- [output/ce_full_pipeline_qf1_10s_20260725/player_metrics.csv](../../../output/ce_full_pipeline_qf1_10s_20260725/player_metrics.csv)
- [output/ce_full_pipeline_qf1_10s_20260725/player_metrics.json](../../../output/ce_full_pipeline_qf1_10s_20260725/player_metrics.json)
- [output/ce_full_pipeline_qf1_10s_20260725/field_map_timeline.json](../../../output/ce_full_pipeline_qf1_10s_20260725/field_map_timeline.json)
- [output/ce_full_pipeline_qf1_10s_20260725/field_map_overlay.mp4](../../../output/ce_full_pipeline_qf1_10s_20260725/field_map_overlay.mp4)
- [output/ce_full_pipeline_qf1_10s_20260725/ball_timeline.json](../../../output/ce_full_pipeline_qf1_10s_20260725/ball_timeline.json)
- [output/ce_full_pipeline_qf1_10s_20260725/ball_timeline_display.json](../../../output/ce_full_pipeline_qf1_10s_20260725/ball_timeline_display.json)
- [output/ce_full_pipeline_qf1_10s_20260725/game_analytics.json](../../../output/ce_full_pipeline_qf1_10s_20260725/game_analytics.json)

---

## 2026-07-25T10:05:51.139698+00:00 | `output/ce_full_pipeline_qf1_10s_20260725/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.000m`, right `0.000m`, warnings `limited_length_coverage`.
- Counts: `16` global players, `13` metric rows, `0` passes.
