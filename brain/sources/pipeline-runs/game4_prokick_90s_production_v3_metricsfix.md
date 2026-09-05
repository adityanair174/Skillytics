---
type: source
title: 'Pipeline Run: Game4 Prokick 90s Production V3 Metricsfix'
slug: game4_prokick_90s_production_v3_metricsfix
tags:
- skillytics
- pipeline-run
- game4_prokick_90s_production_v3_metricsfix
- calibration_game4_bridged
- rfdetr-large
- ball-tracking
- game-analytics
run_slug: game4_prokick_90s_production_v3_metricsfix
manifest_source_path: output/game4_prokick_90s_production_v3_metricsfix/run_manifest.json
output_dir: output/game4_prokick_90s_production_v3_metricsfix
created_at_utc: '2026-07-05T13:57:21.764787+00:00'
---

# Executive Summary

`game4_prokick_90s_production_v3_metricsfix` used `calibration_game4_bridged.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.000m` and right RMSE `0.000m`. It produced `26` global player IDs and `20` player metric rows. Game analytics recorded `17` passes, `29` touches, and `0` turnovers.

## Inputs

- `left_video`: `data/test_clips/game4_cam0_53s_to_223s.mp4`
- `right_video`: `data/test_clips/game4_cam1_53s_to_223s.mp4`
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
- ball_model: `None`
- ball_config_path: `n/a`
- ball_weights_path: `n/a`

## Counts And Quality Signals

- aligned_frames: `2700`
- global_player_ids: `26`
- player_metrics_rows: `20`
- teams_detected: `2`
- projection_exact_pct: `56.9%`
- projection_degraded_pct: `32.4%`
- projection_unsupported_pct: `10.6%`

## Analytics

- ball_detected_frames: `2232`
- total_passes: `17`
- successful_passes: `2`
- total_touches: `29`
- turnovers: `0`

## Key Outputs

- [output/game4_prokick_90s_production_v3_metricsfix/run_manifest.json](../../../output/game4_prokick_90s_production_v3_metricsfix/run_manifest.json)
- [output/game4_prokick_90s_production_v3/run_manifest.json](../../../output/game4_prokick_90s_production_v3/run_manifest.json)
- [output/game4_prokick_90s_production_v3/player_metrics.csv](../../../output/game4_prokick_90s_production_v3/player_metrics.csv)
- [output/game4_prokick_90s_production_v3/player_metrics.json](../../../output/game4_prokick_90s_production_v3/player_metrics.json)
- [output/game4_prokick_90s_production_v3/field_map_timeline.json](../../../output/game4_prokick_90s_production_v3/field_map_timeline.json)
- [output/game4_prokick_90s_production_v3/field_map_overlay.mp4](../../../output/game4_prokick_90s_production_v3/field_map_overlay.mp4)
- [output/game4_prokick_90s_production_v3/ball_timeline.json](../../../output/game4_prokick_90s_production_v3/ball_timeline.json)
- [output/game4_prokick_90s_production_v3/game_analytics.json](../../../output/game4_prokick_90s_production_v3/game_analytics.json)

---

## 2026-07-05T13:57:21.764787+00:00 | `output/game4_prokick_90s_production_v3_metricsfix/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.000m`, right `0.000m`, warnings `limited_length_coverage`.
- Counts: `26` global players, `20` metric rows, `17` passes.
