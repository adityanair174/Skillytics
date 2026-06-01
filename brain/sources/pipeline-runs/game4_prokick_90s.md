---
type: source
title: 'Pipeline Run: Game4 Prokick 90s'
slug: game4_prokick_90s
tags:
- skillytics
- pipeline-run
- game4_prokick_90s
- calibration_undistorted_8pt
- rfdetr-large
- ball-tracking
- game-analytics
run_slug: game4_prokick_90s
manifest_source_path: output/game4_prokick_90s/run_manifest.json
output_dir: output/game4_prokick_90s
created_at_utc: '2026-04-12T20:55:17.194996+00:00'
---

# Executive Summary

`game4_prokick_90s` used `calibration_undistorted_8pt.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.313m` and right RMSE `0.141m`. It produced `59` global player IDs and `34` player metric rows. Game analytics recorded `58` passes, `77` touches, and `2` turnovers.

## Inputs

- `left_video`: `data/test_clips/game4_cam0_53s_to_223s.mp4`
- `right_video`: `data/test_clips/game4_cam1_53s_to_223s.mp4`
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
- ball_model: `rfdetr-base`
- ball_config_path: `product_pipeline/configs/ball_track_v2.hybrid_moderate.json`
- ball_weights_path: `data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth`

## Counts And Quality Signals

- aligned_frames: `2700`
- global_player_ids: `59`
- player_metrics_rows: `34`
- teams_detected: `2`
- projection_exact_pct: `54.6%`
- projection_degraded_pct: `10.7%`
- projection_unsupported_pct: `34.7%`

## Analytics

- ball_detected_frames: `1865`
- total_passes: `58`
- successful_passes: `56`
- total_touches: `77`
- turnovers: `2`

## Key Outputs

- [output/game4_prokick_90s/run_manifest.json](../../../output/game4_prokick_90s/run_manifest.json)
- [output/game4_prokick_90s/player_metrics.csv](../../../output/game4_prokick_90s/player_metrics.csv)
- [output/game4_prokick_90s/player_metrics.json](../../../output/game4_prokick_90s/player_metrics.json)
- [output/game4_prokick_90s/field_map_timeline.json](../../../output/game4_prokick_90s/field_map_timeline.json)
- [output/game4_prokick_90s/field_map_overlay.mp4](../../../output/game4_prokick_90s/field_map_overlay.mp4)
- [output/game4_prokick_90s/ball_timeline.json](../../../output/game4_prokick_90s/ball_timeline.json)
- [output/game4_prokick_90s/game_analytics.json](../../../output/game4_prokick_90s/game_analytics.json)

---

## 2026-04-12T20:55:17.194996+00:00 | `output/game4_prokick_90s/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.313m`, right `0.141m`, warnings `none`.
- Counts: `59` global players, `34` metric rows, `58` passes.
