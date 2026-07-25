---
type: source
title: 'Pipeline Run: Qf2 90s Reid Phase2i Ball Teams V1'
slug: qf2_90s_reid_phase2i_ball_teams_v1
tags:
- skillytics
- pipeline-run
- qf2_90s_reid_phase2i_ball_teams_v1
- calibration_qf1_fisheye
- rfdetr-large
- ball-tracking
- game-analytics
run_slug: qf2_90s_reid_phase2i_ball_teams_v1
manifest_source_path: output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/run_manifest.json
output_dir: output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1
created_at_utc: '2026-07-19T10:07:56.714701+00:00'
---

# Executive Summary

`qf2_90s_reid_phase2i_ball_teams_v1` used `calibration_qf1_fisheye.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.000m` and right RMSE `0.000m`. It produced `46` global player IDs and `33` player metric rows. Game analytics recorded `6` passes, `15` touches, and `1` turnovers.

## Inputs

- `left_video`: `output/qf2_reid_holdout_v1/clips/qf2_cam0_780s_90s.mp4`
- `right_video`: `output/qf2_reid_holdout_v1/clips/qf2_cam1_780s_90s.mp4`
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
- ball_model: `None`
- ball_config_path: `n/a`
- ball_weights_path: `n/a`

## Counts And Quality Signals

- aligned_frames: `2700`
- global_player_ids: `46`
- player_metrics_rows: `33`
- teams_detected: `2`
- projection_exact_pct: `76.9%`
- projection_degraded_pct: `23.0%`
- projection_unsupported_pct: `0.1%`

## Analytics

- ball_detected_frames: `1716`
- total_passes: `6`
- successful_passes: `3`
- total_touches: `15`
- turnovers: `1`

## Key Outputs

- [output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/run_manifest.json](../../../output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/run_manifest.json)
- [output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/player_metrics.csv](../../../output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/player_metrics.csv)
- [output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/player_metrics.json](../../../output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/player_metrics.json)
- [output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/field_map_timeline.json](../../../output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/field_map_timeline.json)
- [output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/field_map_overlay.mp4](../../../output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/field_map_overlay.mp4)
- [output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/ball_timeline.json](../../../output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/ball_timeline.json)
- [output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/ball_timeline_display.json](../../../output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/ball_timeline_display.json)
- [output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/game_analytics.json](../../../output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/game_analytics.json)

---

## 2026-07-19T10:07:56.714701+00:00 | `output/qf2_reid_holdout_v1/qf2_90s_reid_phase2i_ball_teams_v1/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.000m`, right `0.000m`, warnings `limited_length_coverage`.
- Counts: `46` global players, `33` metric rows, `6` passes.
