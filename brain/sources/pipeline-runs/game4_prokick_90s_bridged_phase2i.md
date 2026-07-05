---
type: source
title: 'Pipeline Run: Game4 Prokick 90s Bridged Phase2i'
slug: game4_prokick_90s_bridged_phase2i
tags:
- skillytics
- pipeline-run
- game4_prokick_90s_bridged_phase2i
- calibration_game4_bridged
- rfdetr-large
- ball-tracking
- game-analytics
run_slug: game4_prokick_90s_bridged_phase2i
manifest_source_path: output/game4_prokick_90s_bridged_phase2i/run_manifest.json
output_dir: output/game4_prokick_90s_bridged_phase2i
created_at_utc: '2026-07-04T13:31:01.102035+00:00'
---

# Executive Summary

`game4_prokick_90s_bridged_phase2i` used `calibration_game4_bridged.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.000m` and right RMSE `0.000m`. It produced `58` global player IDs and `29` player metric rows. Game analytics recorded `12` passes, `25` touches, and `6` turnovers.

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
- ball_model: `rfdetr-base`
- ball_config_path: `product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json`
- ball_weights_path: `data/finetune/cam1_open_ground_v1/trained_artifacts/phase2i_v1/runs/phase2i-output/checkpoint_best_total.pth`

## Counts And Quality Signals

- aligned_frames: `2700`
- global_player_ids: `58`
- player_metrics_rows: `29`
- teams_detected: `2`
- projection_exact_pct: `56.9%`
- projection_degraded_pct: `32.4%`
- projection_unsupported_pct: `10.6%`

## Analytics

- ball_detected_frames: `2232`
- total_passes: `12`
- successful_passes: `3`
- total_touches: `25`
- turnovers: `6`

## Key Outputs

- [output/game4_prokick_90s_bridged_phase2i/run_manifest.json](../../../output/game4_prokick_90s_bridged_phase2i/run_manifest.json)
- [output/game4_prokick_90s_bridged_phase2i/player_metrics.csv](../../../output/game4_prokick_90s_bridged_phase2i/player_metrics.csv)
- [output/game4_prokick_90s_bridged_phase2i/player_metrics.json](../../../output/game4_prokick_90s_bridged_phase2i/player_metrics.json)
- [output/game4_prokick_90s_bridged_phase2i/field_map_timeline.json](../../../output/game4_prokick_90s_bridged_phase2i/field_map_timeline.json)
- [output/game4_prokick_90s_bridged_phase2i/field_map_overlay.mp4](../../../output/game4_prokick_90s_bridged_phase2i/field_map_overlay.mp4)
- [output/game4_prokick_90s_bridged_phase2i/ball_timeline.json](../../../output/game4_prokick_90s_bridged_phase2i/ball_timeline.json)
- [output/game4_prokick_90s_bridged_phase2i/game_analytics.json](../../../output/game4_prokick_90s_bridged_phase2i/game_analytics.json)

---

## 2026-07-04T13:31:01.102035+00:00 | `output/game4_prokick_90s_bridged_phase2i/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.000m`, right `0.000m`, warnings `limited_length_coverage`.
- Counts: `58` global players, `29` metric rows, `12` passes.
