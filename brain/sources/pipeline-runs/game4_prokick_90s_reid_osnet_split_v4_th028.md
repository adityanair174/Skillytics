---
type: source
title: 'Pipeline Run: Game4 Prokick 90s Reid Osnet Split V4 Th028'
slug: game4_prokick_90s_reid_osnet_split_v4_th028
tags:
- skillytics
- pipeline-run
- game4_prokick_90s_reid_osnet_split_v4_th028
- calibration_game4_bridged
- rfdetr-large
- ball-tracking
- game-analytics
run_slug: game4_prokick_90s_reid_osnet_split_v4_th028
manifest_source_path: output/game4_prokick_90s_reid_osnet_split_v4_th028/run_manifest.json
output_dir: output/game4_prokick_90s_reid_osnet_split_v4_th028
created_at_utc: '2026-07-12T18:35:31.258964+00:00'
---

# Executive Summary

`game4_prokick_90s_reid_osnet_split_v4_th028` used `calibration_game4_bridged.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.000m` and right RMSE `0.000m`. It produced `28` global player IDs and `21` player metric rows. Game analytics recorded `13` passes, `25` touches, and `0` turnovers.

## Inputs

- `left_video`: `data/test_clips/game4_cam0_53s_to_223s.mp4`
- `right_video`: `data/test_clips/game4_cam1_53s_to_223s.mp4`
- `calibration_points`: `.codex/worktrees/global-reid-v2/product_pipeline/calibration/calibration_game4_bridged.yaml`
- `field_spec`: `.codex/worktrees/global-reid-v2/product_pipeline/calibration/field_37_25x27_75.yaml`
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
- global_player_ids: `28`
- player_metrics_rows: `21`
- teams_detected: `n/a`
- projection_exact_pct: `56.9%`
- projection_degraded_pct: `32.4%`
- projection_unsupported_pct: `10.6%`

## Analytics

- ball_detected_frames: `2232`
- total_passes: `13`
- successful_passes: `0`
- total_touches: `25`
- turnovers: `0`

## Key Outputs

- [output/game4_prokick_90s_reid_osnet_split_v4_th028/run_manifest.json](../../../output/game4_prokick_90s_reid_osnet_split_v4_th028/run_manifest.json)
- [output/game4_prokick_90s_reid_osnet_split_v4_th028/player_metrics.csv](../../../output/game4_prokick_90s_reid_osnet_split_v4_th028/player_metrics.csv)
- [output/game4_prokick_90s_reid_osnet_split_v4_th028/player_metrics.json](../../../output/game4_prokick_90s_reid_osnet_split_v4_th028/player_metrics.json)
- [output/game4_prokick_90s_reid_osnet_split_v4_th028/field_map_timeline.json](../../../output/game4_prokick_90s_reid_osnet_split_v4_th028/field_map_timeline.json)
- [output/game4_prokick_90s_reid_osnet_split_v4_th028/field_map_overlay.mp4](../../../output/game4_prokick_90s_reid_osnet_split_v4_th028/field_map_overlay.mp4)
- [output/game4_prokick_90s_reid_osnet_split_v4_th028/ball_timeline.json](../../../output/game4_prokick_90s_reid_osnet_split_v4_th028/ball_timeline.json)
- [output/game4_prokick_90s_reid_osnet_split_v4_th028/game_analytics.json](../../../output/game4_prokick_90s_reid_osnet_split_v4_th028/game_analytics.json)

---

## 2026-07-12T18:35:31.258964+00:00 | `output/game4_prokick_90s_reid_osnet_split_v4_th028/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.000m`, right `0.000m`, warnings `limited_length_coverage`.
- Counts: `28` global players, `21` metric rows, `13` passes.
