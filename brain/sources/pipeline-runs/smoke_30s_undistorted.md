---
type: source
title: 'Pipeline Run: Smoke 30s Undistorted'
slug: smoke_30s_undistorted
tags:
- skillytics
- pipeline-run
- smoke_30s_undistorted
- calibration_undistorted_8pt
- rfdetr-large
- smoke-run
- ball-tracking
- game-analytics
run_slug: smoke_30s_undistorted
manifest_source_path: evidence/pipeline-runs/smoke_30s_undistorted/run_manifest.json
output_dir: output/smoke_30s_undistorted
created_at_utc: '2026-04-11T16:56:05.300291+00:00'
---

# Executive Summary

`smoke_30s_undistorted` used `calibration_undistorted_8pt.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.313m` and right RMSE `0.141m`. It produced `30` global player IDs and `23` player metric rows. Game analytics recorded `17` passes, `25` touches, and `4` turnovers.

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
- ball_model: `rfdetr-base`
- ball_config_path: `product_pipeline/configs/ball_track_v2.hybrid_moderate.json`
- ball_weights_path: `data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth`

## Counts And Quality Signals

- aligned_frames: `900`
- global_player_ids: `30`
- player_metrics_rows: `23`
- teams_detected: `2`
- projection_exact_pct: `73.5%`
- projection_degraded_pct: `8.5%`
- projection_unsupported_pct: `18.0%`

## Analytics

- ball_detected_frames: `445`
- total_passes: `17`
- successful_passes: `13`
- total_touches: `25`
- turnovers: `4`

## Key Outputs

- [evidence/pipeline-runs/smoke_30s_undistorted/run_manifest.json](../../../evidence/pipeline-runs/smoke_30s_undistorted/run_manifest.json)
- [output/smoke_30s_undistorted/run_manifest.json](../../../output/smoke_30s_undistorted/run_manifest.json)
- [output/smoke_30s_undistorted/player_metrics.csv](../../../output/smoke_30s_undistorted/player_metrics.csv)
- [output/smoke_30s_undistorted/player_metrics.json](../../../output/smoke_30s_undistorted/player_metrics.json)
- [output/smoke_30s_undistorted/field_map_timeline.json](../../../output/smoke_30s_undistorted/field_map_timeline.json)
- [output/smoke_30s_undistorted/field_map_overlay.mp4](../../../output/smoke_30s_undistorted/field_map_overlay.mp4)
- [output/smoke_30s_undistorted/ball_timeline.json](../../../output/smoke_30s_undistorted/ball_timeline.json)
- [output/smoke_30s_undistorted/game_analytics.json](../../../output/smoke_30s_undistorted/game_analytics.json)

---

## 2026-04-11T16:56:05.300291+00:00 | `evidence/pipeline-runs/smoke_30s_undistorted/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.313m`, right `0.141m`, warnings `none`.
- Counts: `30` global players, `23` metric rows, `17` passes.
