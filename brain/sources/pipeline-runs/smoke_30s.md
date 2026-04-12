---
type: source
title: 'Pipeline Run: Smoke 30s'
slug: smoke_30s
tags:
- skillytics
- pipeline-run
- smoke_30s
- calibration_points
- rfdetr-large
- smoke-run
- ball-tracking
- game-analytics
run_slug: smoke_30s
manifest_source_path: evidence/pipeline-runs/smoke_30s/run_manifest.json
output_dir: output/smoke_30s
created_at_utc: '2026-04-06T20:45:24.694910+00:00'
---

# Executive Summary

`smoke_30s` used `calibration_points.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.249m` and right RMSE `0.342m`. It produced `33` global player IDs and `33` player metric rows. Game analytics recorded `51` passes, `57` touches, and `18` turnovers.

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
- ball_model: `rfdetr-base`
- ball_config_path: `product_pipeline/configs/ball_track_v2.hybrid_moderate.json`
- ball_weights_path: `data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth`

## Counts And Quality Signals

- aligned_frames: `900`
- global_player_ids: `33`
- player_metrics_rows: `33`
- teams_detected: `2`
- projection_exact_pct: `n/a`
- projection_degraded_pct: `n/a`
- projection_unsupported_pct: `n/a`

## Analytics

- ball_detected_frames: `445`
- total_passes: `51`
- successful_passes: `33`
- total_touches: `57`
- turnovers: `18`

## Key Outputs

- [evidence/pipeline-runs/smoke_30s/run_manifest.json](../../../evidence/pipeline-runs/smoke_30s/run_manifest.json)
- [output/smoke_30s/run_manifest.json](../../../output/smoke_30s/run_manifest.json)
- [output/smoke_30s/player_metrics.csv](../../../output/smoke_30s/player_metrics.csv)
- [output/smoke_30s/player_metrics.json](../../../output/smoke_30s/player_metrics.json)
- [output/smoke_30s/field_map_timeline.json](../../../output/smoke_30s/field_map_timeline.json)
- [output/smoke_30s/field_map_overlay.mp4](../../../output/smoke_30s/field_map_overlay.mp4)
- [output/smoke_30s/ball_timeline.json](../../../output/smoke_30s/ball_timeline.json)
- [output/smoke_30s/game_analytics.json](../../../output/smoke_30s/game_analytics.json)

---

## 2026-04-06T20:45:24.694910+00:00 | `evidence/pipeline-runs/smoke_30s/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.249m`, right `0.342m`, warnings `limited_width_coverage`.
- Counts: `33` global players, `33` metric rows, `51` passes.
