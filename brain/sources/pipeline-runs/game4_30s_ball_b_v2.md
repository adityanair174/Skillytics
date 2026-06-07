---
type: source
title: 'Pipeline Run: Game4 30s Ball B V2'
slug: game4_30s_ball_b_v2
tags:
- skillytics
- pipeline-run
- game4_30s_ball_b_v2
- calibration_b_fisheye_10pt
- rfdetr-large
- ball-tracking
- game-analytics
run_slug: game4_30s_ball_b_v2
manifest_source_path: output/game4_30s_ball_b_v2/run_manifest.json
output_dir: output/game4_30s_ball_b_v2
created_at_utc: '2026-06-06T21:22:17.295642+00:00'
---

# Executive Summary

`game4_30s_ball_b_v2` used `calibration_b_fisheye_10pt.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.273m` and right RMSE `0.151m`. It produced `24` global player IDs and `17` player metric rows. Game analytics recorded `10` passes, `21` touches, and `0` turnovers.

## Inputs

- `left_video`: `data/test_clips/game4_30s_cam0.mp4`
- `right_video`: `data/test_clips/game4_30s_cam1.mp4`
- `calibration_points`: `product_pipeline/calibration/calibration_b_fisheye_10pt.yaml`
- `field_spec`: `product_pipeline/calibration/field_37_25x27_75.yaml`
- `right_offset_frames`: `0`

## Calibration Summary

- gate_passed: `True`
- left_rmse_m: `0.273`
- right_rmse_m: `0.151`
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
- global_player_ids: `24`
- player_metrics_rows: `17`
- teams_detected: `n/a`
- projection_exact_pct: `73.0%`
- projection_degraded_pct: `10.6%`
- projection_unsupported_pct: `16.3%`

## Analytics

- ball_detected_frames: `756`
- total_passes: `10`
- successful_passes: `0`
- total_touches: `21`
- turnovers: `0`

## Key Outputs

- [output/game4_30s_ball_b_v2/run_manifest.json](../../../output/game4_30s_ball_b_v2/run_manifest.json)
- [output/game4_30s_ball_b_v2/player_metrics.csv](../../../output/game4_30s_ball_b_v2/player_metrics.csv)
- [output/game4_30s_ball_b_v2/player_metrics.json](../../../output/game4_30s_ball_b_v2/player_metrics.json)
- [output/game4_30s_ball_b_v2/field_map_timeline.json](../../../output/game4_30s_ball_b_v2/field_map_timeline.json)
- [output/game4_30s_ball_b_v2/field_map_overlay.mp4](../../../output/game4_30s_ball_b_v2/field_map_overlay.mp4)
- [output/game4_30s_ball_b_v2/ball_timeline.json](../../../output/game4_30s_ball_b_v2/ball_timeline.json)
- [output/game4_30s_ball_b_v2/game_analytics.json](../../../output/game4_30s_ball_b_v2/game_analytics.json)

---

## 2026-06-06T21:22:17.295642+00:00 | `output/game4_30s_ball_b_v2/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.273m`, right `0.151m`, warnings `none`.
- Counts: `24` global players, `17` metric rows, `10` passes.
