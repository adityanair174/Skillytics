---
type: source
title: 'Pipeline Run: Qf2 90s Reid Default Osnet Th020 Handoff V1'
slug: qf2_90s_reid_default_osnet_th020_handoff_v1
tags:
- skillytics
- pipeline-run
- qf2_90s_reid_default_osnet_th020_handoff_v1
- calibration_qf1_fisheye
- rfdetr-large
run_slug: qf2_90s_reid_default_osnet_th020_handoff_v1
manifest_source_path: output/qf2_reid_holdout_v1/qf2_90s_reid_default_osnet_th020_handoff_v1/run_manifest.json
output_dir: output/qf2_reid_holdout_v1/qf2_90s_reid_default_osnet_th020_handoff_v1
created_at_utc: '2026-07-19T06:10:40.931140+00:00'
---

# Executive Summary

`qf2_90s_reid_default_osnet_th020_handoff_v1` used `calibration_qf1_fisheye.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.000m` and right RMSE `0.000m`. It produced `46` global player IDs and `33` player metric rows.

## Inputs

- `left_video`: `output/qf2_reid_holdout_v1/clips/qf2_cam0_780s_90s.mp4`
- `right_video`: `output/qf2_reid_holdout_v1/clips/qf2_cam1_780s_90s.mp4`
- `calibration_points`: `.codex/worktrees/qf2-reid-validation/product_pipeline/calibration/calibration_qf1_fisheye.yaml`
- `field_spec`: `.codex/worktrees/qf2-reid-validation/product_pipeline/calibration/field_37_25x27_75.yaml`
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
- ball_model: `not recorded`
- ball_config_path: `not recorded`
- ball_weights_path: `not recorded`

## Counts And Quality Signals

- aligned_frames: `2700`
- global_player_ids: `46`
- player_metrics_rows: `33`
- teams_detected: `n/a`
- projection_exact_pct: `76.9%`
- projection_degraded_pct: `23.0%`
- projection_unsupported_pct: `0.1%`

## Analytics

Ball tracking and game analytics were not recorded for this run.

## Key Outputs

- [output/qf2_reid_holdout_v1/qf2_90s_reid_default_osnet_th020_handoff_v1/run_manifest.json](../../../output/qf2_reid_holdout_v1/qf2_90s_reid_default_osnet_th020_handoff_v1/run_manifest.json)
- [output/qf2_reid_holdout_v1/qf2_90s_reid_default_osnet_th020_handoff_v1/player_metrics.csv](../../../output/qf2_reid_holdout_v1/qf2_90s_reid_default_osnet_th020_handoff_v1/player_metrics.csv)
- [output/qf2_reid_holdout_v1/qf2_90s_reid_default_osnet_th020_handoff_v1/player_metrics.json](../../../output/qf2_reid_holdout_v1/qf2_90s_reid_default_osnet_th020_handoff_v1/player_metrics.json)
- [output/qf2_reid_holdout_v1/qf2_90s_reid_default_osnet_th020_handoff_v1/field_map_timeline.json](../../../output/qf2_reid_holdout_v1/qf2_90s_reid_default_osnet_th020_handoff_v1/field_map_timeline.json)
- [output/qf2_reid_holdout_v1/qf2_90s_reid_default_osnet_th020_handoff_v1/field_map_overlay.mp4](../../../output/qf2_reid_holdout_v1/qf2_90s_reid_default_osnet_th020_handoff_v1/field_map_overlay.mp4)

---

## 2026-07-19T06:10:40.931140+00:00 | `output/qf2_reid_holdout_v1/qf2_90s_reid_default_osnet_th020_handoff_v1/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.000m`, right `0.000m`, warnings `limited_length_coverage`.
- Counts: `46` global players, `33` metric rows, `n/a` passes.
