---
type: source
title: 'Pipeline Run: Reid Osnet Th030 Smoke 20s Cluster Guard V2'
slug: reid_osnet_th030_smoke_20s_cluster_guard_v2
tags:
- skillytics
- pipeline-run
- reid_osnet_th030_smoke_20s_cluster_guard_v2
- calibration_qf1_fisheye
- rfdetr-large
run_slug: reid_osnet_th030_smoke_20s_cluster_guard_v2
manifest_source_path: output/qf2_reid_holdout_v1/reid_osnet_th030_smoke_20s_cluster_guard_v2/run_manifest.json
output_dir: output/qf2_reid_holdout_v1/reid_osnet_th030_smoke_20s_cluster_guard_v2
created_at_utc: '2026-07-18T21:38:23.484858+00:00'
---

# Executive Summary

`reid_osnet_th030_smoke_20s_cluster_guard_v2` used `calibration_qf1_fisheye.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.000m` and right RMSE `0.000m`. It produced `18` global player IDs and `16` player metric rows.

## Inputs

- `left_video`: `output/qf2_reid_holdout_v1/clips/qf2_cam0_580s_20s.mp4`
- `right_video`: `output/qf2_reid_holdout_v1/clips/qf2_cam1_580s_20s.mp4`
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
- ball_model: `not recorded`
- ball_config_path: `not recorded`
- ball_weights_path: `not recorded`

## Counts And Quality Signals

- aligned_frames: `599`
- global_player_ids: `18`
- player_metrics_rows: `16`
- teams_detected: `n/a`
- projection_exact_pct: `71.9%`
- projection_degraded_pct: `26.2%`
- projection_unsupported_pct: `2.0%`

## Analytics

Ball tracking and game analytics were not recorded for this run.

## Key Outputs

- [output/qf2_reid_holdout_v1/reid_osnet_th030_smoke_20s_cluster_guard_v2/run_manifest.json](../../../output/qf2_reid_holdout_v1/reid_osnet_th030_smoke_20s_cluster_guard_v2/run_manifest.json)
- [output/qf2_reid_holdout_v1/reid_osnet_th030_smoke_20s_cluster_guard_v2/player_metrics.csv](../../../output/qf2_reid_holdout_v1/reid_osnet_th030_smoke_20s_cluster_guard_v2/player_metrics.csv)
- [output/qf2_reid_holdout_v1/reid_osnet_th030_smoke_20s_cluster_guard_v2/player_metrics.json](../../../output/qf2_reid_holdout_v1/reid_osnet_th030_smoke_20s_cluster_guard_v2/player_metrics.json)
- [output/qf2_reid_holdout_v1/reid_osnet_th030_smoke_20s_cluster_guard_v2/field_map_timeline.json](../../../output/qf2_reid_holdout_v1/reid_osnet_th030_smoke_20s_cluster_guard_v2/field_map_timeline.json)
- [output/qf2_reid_holdout_v1/reid_osnet_th030_smoke_20s_cluster_guard_v2/field_map_overlay.mp4](../../../output/qf2_reid_holdout_v1/reid_osnet_th030_smoke_20s_cluster_guard_v2/field_map_overlay.mp4)

---

## 2026-07-18T21:38:23.484858+00:00 | `output/qf2_reid_holdout_v1/reid_osnet_th030_smoke_20s_cluster_guard_v2/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.000m`, right `0.000m`, warnings `limited_length_coverage`.
- Counts: `18` global players, `16` metric rows, `n/a` passes.
