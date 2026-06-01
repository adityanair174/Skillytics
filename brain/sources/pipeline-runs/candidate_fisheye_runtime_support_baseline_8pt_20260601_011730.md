---
type: source
title: 'Pipeline Run: Candidate Fisheye Runtime Support Baseline 8pt 20260601 011730'
slug: candidate_fisheye_runtime_support_baseline_8pt_20260601_011730
tags:
- skillytics
- pipeline-run
- candidate_fisheye_runtime_support_baseline_8pt_20260601_011730
- calibration_undistorted_8pt
- rfdetr-large
run_slug: candidate_fisheye_runtime_support_baseline_8pt_20260601_011730
manifest_source_path: output/candidate_fisheye_runtime_support_baseline_8pt_20260601_011730/run_manifest.json
output_dir: output/candidate_fisheye_runtime_support_baseline_8pt_20260601_011730
created_at_utc: '2026-05-31T19:47:42.755773+00:00'
---

# Executive Summary

`candidate_fisheye_runtime_support_baseline_8pt_20260601_011730` used `calibration_undistorted_8pt.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `0.313m` and right RMSE `0.141m`. It produced `2` global player IDs and `2` player metric rows.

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
- ball_model: `not recorded`
- ball_config_path: `not recorded`
- ball_weights_path: `not recorded`

## Counts And Quality Signals

- aligned_frames: `900`
- global_player_ids: `2`
- player_metrics_rows: `2`
- teams_detected: `n/a`
- projection_exact_pct: `50.8%`
- projection_degraded_pct: `11.4%`
- projection_unsupported_pct: `37.8%`

## Analytics

Ball tracking and game analytics were not recorded for this run.

## Key Outputs

- [output/candidate_fisheye_runtime_support_baseline_8pt_20260601_011730/run_manifest.json](../../../output/candidate_fisheye_runtime_support_baseline_8pt_20260601_011730/run_manifest.json)
- [output/candidate_fisheye_runtime_support_baseline_8pt_20260601_011730/player_metrics.csv](../../../output/candidate_fisheye_runtime_support_baseline_8pt_20260601_011730/player_metrics.csv)
- [output/candidate_fisheye_runtime_support_baseline_8pt_20260601_011730/player_metrics.json](../../../output/candidate_fisheye_runtime_support_baseline_8pt_20260601_011730/player_metrics.json)
- [output/candidate_fisheye_runtime_support_baseline_8pt_20260601_011730/field_map_timeline.json](../../../output/candidate_fisheye_runtime_support_baseline_8pt_20260601_011730/field_map_timeline.json)
- [output/candidate_fisheye_runtime_support_baseline_8pt_20260601_011730/field_map_overlay.mp4](../../../output/candidate_fisheye_runtime_support_baseline_8pt_20260601_011730/field_map_overlay.mp4)

---

## 2026-05-31T19:47:42.755773+00:00 | `output/candidate_fisheye_runtime_support_baseline_8pt_20260601_011730/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `0.313m`, right `0.141m`, warnings `none`.
- Counts: `2` global players, `2` metric rows, `n/a` passes.
