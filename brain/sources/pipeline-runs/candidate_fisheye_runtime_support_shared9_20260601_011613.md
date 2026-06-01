---
type: source
title: 'Pipeline Run: Candidate Fisheye Runtime Support Shared9 20260601 011613'
slug: candidate_fisheye_runtime_support_shared9_20260601_011613
tags:
- skillytics
- pipeline-run
- candidate_fisheye_runtime_support_shared9_20260601_011613
- shared9_fisheye_candidate_calibration
- rfdetr-large
run_slug: candidate_fisheye_runtime_support_shared9_20260601_011613
manifest_source_path: output/candidate_fisheye_runtime_support_shared9_20260601_011613/run_manifest.json
output_dir: output/candidate_fisheye_runtime_support_shared9_20260601_011613
created_at_utc: '2026-05-31T19:46:40.031647+00:00'
---

# Executive Summary

`candidate_fisheye_runtime_support_shared9_20260601_011613` used `shared9_fisheye_candidate_calibration.yaml` with `rfdetr-large`. Calibration gate passed at left RMSE `1.070m` and right RMSE `1.054m`. It produced `1` global player IDs and `1` player metric rows.

## Inputs

- `left_video`: `data/test_clips/cam0_30s_smoke.mp4`
- `right_video`: `data/test_clips/cam1_30s_smoke.mp4`
- `calibration_points`: `product_pipeline/calibration/generated_lower_anchor_guides/manual_full_cone_review_pack/shared9_fisheye_candidate_calibration.yaml`
- `field_spec`: `product_pipeline/calibration/field_37_25x27_75.yaml`
- `right_offset_frames`: `0`

## Calibration Summary

- gate_passed: `True`
- left_rmse_m: `1.070`
- right_rmse_m: `1.054`
- matched_point_count: `9`
- x_coverage_ratio: `1.000`
- y_coverage_ratio: `0.750`
- quality_warnings: `rmse_near_gate_threshold`

## Model And Config Summary

- player_model: `rfdetr-large`
- detection_threshold: `0.35`
- fusion_mode: `confidence_weighted`
- ball_model: `not recorded`
- ball_config_path: `not recorded`
- ball_weights_path: `not recorded`

## Counts And Quality Signals

- aligned_frames: `900`
- global_player_ids: `1`
- player_metrics_rows: `1`
- teams_detected: `n/a`
- projection_exact_pct: `13.7%`
- projection_degraded_pct: `23.4%`
- projection_unsupported_pct: `62.9%`

## Analytics

Ball tracking and game analytics were not recorded for this run.

## Key Outputs

- [output/candidate_fisheye_runtime_support_shared9_20260601_011613/run_manifest.json](../../../output/candidate_fisheye_runtime_support_shared9_20260601_011613/run_manifest.json)
- [output/candidate_fisheye_runtime_support_shared9_20260601_011613/player_metrics.csv](../../../output/candidate_fisheye_runtime_support_shared9_20260601_011613/player_metrics.csv)
- [output/candidate_fisheye_runtime_support_shared9_20260601_011613/player_metrics.json](../../../output/candidate_fisheye_runtime_support_shared9_20260601_011613/player_metrics.json)
- [output/candidate_fisheye_runtime_support_shared9_20260601_011613/field_map_timeline.json](../../../output/candidate_fisheye_runtime_support_shared9_20260601_011613/field_map_timeline.json)
- [output/candidate_fisheye_runtime_support_shared9_20260601_011613/field_map_overlay.mp4](../../../output/candidate_fisheye_runtime_support_shared9_20260601_011613/field_map_overlay.mp4)

---

## 2026-05-31T19:46:40.031647+00:00 | `output/candidate_fisheye_runtime_support_shared9_20260601_011613/run_manifest.json`

- Imported manifest into the Skillytics Brain run history.
- Calibration: left `1.070m`, right `1.054m`, warnings `rmse_near_gate_threshold`.
- Counts: `1` global players, `1` metric rows, `n/a` passes.
