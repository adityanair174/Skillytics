---
type: concept
title: Calibration History
slug: calibration-history
tags:
- skillytics
- brain
- calibration-history
run_count: 25
calibration_count: 6
---

# Current Calibration Landscape

| Calibration | Runs | Best Left RMSE | Best Right RMSE | Warning-Free Runs | Latest Run |
| --- | ---: | ---: | ---: | ---: | --- |
| `calibration_b_fisheye_10pt.yaml` | 2 | 0.273m | 0.151m | 2 | `game4_30s_ball_b_v2` |
| `calibration_game4_bridged.yaml` | 8 | 0.000m | 0.000m | 0 | `game4_prokick_90s_production_v4` |
| `calibration_points.yaml` | 5 | 0.249m | 0.342m | 0 | `10pt` |
| `calibration_qf1_fisheye.yaml` | 1 | 0.000m | 0.000m | 0 | `qf1_calibrated_test` |
| `calibration_undistorted_8pt.yaml` | 7 | 0.313m | 0.141m | 7 | `qf1_20s_test` |
| `shared9_fisheye_candidate_calibration.yaml` | 2 | 1.070m | 1.054m | 0 | `candidate_fisheye_runtime_support_shared9_20260601_011730` |

## `calibration_b_fisheye_10pt.yaml`

- `game4_30s_ball_b_v2` | left `0.273m` | right `0.151m` | warnings `none`
- `game4_b_validation` | left `0.273m` | right `0.151m` | warnings `none`

## `calibration_game4_bridged.yaml`

- `game4_prokick_90s_production_v4` | left `0.000m` | right `0.000m` | warnings `limited_length_coverage`
- `game4_prokick_90s_production_v3` | left `0.000m` | right `0.000m` | warnings `limited_length_coverage`
- `game4_prokick_90s_production_v2` | left `0.000m` | right `0.000m` | warnings `limited_length_coverage`
- `game4_prokick_90s_production` | left `0.000m` | right `0.000m` | warnings `limited_length_coverage`
- `game4_prokick_90s_reid` | left `0.000m` | right `0.000m` | warnings `limited_length_coverage`
- `game4_10s_reid_validation` | left `0.000m` | right `0.000m` | warnings `limited_length_coverage`
- `game4_prokick_90s_bridged_phase2i` | left `0.000m` | right `0.000m` | warnings `limited_length_coverage`
- `game4_calibration_validation` | left `0.000m` | right `0.000m` | warnings `limited_length_coverage`

## `calibration_points.yaml`

- `10pt` | left `0.249m` | right `0.342m` | warnings `limited_width_coverage`
- `smoke_30s_left_only_v2` | left `0.249m` | right `0.342m` | warnings `limited_width_coverage`
- `smoke_30s_left_only` | left `0.249m` | right `0.342m` | warnings `limited_width_coverage`
- `smoke_30s_support_aware` | left `0.249m` | right `0.342m` | warnings `limited_width_coverage`
- `smoke_30s` | left `0.249m` | right `0.342m` | warnings `limited_width_coverage`

## `calibration_qf1_fisheye.yaml`

- `qf1_calibrated_test` | left `0.000m` | right `0.000m` | warnings `limited_length_coverage`

## `calibration_undistorted_8pt.yaml`

- `qf1_20s_test` | left `0.313m` | right `0.141m` | warnings `none`
- `candidate_fisheye_runtime_support_baseline_8pt_20260601_011730` | left `0.313m` | right `0.141m` | warnings `none`
- `candidate_fisheye_runtime_support_baseline_8pt_20260601_011613` | left `0.313m` | right `0.141m` | warnings `none`
- `8pt` | left `0.313m` | right `0.141m` | warnings `none`
- `game4_prokick_90s` | left `0.313m` | right `0.141m` | warnings `none`
- `smoke_30s_fused` | left `0.313m` | right `0.141m` | warnings `none`
- `smoke_30s_undistorted` | left `0.313m` | right `0.141m` | warnings `none`

## `shared9_fisheye_candidate_calibration.yaml`

- `candidate_fisheye_runtime_support_shared9_20260601_011730` | left `1.070m` | right `1.054m` | warnings `rmse_near_gate_threshold`
- `candidate_fisheye_runtime_support_shared9_20260601_011613` | left `1.070m` | right `1.054m` | warnings `rmse_near_gate_threshold`

---

## 2026-07-07T18:48:16.665531+00:00 | calibration-rollup

- Aggregated `25` run manifests into calibration history.
- Unique calibration inputs tracked: `6`.
