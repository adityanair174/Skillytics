---
type: concept
title: Calibration History
slug: calibration-history
tags:
- skillytics
- brain
- calibration-history
run_count: 6
calibration_count: 2
---

# Current Calibration Landscape

| Calibration | Runs | Best Left RMSE | Best Right RMSE | Warning-Free Runs | Latest Run |
| --- | ---: | ---: | ---: | ---: | --- |
| `calibration_points.yaml` | 4 | 0.249m | 0.342m | 0 | `smoke_30s_left_only_v2` |
| `calibration_undistorted_8pt.yaml` | 2 | 0.313m | 0.141m | 2 | `smoke_30s_fused` |

## `calibration_points.yaml`

- `smoke_30s_left_only_v2` | left `0.249m` | right `0.342m` | warnings `limited_width_coverage`
- `smoke_30s_left_only` | left `0.249m` | right `0.342m` | warnings `limited_width_coverage`
- `smoke_30s_support_aware` | left `0.249m` | right `0.342m` | warnings `limited_width_coverage`
- `smoke_30s` | left `0.249m` | right `0.342m` | warnings `limited_width_coverage`

## `calibration_undistorted_8pt.yaml`

- `smoke_30s_fused` | left `0.313m` | right `0.141m` | warnings `none`
- `smoke_30s_undistorted` | left `0.313m` | right `0.141m` | warnings `none`

---

## 2026-04-12T06:29:57.009814+00:00 | calibration-rollup

- Aggregated `6` run manifests into calibration history.
- Unique calibration inputs tracked: `2`.
