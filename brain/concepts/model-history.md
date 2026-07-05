---
type: concept
title: Model History
slug: model-history
tags:
- skillytics
- brain
- model-history
run_count: 24
player_model_count: 1
ball_model_count: 3
---

# Player Detector History

| Player Model | Runs | Latest Run | Calibration Inputs |
| --- | ---: | --- | --- |
| `rfdetr-large` | 24 | `game4_prokick_90s_production_v3` | `calibration_points.yaml, calibration_undistorted_8pt.yaml, shared9_fisheye_candidate_calibration.yaml, calibration_b_fisheye_10pt.yaml, calibration_game4_bridged.yaml, calibration_qf1_fisheye.yaml` |

# Ball Model History

| Ball Model | Runs | Latest Run | Config Paths |
| --- | ---: | --- | --- |
| `None` | 4 | `game4_prokick_90s_production_v3` | `n/a` |
| `not-recorded` | 10 | `game4_10s_reid_validation` | `not-recorded` |
| `rfdetr-base` | 10 | `game4_prokick_90s_bridged_phase2i` | `product_pipeline/configs/ball_track_v2.hybrid_moderate.json, product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json` |

---

## 2026-07-05T13:57:21.764787+00:00 | model-rollup

- Aggregated `24` run manifests into model history.
- Player models tracked: `1`; ball models tracked: `3`.
