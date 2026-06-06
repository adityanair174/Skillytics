---
type: concept
title: Model History
slug: model-history
tags:
- skillytics
- brain
- model-history
run_count: 14
player_model_count: 1
ball_model_count: 2
---

# Player Detector History

| Player Model | Runs | Latest Run | Calibration Inputs |
| --- | ---: | --- | --- |
| `rfdetr-large` | 14 | `game4_b_validation` | `calibration_points.yaml, calibration_undistorted_8pt.yaml, shared9_fisheye_candidate_calibration.yaml, calibration_b_fisheye_10pt.yaml` |

# Ball Model History

| Ball Model | Runs | Latest Run | Config Paths |
| --- | ---: | --- | --- |
| `not-recorded` | 9 | `game4_b_validation` | `not-recorded` |
| `rfdetr-base` | 5 | `game4_prokick_90s` | `product_pipeline/configs/ball_track_v2.hybrid_moderate.json` |

---

## 2026-06-06T17:56:09.152263+00:00 | model-rollup

- Aggregated `14` run manifests into model history.
- Player models tracked: `1`; ball models tracked: `2`.
