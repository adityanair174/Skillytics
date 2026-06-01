---
type: concept
title: Model History
slug: model-history
tags:
- skillytics
- brain
- model-history
run_count: 13
player_model_count: 1
ball_model_count: 2
---

# Player Detector History

| Player Model | Runs | Latest Run | Calibration Inputs |
| --- | ---: | --- | --- |
| `rfdetr-large` | 13 | `candidate_fisheye_runtime_support_shared9_20260601_011730` | `calibration_points.yaml, calibration_undistorted_8pt.yaml, shared9_fisheye_candidate_calibration.yaml` |

# Ball Model History

| Ball Model | Runs | Latest Run | Config Paths |
| --- | ---: | --- | --- |
| `not-recorded` | 8 | `candidate_fisheye_runtime_support_shared9_20260601_011730` | `not-recorded` |
| `rfdetr-base` | 5 | `game4_prokick_90s` | `product_pipeline/configs/ball_track_v2.hybrid_moderate.json` |

---

## 2026-05-31T19:47:54.947652+00:00 | model-rollup

- Aggregated `13` run manifests into model history.
- Player models tracked: `1`; ball models tracked: `2`.
