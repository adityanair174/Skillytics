---
type: concept
title: Model History
slug: model-history
tags:
- skillytics
- brain
- model-history
run_count: 6
player_model_count: 1
ball_model_count: 2
---

# Player Detector History

| Player Model | Runs | Latest Run | Calibration Inputs |
| --- | ---: | --- | --- |
| `rfdetr-large` | 6 | `smoke_30s_fused` | `calibration_points.yaml, calibration_undistorted_8pt.yaml` |

# Ball Model History

| Ball Model | Runs | Latest Run | Config Paths |
| --- | ---: | --- | --- |
| `not-recorded` | 2 | `smoke_30s_fused` | `not-recorded` |
| `rfdetr-base` | 4 | `smoke_30s_undistorted` | `product_pipeline/configs/ball_track_v2.hybrid_moderate.json` |

---

## 2026-04-12T06:29:57.009814+00:00 | model-rollup

- Aggregated `6` run manifests into model history.
- Player models tracked: `1`; ball models tracked: `2`.
