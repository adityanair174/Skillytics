---
type: concept
title: Model History
slug: model-history
tags:
- skillytics
- brain
- model-history
run_count: 18
player_model_count: 1
ball_model_count: 2
---

# Player Detector History

| Player Model | Runs | Latest Run | Calibration Inputs |
| --- | ---: | --- | --- |
| `rfdetr-large` | 18 | `qf1_calibrated_test` | `calibration_points.yaml, calibration_undistorted_8pt.yaml, shared9_fisheye_candidate_calibration.yaml, calibration_b_fisheye_10pt.yaml, calibration_game4_bridged.yaml, calibration_qf1_fisheye.yaml` |

# Ball Model History

| Ball Model | Runs | Latest Run | Config Paths |
| --- | ---: | --- | --- |
| `not-recorded` | 9 | `game4_b_validation` | `not-recorded` |
| `rfdetr-base` | 9 | `qf1_calibrated_test` | `product_pipeline/configs/ball_track_v2.hybrid_moderate.json` |

---

## 2026-06-14T15:41:27.408901+00:00 | model-rollup

- Aggregated `18` run manifests into model history.
- Player models tracked: `1`; ball models tracked: `2`.
