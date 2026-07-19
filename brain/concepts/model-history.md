---
type: concept
title: Model History
slug: model-history
tags:
- skillytics
- brain
- model-history
run_count: 47
player_model_count: 1
ball_model_count: 3
---

# Player Detector History

| Player Model | Runs | Latest Run | Calibration Inputs |
| --- | ---: | --- | --- |
| `rfdetr-large` | 47 | `qf2_90s_reid_osnet_th030_cluster_guard_v1` | `calibration_points.yaml, calibration_undistorted_8pt.yaml, shared9_fisheye_candidate_calibration.yaml, calibration_b_fisheye_10pt.yaml, calibration_game4_bridged.yaml, calibration_qf1_fisheye.yaml` |

# Ball Model History

| Ball Model | Runs | Latest Run | Config Paths |
| --- | ---: | --- | --- |
| `None` | 18 | `game4_90s_ball_minimap_stability_v1` | `n/a` |
| `not-recorded` | 19 | `qf2_90s_reid_osnet_th030_cluster_guard_v1` | `not-recorded` |
| `rfdetr-base` | 10 | `game4_prokick_90s_bridged_phase2i` | `product_pipeline/configs/ball_track_v2.hybrid_moderate.json, product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json` |

---

## 2026-07-18T22:01:43.576215+00:00 | model-rollup

- Aggregated `47` run manifests into model history.
- Player models tracked: `1`; ball models tracked: `3`.
