---
type: concept
title: Model History
slug: model-history
tags:
- skillytics
- brain
- model-history
run_count: 57
player_model_count: 1
ball_model_count: 3
---

# Player Detector History

| Player Model | Runs | Latest Run | Calibration Inputs |
| --- | ---: | --- | --- |
| `rfdetr-large` | 57 | `ce_full_pipeline_qf1_10s_20260725` | `calibration_points.yaml, calibration_undistorted_8pt.yaml, shared9_fisheye_candidate_calibration.yaml, calibration_b_fisheye_10pt.yaml, calibration_game4_bridged.yaml, calibration_qf1_fisheye.yaml` |

# Ball Model History

| Ball Model | Runs | Latest Run | Config Paths |
| --- | ---: | --- | --- |
| `None` | 22 | `qf2_90s_reid_phase2i_ball_teams_v1` | `n/a` |
| `not-recorded` | 22 | `qf2_90s_reid_default_osnet_th020_handoff_v1` | `not-recorded` |
| `rfdetr-base` | 13 | `ce_full_pipeline_qf1_10s_20260725` | `product_pipeline/configs/ball_track_v2.hybrid_moderate.json, product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json, .codex/worktrees/qf2-reid-validation/product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json` |

---

## 2026-07-25T10:05:51.139698+00:00 | model-rollup

- Aggregated `57` run manifests into model history.
- Player models tracked: `1`; ball models tracked: `3`.
