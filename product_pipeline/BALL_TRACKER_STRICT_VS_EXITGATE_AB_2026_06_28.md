# Ball Tracker: strict-no-ball vs exit-gate-only A/B (2026-06-28)

Local A/B on 3 high-res smoke clips (`cam1_0440_0500`, `cam1_0625_0645`, `cam1_0710_0730`),
phase2g detector `checkpoint_best_total.pth`. All three configs share identical detection/tiling
params (4x8, same upscale/score_min); they differ **only** in tracker-side gating. Evaluated with
`evaluate_ball_track_v2_gt` against the same 4K GT labels (`highres_smoke_2026_06_28/gt_labels`).

| micro metric (3 clips, 127 visible-labeled frames) | baseline | strict_no_ball | exit_gate_only |
|---|---|---|---|
| **visible recall** | 0.685 | **0.299** | **0.740** |
| visible hits | 87 | 38 | 94 |
| out-of-frame FP frames (of 10 labeled) | 10 | **0** | 10 |
| occluded FP frames (of 8 labeled) | 8 | 2 | 8 |

Per-clip recall: see `data_output/ball_track_v2_runs/highres_smoke_phase2g_exit_gate_only_2026_06_28/AB_three_way.json`.

## Verdict

1. **strict_no_ball is a regression.** It removes 16 non-visible FP frames but halves recall
   (0.685 → 0.299) — ~3 real ball detections lost per FP suppressed. Do not promote.

2. **The exit gate removes *zero* false positives** (OOF stays 10, occluded stays 8). So the FP
   suppression in the strict bundle comes entirely from `strict_no_ball_gate` + probation +
   post-track-loss broad-search — and those are exactly the gates that crush recall. You cannot
   separate "kill these FPs" from "kill recall" via tracker gating.

3. **Therefore: the out-of-frame FP problem is not solvable by tracker config without tanking
   recall.** If it is worth fixing (magnitude is small: 18 FP frames across 3 clips), the
   appropriate lever is **detector hard negatives** — train the detector not to fire on whatever it
   confuses for the ball while the ball is out of frame. (The miner now defaults to
   `source==detection` so it mines real detector FPs, not coasted predictions.) Note the prior
   detector retrain failed promotion, so diagnose that before another round.

4. **Bonus / unexpected:** `exit_gate_only` *improved* recall (0.685 → 0.740, +5.5 pts) with no FP
   cost. Recall is the known worst gap. This is the most promising signal here and is worth
   validating on a larger clip set independently of the FP work.

## Update: exit-gate replicates at 1080p

Re-ran `exit_gate_only` vs the non-strict 4x8 baseline on the **1080p** versions of the same 3 clips
(vs 1080p-scaled GT). The recall bump is resolution-independent:

| | baseline recall | exit_gate recall | Δ | FP change |
|---|---|---|---|---|
| 4K | 0.685 | 0.740 | **+0.055** | 0 |
| 1080p | 0.677 | 0.732 | **+0.055** | 0 |

Identical +0.055 delta at both resolutions, no FP cost — the exit gate recovers the ball via
reacquisition after it re-enters frame, independent of capture resolution. Per-clip at 1080p it
helps 2 clips (+0.10, +0.09) and slightly hurts 1 (−0.02). Artifact:
`data_output/ball_track_v2_runs/highres_smoke_phase2g_1080p_exit_gate_only_2026_06_28/AB_exitgate_1080p_vs_4k.json`.

## Caveats

3 clips / 127 visible frames is a directional smoke, not a verdict-grade benchmark. The strict
regression is large enough to be unambiguous; the exit-gate recall bump (+5.5 pts) is smaller and
should be confirmed on more clips before acting on it.
