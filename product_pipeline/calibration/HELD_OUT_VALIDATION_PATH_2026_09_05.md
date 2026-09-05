# The path from "withholds everything" to shippable

**Date:** 2026-09-05
**Status:** blocker identified and quantified; requires one field-data collection trip

## The situation in one paragraph

The pipeline runs end to end and is healthy. A fresh 3-second QF-1 run on
2026-09-05 (`output/e2e_verify_3s`) completed cleanly and produced the full
artifact set. It also withheld **all nine** customer-facing metrics — distance,
work rate, speed zones, sustained speed, physical efforts, touches, possession,
passing, movement heatmap — every one citing the same reason code,
`calibration_accuracy_unvalidated`.

`production_readiness` passes three of its four gates:

| Gate | Result |
|---|---|
| `presence` | pass |
| `max_gap` | pass |
| `teleports` | pass |
| `calibration_validated` | **fail** |

Nothing about tracking, detection, identity, or the ball is blocking the
product. One thing is: no calibration in this repo carries held-out validation
evidence.

## Why this is not a code problem

`evaluate_held_out_validation` in
[`calibration_evidence.py`](../src/product_pipeline/calibration_evidence.py) is
working correctly and fails closed by design. Its requirements are all
reasonable: independence from the solve, an explicit human pass decision,
on-disk visual evidence that actually decodes, both cameras represented, at
least `HELD_OUT_MIN_OBSERVATIONS_PER_CAMERA` (4) observations each, physical
plausibility, and mean error within the 1.0 m policy.

QF-1's calibration
([`calibration_qf1_fisheye.yaml`](calibration_qf1_fisheye.yaml)) declares
`held_out_validation.status: unavailable` with the reason "No held-out
current-pose truth exists for this calibration." That is accurate. All 75
clicks in [`qf1_clicks.json`](qf1_clicks.json) were consumed by the solve —
left camera 5 full points + 42 line observations, right camera 6 full points +
39 line observations, every one of them in-sample.

## What the existing data can and cannot support

Measured with [`scripts/calibration_heldout_feasibility.py`](../../scripts/calibration_heldout_feasibility.py),
which mirrors the production point+line DLT and **reproduces the published
`calibration_qf1_cam0.json` homography to 5.7e-11** (run with `--verify`).

### The calibration does generalize

Leave-one-out 2-D position error — refit without a point, then measure it:

| Camera | n | mean | median | p90 | max |
|---|---|---|---|---|---|
| cam0 (left) | 5 | **0.530 m** | 0.408 | 0.744 | 0.750 |
| cam1 (right) | 6 | **0.701 m** | 0.695 | 1.070 | 1.389 |

Both means sit comfortably under the 1.0 m policy. This is genuine evidence
that the geometry is sound — but leave-one-out **cannot be expressed in the
evidence contract**, which requires ≥4 points withheld from a *single* shipped
solve, not 5 separate one-point refits.

### The contract cannot be satisfied today

Best achievable mean error over every k-subset holdout:

| k | cam0 best mean | cam1 best mean |
|---|---|---|
| 1 | 0.375 m | 0.266 m |
| 2 | 0.325 m | 0.396 m |
| 3 | 0.336 m | 0.363 m |
| **4 (required)** | **11.428 m** ✗ | **0.464 m** ✓ |
| 5 | — | 21.277 m ✗ |

cam1 passes. **cam0 collapses**, and the contract requires both.

The collapse is not an accuracy failure — it is under-constraint. Holding out 4
of cam0's 5 full points leaves the solve just 1 point and 3 lines. The same
thing happens to cam1 at k=5 (1 point left, 21.3 m). The pattern is consistent:
**the solve needs at least 2–3 full points remaining to stay stable.**

### The real weakness is spatial spread, not just count

cam0's five points are four on the `L=37.25` goal line plus one at
`(18.625, 0)` — very nearly collinear. Collinear correspondences constrain a
homography poorly, which is why cam0 degrades faster than cam1 (whose six
points span `L=0`, `L=18.625` and `L=37.25`).

## What to do

**Collect more full 2-D correspondences, prioritising the left camera and
spatial spread.**

Target **≥8–10 full points per camera**, so that 4 can be held out while 4–6
still constrain the solve alongside the existing line traces.

| Camera | has | needs (approx) |
|---|---|---|
| cam0 (left) | 5 | **+4 to +5**, and they must break up the `L=37.25` cluster |
| cam1 (right) | 6 | +2 to +4 |

Good candidates are field-interior landmarks with unambiguous, measurable
positions that are *not* on the goal lines already covered: penalty-spot
corners, centre-circle tangent points, penalty-area corners, and the centre
mark. Points in the middle band of the pitch are worth more than more points
along an edge.

Because the cameras are fixed-mount (see `DEC-2026-06-20`), this is a one-time
cost per ground, not per match.

## Then

1. Re-run `scripts/calibration_heldout_feasibility.py` to confirm k=4 passes on
   both cameras.
2. Re-solve the shipped calibration on the training subset only.
3. Author the `held_out_validation` block: `status: available`,
   `independent_of_solve: true`, `decision: pass`, per-camera residual
   summaries, and at least one **decodable** projection image per camera
   (the decode gate is real — a 1-byte `fake.png` is correctly rejected).
4. Re-run the pipeline. `calibration_validated` flips true, and the nine
   withheld metrics become available.

## Known limitation to record, not hide

All clicks come from one session at one frame. Held-out points drawn from the
same session share systematic error — same operator, same frame, same lens
model — so this measures *interpolation quality within one pose*, not
generalization across days or re-mounts. For a fixed-mount camera that is the
operationally relevant question, but the evidence block should say so plainly
rather than implying broader validity.

## Note on an unbuilt tool

There is still no script that *authors* a `held_out_validation` block; the
contract can only judge one. That tool is worth writing once the field data
exists, since its exact shape depends on how the new points are collected.
