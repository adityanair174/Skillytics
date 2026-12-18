# Per-window camera pose (2026-12-12)

**Question.** A camera mount creeps during a game. The pose check projects the whole game with one pose
(the window closest to all others) and withholds the held-out evidence when the pose spreads more than
0.25 m (p90) over the game. On the 10 Oct practice `cam0` spread 0.24 m in 33 minutes; QF-2's `cam1`
spread 0.35 m and failed. Does projecting each frame with the pose measured around its own time
(`product_pipeline.pose_schedule`) follow the creep, and is "consecutive windows within 0.25 m" a safe
rule for keeping the evidence?

**Answer.** Yes. Against static cones left on the pitch, a pose per window keeps every
camera within 0.10 m (worst p90) over the whole 33-minute practice, also half-way between windows,
where one pose per game reaches 0.25-0.33 m and the calibration as given 0.34-0.58 m. The camera
moves at most 0.10-0.17 m between consecutive windows on the creeping cameras seen so far, so the
step rule passes QF-2, which one pose per game fails. Switched off, nothing changes.

## What was run

All from the `feature/per-window-pose` worktree with the `.vision` venv:

```bash
DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTHONPATH=product_pipeline/src \
  python evidence/benchmarks/per-window-pose-2026-12-12/run_validation.py cones leave_one qf2_runs
```

`qf2_runs` only compares three `run_game` reruns of QF-2 from the AWS finish bundle
(`output/aws_pilot/finish_qf2/bundle`, saved detections and ball tracks), made with the same inputs and
finish settings (`calibration_qf_era_heldout.yaml`, QF-era fisheye intrinsics, `--team-seeds auto
--identity-mode reid --period-breaks auto --right-offset-frames -1 --videos none`):

| Run | Code | Per-window pose |
|---|---|---|
| `qf2_base` | PR #74 (`feature/night-reference`, 39532a9) | not built |
| `qf2_off` | this branch | off (ground default) |
| `qf2_on` | this branch | `--per-window-pose on` |

Outputs are in `output/per_window_pose_2026_12_12/` (not in git); `qf2_runs.sh` there made them.

## Checks

### A. Static cones, 10 Oct practice (`cones`)

Both cameras `corrected` against Marking-3 (`cam0` 0.03 -> 0.44 m, spread 0.24 m, largest step
0.10 m; `cam1` up to 0.28 m, spread 0.19 m, step 0.08 m), 17 windows each. Cones were found every
60 s (33-34 times per camera, about 24 cones each time). Players kicked a few cones and collected
them near the end, so at each time only cones that agree with the cones' own consensus camera motion
(RANSAC homography over the cones, 1.5 px) count, for every method alike; one `cam0` time with fewer
than 8 such cones is left out. Error: p90 over the cones, median / worst over the practice.

| | as given | one pose per game | pose per window |
|---|---|---|---|
| `cam0` at windows | 0.27 / 0.49 m | 0.15 / 0.26 m | **0.03 / 0.08 m** |
| `cam0` between windows | 0.30 / 0.58 m | 0.15 / 0.33 m | **0.04 / 0.10 m** |
| `cam1` at windows | 0.06 / 0.32 m | 0.09 / 0.22 m | **0.02 / 0.10 m** |
| `cam1` between windows | 0.09 / 0.34 m | 0.11 / 0.25 m | **0.04 / 0.09 m** |

![static cones](cones_oct10_error_over_time.png)

One pose per game is worst at the start and end of the session (it is the middle window's pose); this
practice passes today's one-pose rule (spread 0.24 m) yet leaves cones 0.26-0.33 m off there.
Before the consensus filter, the trackable cones of the first ~25 minutes sat 0.05-0.5 px from where
the per-window pose puts them; the large errors were all cones that had been moved.

### B. Leave one window out (`leave_one`)

Each interior window's pose predicted from its two neighbours alone (a 4-minute gap: twice the
schedule's), against the pose the gate measured there; p90 metres at the reference support points.

| | per window, predicted: median / worst | one pose: median / worst | largest step |
|---|---|---|---|
| 10 Oct `cam0` | 0.020 / 0.073 m | 0.120 / 0.230 m | 0.101 m |
| 10 Oct `cam1` | 0.029 / 0.057 m | 0.084 / 0.164 m | 0.081 m |
| QF-2 `cam1` (corrected, fails one pose) | 0.066 / 0.126 m | 0.176 / 0.346 m | 0.168 m |
| QF-2 `cam0` (unchanged, not scheduled) | 0.022 / 0.050 m | 0.048 / 0.058 m | 0.064 m |

QF-1's cameras are both `unchanged` (never scheduled); their window-to-window steps, 0.09 / 0.14 m at
most, are measurement noise on the QF-era footage.

### C. QF-2 whole match (`qf2_runs`)

| | `qf2_off` (switch off) | `qf2_on` (`--per-window-pose on`) |
|---|---|---|
| Pose check | failed: `cam1` spread 0.35 m > 0.25 m | passed: `cam1` steps <= 0.17 m |
| `cam1` projected with | the given calibration | a pose per window |
| Calibration | `in_sample_only` | `held_out_validated` |
| Distance, heatmap, work rate | withheld (calibration) | directional (player continuity) |
| Run time (pose check) | 569 s (36 s) | 569 s (36 s) |

Left-camera positions are identical. Right-camera positions move 0.07 m median, 0.20 m p90, most in
the first 8 minutes (0.15 m median, 0.38 m p90), when the gate had `cam1` 0.4-0.57 m off the
reference; 0.03-0.04 m median after minute 12. Identity and team assignments differ downstream,
because they pair the cameras by field position.

**Switched off, nothing changes.** `qf2_off` and `qf2_base` (PR #74 code) give byte-identical
detections, ball tracks, ball timeline, field positions, player metrics and game analytics;
`post_game_report.json` differs only in its run name, match label and creation time (the output folder
and clock). One of the 595,372 right-camera points moves more than 1 m: a detection at the horizon
(y = 198 px), `unsupported` in both runs, which projects thousands of metres off the pitch either way.

### Tests

`product_pipeline/tests/test_pose_schedule.py` (12): a camera creeping 0.06 degrees a window fails one
pose per game and passes per window, which puts every frame, also half-way between windows, within
0.05 m; a knock between windows fails; rotation interpolation and the base window; the ground switch;
projection per frame for players and the ball; `run_game --per-window-pose on` vs the ground's off.

## Files

- `run_validation.py`: the three checks.
- `summary.json`: every number above, per time sample for the cones.
- `cones_oct10_error_over_time.png`: static-cone error over the 10 Oct practice, per camera and method.
