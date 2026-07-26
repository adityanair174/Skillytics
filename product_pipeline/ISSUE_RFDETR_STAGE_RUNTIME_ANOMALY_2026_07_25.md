# Issue: ~1,100 s RF-DETR stage runtime anomaly in the 2026-07-25 QF1 run

**Status:** investigated, not reproducible, no code cause found. Low urgency —
current performance is healthy. Open for recurrence-watch only.

**Filed as a repo document because the `gh` CLI is not installed in this
environment, so a GitHub issue could not be created. Promote this to a GitHub
issue on `adityanair174/Skillytics` if you want it tracked there.**

## Summary

The run `output/ce_full_pipeline_qf1_3s_20260725` (2026-07-25 09:45 UTC) spent
**1386.3 s** in `ball_tracking` on a 3-second clip. A later run of the same clip
spent **182.2 s**, and the ~1,204 s difference was credited to the ball idle
global-search throttle (`55d90c3`, `f4364c4`).

The controlled A/B
([BALL_TRACKER_IDLE_THROTTLE_AB_2026_07_26.md](BALL_TRACKER_IDLE_THROTTLE_AB_2026_07_26.md))
showed the throttle only accounts for ~100 s of that. **This issue tracks the
remaining ~1,100 s.**

Conclusion: it is not a code regression. It was an environment-level slowdown of
RF-DETR inference present during the 2026-07-25 run and not reproducible today.

## Evidence

### 1. Only the RF-DETR stages were slow

Same clip, same weights, same machine class (`macOS-26.5.1-arm64`, Python
3.11.15, `cuda_available: false` in every run):

| stage | PRE 2026-07-25 | POST 2026-07-26 | revert (07-26 eve) | control | uses RF-DETR |
|---|---|---|---|---|---|
| `detect_track` | **77.3** | 31.0 | 29.0 | 26.8 | yes |
| `ball_tracking` | **1386.3** | 185.7 | 259.2 | 169.5 | yes |
| `team_detection` | 11.8 | 10.5 | 10.4 | 10.4 | no |
| `overlay_export` | 2.0 | 2.1 | 1.9 | 1.9 | no |
| `field_map_export` | 2.7 | 2.8 | 2.6 | 2.6 | no |

Both RF-DETR stages were slow (2.6x and 5.35x); every non-RF-DETR stage was
normal. Generic machine load would have slowed all of them, so this is specific
to the detector inference path.

The ball stage degraded worse than `detect_track` (5.35x vs 2.6x), which is
consistent with a **per-inference fixed overhead**: the ball tracker issues ~32
small tiled inferences per global sweep (`tile_rows: 4`, `tile_cols: 8`) where
`detect_track` issues one full-frame inference per frame, so any per-call
overhead is amplified roughly an order of magnitude.

### 2. The code is exonerated

Commit-range bisection was ruled out by running the endpoints directly.

- The only commits touching the ball path between the 2026-07-25 run and the
  release candidate are `55d90c3`, `f4364c4` (the throttle) and `ad9587a`. At
  `interval=1`/`burst=0` the throttle gate is inert — `frames_since_confirmed_ball
  % 1 == 0` is always true — so the hot path is behaviourally identical to
  pre-throttle code. The diff is a pure wrapper; nothing was restructured.
- **The PRE-era revision `5b2d40c` (the last commit before the 2026-07-25 run,
  which has no throttle keys at all) was re-run on today's environment: 277.8 s**,
  versus 1386.3 s when that same code was actually run on 2026-07-25. Same clip,
  same weights, same venv, 5.0x apart with zero code difference.

That run also reproduced 76 left / 36 right / 38 fused, identical to the
reverted branch — so the revert restores exact pre-throttle behaviour.

## What this means

- The "7.6x speedup" attributed to the throttle was ~92% an artifact of the
  2026-07-25 baseline being anomalously slow. The throttle's real effect is
  1.5x, and it was reverted for costing 19% of right-camera ball recall.
- **Do not use `ce_full_pipeline_qf1_3s_20260725` as a performance baseline.**
  Its ball and detect stages are not representative.
- There is no known live performance bug. Healthy figures for this 3-second clip
  on this hardware are roughly `detect_track` 27-29 s and `ball_tracking`
  260-280 s at legacy cadence.

## Not yet ruled out

The 2026-07-25 environment was not captured, so the trigger is unproven.
Candidates, in rough order of likelihood:

1. **Thread/BLAS contention** — another heavy process, or a different
   `torch.set_num_threads` / `OMP_NUM_THREADS` value in that shell.
2. **Thermal throttling** on the Mac during a long session (the run sat inside a
   larger batch of work).
3. **A different interpreter or torch/rfdetr build.** Repo memory records venv
   consolidation to a single `.vision` env; if that run used a leftover env, its
   torch build may have lacked the accelerated CPU kernels. This is the most
   testable candidate if it ever recurs.
4. Cold page cache / model load contention (weakest — it would not persist
   across ~1,400 s).

## If it recurs

1. Capture `torch.__version__`, `torch.get_num_threads()`, `OMP_NUM_THREADS`,
   `sys.executable`, and `uptime` / load average **into the run manifest** at run
   start. The manifest currently records platform, Python version and CUDA
   availability, but not thread config or interpreter path — which is precisely
   what was needed here and was missing.
2. Profile one ball stage with `py-spy record` or
   `cProfile` around `RFDETRRoiBallDetector.__call__` to confirm whether the cost
   is inside inference or in per-call setup.
3. Compare per-tile inference latency directly rather than whole-stage wall time.

**Recommended cheap fix regardless:** extend the manifest's `hardware` block to
record interpreter path and thread configuration. That single change would have
made this issue answerable from the artifacts instead of requiring a re-run.

## Reproduction artifacts

Local, under the gitignored `/output/` tree (worktree
`.claude/worktrees/stoic-jang-2fecfe`):

- `output/revert_validation/{reverted_i1_b0,control_throttled_i5_b5}/run/run_manifest.json`
- PRE-era `5b2d40c` re-run: temporary worktree, removed after measurement; timings
  quoted above.
