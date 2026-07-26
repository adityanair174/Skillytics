# Ball tracker: idle global-search throttle A/B (2026-07-26)

Controlled same-clip A/B of the idle global-search throttle added by `55d90c3`
("perf(ball): bound idle global search cadence") and `f4364c4` ("fix(ball):
preserve acquisition recall during idle throttle").

**Verdict: the throttle causes a real recall regression on the right camera
(-7 of 37 confirmed ball frames, -19%), and the claimed 7.6x speedup is not
attributable to it (controlled speedup is 1.55x).** Recommendation below.

## Why the original validation missed it

The original validation compared throttled vs legacy on a clip where the ball
was rarely lost. The throttle only engages while the tracker is *idle* (no
ball). Measured per camera on this clip:

| camera | frames without ball | idle sweeps skipped (i=5,b=5) |
|---|---|---|
| left  | 12 / 90 | **4** |
| right | 57 / 90 | **36** |

On a camera that holds the ball, the gate almost never fires, so a control that
"matches at 100% coverage" proves nothing about the throttle. The left camera in
this very experiment is byte-identical across every arm (76 confirmed frames in
all six) — a left-camera-only comparison would again have shown "no regression".

## Method

- Branch `claude/stoic-jang-2fecfe` = `main` (38f0763) + cherry-picks of
  `55d90c3` and `f4364c4`. Both throttle commits applied cleanly; the resulting
  `ball_track_manager_v2.py` is semantically identical to `f4364c4`
  (`_should_run_idle_global_sweep` byte-identical; remaining diff is
  line-wrapping from main's formatter).
- **Single code revision for every arm — only the two config keys differ.**
  Each arm's config is the shipped
  `ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json` with
  `idle_global_sweep_interval` / `idle_global_sweep_burst_frames` overridden;
  a programmatic diff confirmed no other key changed.
- Input: `left_3s.mp4` + `right_3s.mp4` (90 frames/camera), md5-verified
  identical to the clips used by the two uncontrolled reference runs.
- Full pipeline via `run_game.py`, `--ball-weights models/ball-rfdetr-base-phase2i.pth`,
  no `--reuse-detections-from` (ball stage ran fresh in every arm).
- Arms run **sequentially** — ball tracking is CPU-bound, so concurrent arms
  would corrupt the timing measurement.

Counts are *confirmed* observations (`ball_detected` in `ball_tracks_*.json`),
which is what the pipeline reports as `*_ball_frames_detected`: detections plus
the tracker's confirmed predictions.

## Results

| arm | interval | burst | ball_tracking_s | speedup | left confirmed | right confirmed | right Δ | fused |
|---|---|---|---|---|---|---|---|---|
| B legacy | 1 | 0 | 283.8 | 1.00x | 76 | **37** | — | 66 |
| A shipped | 5 | 5 | 183.2 | 1.55x | 76 | **30** | **-7 (-19%)** | 66 |
| C | 2 | 5 | 207.7 | 1.37x | 76 | 29 | -8 (-22%) | 66 |
| D | 3 | 5 | 186.6 | 1.52x | 76 | 29 | -8 (-22%) | 66 |
| E | 5 | 10 | 220.9 | 1.28x | 76 | 32 | -5 (-14%) | 66 |
| F | 5 | 13 | 255.0 | 1.11x | 76 | **37** | **0** | 66 |

Right-camera track resets: legacy 7, shipped 3 — fewer resets because the
throttled tracker never acquires the tracks it would later lose.

### The regression reproduces the uncontrolled observation exactly

This branch has no ball post-filter (that work lives on the review branch), so
these are raw tracker counts. The reference runs' post-filter removed exactly
1 right-camera frame in both:

| | raw here | post-filter | reference run |
|---|---|---|---|
| legacy | 37 | 36 | PRE = 36 |
| throttled | 30 | 29 | POST = 29 |

Both match to the frame, so the tracker-level result transfers to the review
branch even though this A/B ran on `main`.

## Which knob is responsible

**The interval, via skipped ROI tile sweeps — not the burst, and not the exit gate.**

Every throttled arm is a *strict subset* of legacy; no arm ever gained a frame.
All of them lose the same late episodes:

```
legacy   i1/b0 : (1-24) (27-31) (38) (47-48) (61-65)  = 37
shipped  i5/b5 : (1-24) (27-31) (38)                  = 30
i2/b5          : (1-24) (27-31)                       = 29
i3/b5          : (1-24) (27-31)                       = 29
i5/b10         : (1-24) (27-31) (38) (47-48)          = 32
i5/b13         : (1-24) (27-31) (38) (47-48) (61-65)  = 37
```

- **Exit gate ruled out.** `full_frame_reacquire_successes = 0` in *every* arm —
  the exit-gated full-frame path never reacquires anything on this clip, so
  gating it cannot explain the loss. (`frame_exit_full_frame_blocks` differs
  across arms — 0/7/8/9 — but it blocks a path that yields nothing.) The loss
  tracks the ROI tile sweep instead: `global_sweeps` 65 (legacy) vs 31-43
  (throttled), `idle_global_sweep_skips` 0 vs 24-36.
- **Loss is quantized to whole episodes, not spread over frames.** Replaying the
  gate for the shipped setting: after the last confirm at frame 38 the sweep
  schedule is `39-44, 49, 54, 59, 64, 69`. The 2-frame episode at 47-48 falls
  cleanly between sweeps at 44 and 49 — it is stepped over entirely. The
  5-frame episode at 61-65 contains exactly one sweep (frame 64), which is a
  frame where the detector does not fire (in legacy, 64 is a *prediction*; the
  detections are at 61 and 63), so the whole episode is lost.
- **Shorter interval does not help.** i=2 and i=3 score *worse* (29) than i=5
  (30). Acquisition often needs a two-frame chain — a sweep finds a candidate,
  and probation confirms it on the next frame via a gate-independent local
  search. i=5 happens to sweep frame 37 and commits frame 38
  (`candidate_probation_starts/commits = 1`); i=2 and i=3 skip frame 37 and get
  neither (`= 0`). **The outcome is grid-alignment luck, so no interval > 1 is
  reliably safe.**
- **Burst is the only knob that helps, and only by disabling the throttle.**
  Burst covers the first N frames after a loss. Every *productive* idle gap on
  this clip is short — 2, 6, 8, 12 frames — so burst ≥ 13 covers all of them and
  restores full recall (arm F). But then the throttle only engages in the dead
  24-frame tail where there is no ball to find, which is why F's speedup
  collapses to 1.11x.

## The lost frames are real ball, not false positives

This clip has no ball GT, and the phase2i promotion doc warns that loose recall
is gameable, so the 7 frames were checked against the pixels
(`output/ab_idle_throttle/lost_episodes_right.png`):

- **frames 47, 61, 63** — genuine detections; the box sits on a visible ball at a
  player's feet (scores 0.34 / 0.57 / 0.44).
- **frames 62** — prediction, ball still plausibly there.
- **frames 48, 64, 65** — predictions that coast onto empty grass (48 is a ~170
  px/frame jump, near the post-filter's 180 px excursion threshold).

So the throttle drops at least 3 verified on-ball detections plus the tracker's
coast-through of them. It is losing signal, not filtering noise. These are
possession-adjacent frames (ball at a player's feet), which is the case that
feeds possession and ball-proximity metrics.

## The 7.6x speedup claim does not hold

| | ball_tracking_s |
|---|---|
| PRE reference run (legacy cadence, review branch) | 1386.3 |
| POST reference run (throttled, review branch) | 182.2 |
| **this A/B, legacy** | **283.8** |
| **this A/B, throttled** | **183.2** |

Throttled runtime agrees closely across branches (183.2 vs 182.2), but legacy
differs ~5x (283.8 vs 1386.3). The throttle accounts for ~100 s of the 1204 s
reduction — **roughly 8%**. The other ~92% came from unrelated changes in the
same commit range. The throttle was credited with a speedup it did not deliver.

## Recommendation

**Revert to the legacy cadence (`idle_global_sweep_interval: 1`,
`idle_global_sweep_burst_frames: 0`) on the branches carrying the throttle.**

The measured tradeoff, stated explicitly:

- Shipped `i=5, b=5` buys **100.6 s** on a 3-second clip (283.8 → 183.2, 1.55x)
  and costs **7 of 37 right-camera ball frames (-19%)**, including 3 verified
  on-ball detections.
- The only tested setting that preserves recall is `b=13` (arm F), which returns
  **37/37** but buys just **28.8 s (1.11x)** — and 13 is fitted to *this* clip's
  longest productive gap (12 frames), i.e. tuned on n=1. Per the phase2i
  promotion doc's own warning about training-adjacent evidence, that number
  should not be shipped as a generalization.

Given the ball stack was promoted on training-adjacent evidence and ReID is
already the weakest pillar, spending 19% of one camera's ball coverage for ~8%
of a runtime win that was mostly someone else's is a bad trade. If ball-stage
runtime is the real problem, the ~1100 s of unrelated slowdown between the
reference revisions is the far larger target.

If the throttle must stay, `b=13`/`i=5` is the only measured recall-neutral
setting on this clip — but it should be re-measured on a second clip before
shipping, since burst is being fitted to gap structure.

## Reproducing

Artifacts live under the gitignored `/output/` tree in the worktree
`.claude/worktrees/stoic-jang-2fecfe` (not committed; regenerate with
`run_arm.sh` if the worktree is removed):

```
output/ab_idle_throttle/
  configs/{A..F}*.json     # variant configs (only the two keys differ)
  runs/<arm>/run/          # full pipeline bundle per arm
  run_arm.sh               # single-arm runner
  summarize.py             # table above
  summary.json             # machine-readable results
  lost_episodes_right.png  # visual check of the 7 lost frames
```

`python3 output/ab_idle_throttle/summarize.py B_legacy_i1_b0 A_throttled_i5_b5 C_i2_b5 D_i3_b5 E_i5_b10 F_i5_b13`

## Revert validation on the release-candidate branch

The A/B above ran on `main` + cherry-picks. The revert
(`fix/ball-idle-throttle-revert`, branched from
`feature/pilot-release-candidate`) was re-validated on the production lineage,
same 3-second clip, fresh detections (no `--reuse-detections-from`), with a
same-branch throttled control:

| | ball_tracking_s | left raw | right raw | right post-filter | fused |
|---|---|---|---|---|---|
| **reverted (i=1, b=0)** | **259.2** | **76** | **37** | **36** | **38** |
| control, throttled (i=5, b=5) | 169.5 | 76 | 30 | 29 | 38 |
| PRE-era code @ `5b2d40c` (pre-throttle) | 277.8 | 76 | — | 36 | 38 |

The revert reproduces the pre-throttle revision exactly (76 / 36 / 38), and the
same-branch control reproduces the regression (30 raw / 29 post-filter),
matching the original uncontrolled POST run. Note the release-candidate branch
carries a third throttle change (`ad9587a`, "search again while `state is not
None`") that was not in the A/B arms; the control confirms it does not change
the outcome on this clip.

**`fused` is 38, not 66.** 66 was `main`'s fusion logic in the A/B; the
release-candidate branch's fusion gives 38, which is what both original
reference runs reported. Fused is unchanged by the revert either way — on this
clip left-camera coverage masks the right-camera loss, which is exactly why
fused must not be used as the acceptance metric.

Also green on the revert branch: 60 ball tests pass
(`test_ball_track_manager_v2.py`, `test_ball_tracking.py`,
`test_ball_static_object_filter.py`), `test_e2e_smoke.py` 6 passed, and the
end-to-end pipeline run returned `status: ok` with all required outputs and
readiness gates met. The two `bundle_quality` warnings
(`team_labels_missing_on_touches`, `left_high_clamp_rate`) are identical in both
arms and pre-existing.

No retuning was attempted on this branch: `burst=13` is recall-neutral on this
one clip only, which is not sufficient evidence for production.

## Limitations

- One 3-second clip, one ground, no ball GT. Frame-level correctness was checked
  visually for the 7 disputed frames only.
- Ran on `main` + the two throttle cherry-picks, not on the review branch, which
  carries ~1000 further lines of ball fusion/post-filter work. Per-camera tracker
  counts match the reference runs exactly, but the **fused** column here (66 in
  every arm) uses main's fusion and is *not* comparable to the reference runs'
  fused count (38). Fused was unchanged across all six arms, but that is
  main's fusion masking the right-camera loss with left-camera coverage on this
  clip — it is not evidence that the loss is user-invisible on the review branch.
