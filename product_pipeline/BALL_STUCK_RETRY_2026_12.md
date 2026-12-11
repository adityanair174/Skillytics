# Stuck-camera ball retry (December 2026)

Code: `src/product_pipeline/ball_stuck_retry.py`, called from `gpu/match_chunks._track_chunk` after each slice's
ball pass. Switch: `--ball-stuck-retry on|off` (default off), set per ground with `BALL_STUCK_RETRY=<grounds>` in
`deploy/aws/pilot/1_setup.sh` (the ground profile's `ball_stuck_retry` setting).

## The problem

Spare balls left beside the pitch can hold a camera's ball tracker. At Pro Kick (the pilot ground), the QF-2 right
camera sat on two balls 0.7 m behind the end line for most of the match (BALL_TRACKER_STILL_LOCK_2026_11.md). While
it sits there it does not search for the match ball, so that camera's ball frames are lost and team touches read low.
The report catches a stuck camera and withholds team touches (`camera_stuck_on_still_object`), but does not fix it.

The still-lock rule (`static_spot_still_fraction` 0.9, `static_spot_still_off_pitch_m` 0.5,
`static_spot_split_neighbours`) lets go of such balls: on the five labelled windows it took the stuck clips from
83/74/77% of frames on one spot to 0/0/1%, and team touch counts came within 20% of the labels on 10 of 10
team-windows (6 of 10 without it). As a default it failed the per-camera benchmark of record: searching more while
the match ball is out of view finds junk on players (29 Nov). So it runs only where a camera is stuck.

## The rule

After a slice's first ball pass, each camera is judged over the slice's own frames (warm-up left out). It is
**stuck** when all of these hold:

1. one spot (`top_spot`, the report's stuck measure: sightings within 16 px) holds at least **40%** of the slice;
2. the spot is off the pitch by the still-lock rule's **own guard** (the same 8-px mask, 0.5 m margin), because on
   the pitch the rule changes nothing;
3. the tracker sat there for at least the rule's learning time (`static_spot_min_frames`, 900 frames = 30 s) over
   the whole pass, warm-up included: the rule cannot learn a shorter stay, and a live match's last slices are only
   40 s long, so their 32-s warm-up must count.

Only a stuck camera is tracked again, with the still-lock settings added to whatever ball config the run uses. The
retry is **kept only if the same test no longer finds the camera stuck**; otherwise the first pass stays.

## Safety properties (tested in `tests/test_ball_stuck_retry.py`)

- Off unless switched on; with it off, the slice runs exactly as before.
- Cameras that are not stuck are never tracked again and their output is unchanged.
- Any failure in the retry, including while judging (a video that cannot be opened, CUDA out of memory), keeps the
  first pass and records the error: the retry can never fail a slice. One camera's failed retry does not cost the
  other camera its retry. An interrupt or a lost queue message (`BaseException`) still stops the slice.
- No retry when it could not change anything (static spots off, or the still-lock rule already on).
- `--ball-stuck-retry on` without `--ball-weights` is refused. The finish never gets the setting
  (`live_slices.BALL_PASS_SETTINGS`). A whole-video `run_game` says it tracks once.
- The retry settings are the window-tested config: a test fails if they drift from
  `configs/...still_lock_split.json`.

## What a run records

- `chunk.json` → `ball.stuck_retry`: per camera the first pass's judgement (`share`, `top_spot_px`,
  `pass_frames_on_spot`, `off_pitch`, `stuck`), whether it was retried, the retry's judgement, which pass was kept, and
  any error; `retry_s`. `timings_s.ball_stuck_retry` is the wall time.
- `ball_<camera>_first_pass.json`: the first pass, whenever a retry was kept.
- `match_chunks.json` → `ball_stuck_retry`: per camera, slices judged / stuck / retries kept / failed / still stuck.

The report's stuck-camera check still runs on the final tracks, so a camera the retry could not free still withholds
team touches.

## Evidence

**Trigger, on the real AWS slice outputs** (`evidence/benchmarks/stuck-retry-trigger-2026-12-12/`,
`check_trigger.py` reproduces `summary.json`):

| Run | Camera | Share on top spot per slice (%; * = retried) |
|---|---|---|
| QF-1 | left | 27 10 4 8 22 13 7 12 25 4 29 5 3 35 4 |
| QF-1 | right | 9 2 6 8 22 15 7 12 6 4 27 5 2 35 8 |
| QF-2 | left | 6 4 4 2 11 16 2 2 7 5 11 9 30 10 6 |
| QF-2 | right | 60* 91* 89* 73* 86* 86* 76* 77* 21 24 55* 68* 100* 67* 41 |

- Retried: 12 of 15 QF-2 right slices; none of the other 45 slice-cameras. Every slice at 40% or more that the
  rule could act on is caught.
- On the 45 cameras that were not stuck, the largest off-pitch spot held 10.6% of a slice, so the trigger has a
  wide margin. The kick-off spot and half-time (up to 35%) are on the pitch, so they are never retried.
- QF-2 slice 14 (8 s, 41%) is not retried: the spot's median falls in a mask cell inside the 0.5 m margin, and it
  was held for 682 frames. The still-lock rule would treat it as on the pitch too.

**Outcome, on the labelled windows** (Colab, 28 Nov, BALL_TRACKER_STILL_LOCK_2026_11.md): the stuck clips go from
83/74/77% to 0/0/1%; right-camera kept frames go up 2.5-3.7x; team touches are within 20% on 10 of 10 team-windows.

**Whole match, real code on a T4** (Colab, 12 Dec; `evidence/benchmarks/stuck-retry-qf2-whole-match-2026-12-12/`):
`stuck_retry_replay retry` over QF-2's 15 AWS slices, right camera, then both finishes on the Mac with the same code
and the pilot's finish settings (`finish.sh`), scored by `score.py`. **All four rules pass:**

| Rule | Result |
|---|---|
| 1. No retry fails | 0 failed |
| 2. At least 10 of 12 stuck slices keep the retry | 12 of 12; after the retry 2-16% on one spot (before 55-100%) |
| 3. The report's stuck-camera check clears | right camera 76.0% -> 3.7% on one spot (left 3.8%); `camera_stuck_on_still_object` gone |
| 4. Right-camera kept ball frames x1.5 | 10,089 -> 29,775 (x2.95) |

- Fused ball frames rise 29,255 -> 33,065, and ball coverage 68.9% -> 77.8%. Team touches counted before the gates:
  597 -> 696 (A 217 -> 266, B 380 -> 430). The whole match has no labels, so this is a change, not an accuracy.
- The retried QF-2 report still withholds team touches, now only for `calibration_accuracy_unvalidated`: QF-2's
  camera pose fails the per-run pose check, which has nothing to do with the ball.
- The retry learned both spare balls as still spots. A Mac spot check of slice 12 (CPU) gave 100% -> 7%; the T4 gave
  8%.

## Cost and turnaround (estimates)

Measured on a T4 (Colab, 12 Dec): a full stuck slice took 399-765 s, 9.1 T4-minutes on average, and a 40-s tail
slice 142-305 s. QF-2 (24 minutes, 12 stuck slices) took 1.44 T4-hours extra, about $1 on on-demand T4
(g4dn.xlarge). A 60-minute match stuck throughout would need about 3.5-4 T4-hours (about $2.50). Slices without a
stuck camera cost nothing extra.

A stuck last slice finishes 2-5 minutes later, which delays the finish by the same amount. That still fits the
60-minute target (measured 43-48 min).

## Switching it on

1. Confirmation run: **passed 12 Dec 2026** (table above). `colab/ball_stuck_retry_qf2.ipynb` ran
   `research/stuck_retry_replay retry` over QF-2's 15 saved AWS slices, right camera, on a T4. On the Mac,
   `stuck_retry_replay assemble` rebuilt the match with the kept passes, and `finish.sh` (in the evidence folder:
   `match_chunks merge`, then `run_game` with the pilot profile's finish settings) finished it with and without the
   retry. The pass rule was fixed before the run:
   1. no retry fails;
   2. at least 10 of the 12 stuck slices keep their retry;
   3. the finished report's `camera_stuck_on_still_object` check clears;
   4. right-camera ball frames kept after the post-filter rise by at least 1.5x against the finish without the retry.

   QF-1 needs no run: none of its slices trigger, so its output cannot change.
2. **Default flipped (12 Dec 2026):** `1_setup.sh` now has `BALL_STUCK_RETRY=${BALL_STUCK_RETRY:-$RIG_GROUND_ID,prokick-qf}`,
   so the real rig (`prokick`) and the QF replay ground get it. It takes effect only when `1_setup.sh` is re-run from
   main after this merges: that rebuilds the worker image and republishes both profiles. Check that the run prints
   `prokick: stuck-camera ball retry ON` and that `ground_profile_prokick.json` has `"ball_stuck_retry": "on"`.
   To switch it off again: `BALL_STUCK_RETRY=none bash deploy/aws/pilot/1_setup.sh`.

The retry is a backup, not a reason to leave spare balls by the touchline: clear them before kick-off.
