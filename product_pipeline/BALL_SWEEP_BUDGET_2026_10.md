# Ball sweep budget: why the tracker runs its broad searches, and what they buy (2026-10-17)

Ball tracking is about 75-80% of a match slice's GPU time, and the 32-tile broad searches are about
90% of the ball model's time (`GPU_COMPUTE_PROFILE_2026_10_13.md`). This record measures, without
changing any tracker decision, what sets those searches off, whether they find the ball, and how much
each proposed cut could save at most. No tracker default changed.

## In short

- **Off-pitch junk is the single biggest cost of a cold start.** On 60 s of QF-1 started cold (as
  every live slice's warm-up starts), 37% of both cameras' ball model time went on a spare ball and
  bags behind the far touchline and an object by the near-right corner flag: 52% of the first 960
  frames, none after. The left camera reported the spare ball as the ball in 627 frames (35% of the
  minute) until the 30-s static-spot rule learned it; those frames are dropped after the run, so it
  showed the real ball in 209 of the first 960 frames against 809 of the 840 after. The first 960
  frames cost 2.2 times the later ones (192 against 88 ms of T4 model time per frame pair).
- **The broad searches rarely pay.** Of 1,126 searches for the ball, 474 took a candidate, 319 of
  them junk; 76 (7%) gave a ball the camera then kept. After the junk was learned: 48 of 287 (17%).
  The lost-track searches (a held track's local search misses) are 32% of the steady state's model
  time and took the ball 9 times in 147; every ball they took lay a median 1-2 px from where the
  camera had shown it a frame earlier.
- **The cross-camera gate has nothing to gate on this pitch.** The two cameras hang on one pole and
  share 60% of the pitch; the ball never gets more than about 10 m outside either view. The gate
  would skip 3% of this minute's ball model time at 5 m, 2% at 10 m, 0% at 15 m, and 0% after the
  cold start; all of its 10-m skips came while the other camera was following junk. On the paired
  ground truth it is safe (it never blinded a camera that could see the ball at 10 or 15 m) but
  fires on 0.7% of labelled frames at 10 m.
- **The opposite of the gate is the lever.** In the steady state 53% of the ball model time is spent
  searching for a ball that the other camera shows inside this camera's view. Projected into this
  camera, the other camera's ball lands a median 4-12 px from where the full search then found it.
- **The warm-up costs more than its frame count.** 960 cold frames add 22% of the frames to a
  2.5-min slice but 47% of its ball model time; to a 40-s tail slice 80% and 174%; over a 60-min
  match 25% and 54%. They exist to re-learn the junk; a slice that started knowing the static spots
  would need about 120 frames.
- **"Found" has no position check; now there is one.** On the 133 boxed frames of paired_benchmark_v2
  the production tracker reports a ball on 91: 78 within 2 ball widths of the labelled ball, 13
  more than 5 ball widths away (another object), none in between.

| Lever | Upper-bound saving of ball model time | Recall evidence | Verdict |
|---|---|---|---|
| Static spots known when a slice starts (hand-over or survey-only warm-up), warm-up cut to 120 frames | 32% of a 60-min match; 29% of a 2.5-min slice; 58% of a 40-s tail slice | frees the cold start from junk (the left camera showed the ball in 209 of its first 960 frames) | **build first**, benchmark per camera |
| Cue from the other camera: an 8-tile search where its ball projects, instead of the full sweep | 14% of this minute; 35% of the steady state | cue error median 4.3 / 11.8 px; 48 of 57 within 135 px | **build next**, with a full-sweep fallback |
| Bounded lost-track search: one 8-tile search around the last position instead of global + full-frame | 14% of this minute; 26% of the steady state (overlaps the cue) | all 18 lost-track takes within 135 px of the last position | build with the cue |
| Cross-camera gate, skip sweeps while the other camera holds the ball > d outside this view | 3.1% / 2.2% / 0% at 5 / 10 / 15 m (2.1% / 1.4% / 0% keeping the entry tiles); 0% in the steady state | safe on GT, but its 10-m skips here were all on a junk track | **don't build** |
| Fewer tiles per sweep (trace steps of 8) | up to 20% (left, 28 -> 24 tiles) and 24% (right, 23 -> 16) | 60 s cannot say which tiles to drop | collect a whole-match per-tile log first |
| Tighter acquisition margin (broad searches drop candidates > 0.5 m off the pitch, not 3 m) | the junk share, cold start only (overlaps the first lever) | all three junk objects lay 0.8-1.3 m off the pitch | candidate, benchmark first |

The first lever is built as an opt-in trial and checked on QF-1 and the benchmark per camera:
`BALL_WARMUP_SPOTS_2026_10.md`. That check corrects this record's warm-up figures: the first 960
frames here cost more because of the play in them, not because they are a cold start: after today's
960-frame tracked warm-up the left camera spends 192 ms per frame on them, more than the cold start's
102, because following the spare ball had replaced sweeps with local searches. The
tracked warm-up costs about what a slice's own frames cost, so it adds about 19% / 71% / 22% of the
ball model time (not 47% / 174% / 54%), and a short warm-up knowing the spots saves 14% / 35% / 15%
(not 29% / 58% / 32%).

The savings do not add up across rows; each is the saving if that lever alone found everything the
search it replaces found. Model time converts to money only roughly: ball tracking is 75-80% of a
slice's GPU time, so 32% of ball model time over a match is about a quarter of its 10.7 T4 GPU-hours
(about $1.50 of $6.20 at the on-demand g4dn.xlarge $0.579/h).

## What ran

- **Footage:** QF-1 (2025-07-05), frames 9000-10800 (60 s of play), both cameras; the window of the
  T4 profile in `GPU_COMPUTE_PROFILE_2026_10_13.md`. The tracker starts fresh at frame 9000, like the
  T4 profile and like every live slice's warm-up.
- **Tracker:** production config `ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json`,
  `ball-rfdetr-base-phase2i.pth`, standard profile on the MacBook (MPS), one process per camera,
  34 min each. Commit `f97e362` (the search log); the runs' manifests say "dirty" only because they
  read the tree at the end, after the research scripts below had changed (fixed since).
- **Calibration:** the QF-era camera model of PR #18 (`calibration_qf_era_camera_model.yaml`,
  `camera_intrinsics_qf_era.json`, fisheye, balance 0), copied from `feature/qf-era-calibration` into
  the run folder; that branch is not merged here. Field `field_37_25x27_75.yaml`.
- **Cost model:** every search is priced at the T4 model-call time of the trace it would run in the
  gpu profile: broad searches in the smallest of the 8/16/24/32-tile traces that holds their tiles
  (61/118/178/236 ms; the left camera's global sweep runs 28 tiles, the right's 23, full-frame
  searches 15), the local search as one crop (10 ms). That gives 143.7 ms per frame pair over the
  minute against the 152 ms measured on a T4 for both cameras at once (GPU 95% busy), so model calls
  are nearly all of the T4's ball time.
- **Mac against T4:** tracks differ in detail between machines (`GPU_COMPUTE_PROFILE_2026_10_13.md`),
  but the left camera's searches match the T4 profile's counts: 459 global sweeps against 467, 56
  surveys against 56, 53 full-frame searches against 53.
- **"Kept":** a search's candidate counts as a ball the camera kept when the camera then shows that
  track in at least 15 of the next 30 frames. There is no ground truth for this window.
- **Junk:** places where the tracker took a candidate at least 20 times over 10 s or more without it
  moving more than the static-spot wander (6 px), more than 0.5 m off the pitch. Such places on the
  pitch were the real ball waiting at two restarts (by the far touchline, seen by both cameras, and at
  the far-left corner) and are not junk ([`stationary_clusters_check.jpg`](../evidence/benchmarks/ball-sweep-budget-2026-10/stationary_clusters_check.jpg)).

## Where the model time goes

T4 model time per camera-frame (ms), by what set the search off. The first 960 frames are what a
slice's warm-up pays; by the end of them the static-spot survey (frame 9900) had learned the junk.

| | Left: first 960 | Left: last 840 | Right: first 960 | Right: last 840 |
|---|---|---|---|---|
| Local search | 7.4 | 9.4 | 6.9 | 9.3 |
| Lost track (global + full-frame after a miss) | 9.8 | 14.6 | 13.4 | 13.9 |
| Periodic sweep on a held track (local found nothing, every 3rd frame) | 19.2 | 3.4 | 5.7 | 2.3 |
| No track, or one too new or too unsure for the local search | 62.2 | 14.2 | 61.3 | 13.6 |
| Static-spot survey (every 30 frames while a track is held) | 3.4 | 3.9 | 2.7 | 3.8 |
| **Total** | **102.1** | **45.5** | **90.0** | **42.8** |
| Broad searches' share | 93% | 79% | 92% | 78% |
| Spent on off-pitch junk | 74% | 0% | 26% | 0% |
| Frames showing a ball | 209 of 960 | 809 of 840 | 606 of 960 | 804 of 840 |

![Model time per frame by trigger](../evidence/benchmarks/ball-sweep-budget-2026-10/sweep_timeline.png)

The junk
([`static_objects_frame9400.jpg`](../evidence/benchmarks/ball-sweep-budget-2026-10/static_objects_frame9400.jpg)):
a spare ball at pitch (35.7, -0.6), about 0.6-0.8 m behind the far touchline near the right corner, seen by both cameras (their projections agree to
0.3 m); bags beside it (34.2, -1.3); and a small object by the near-right corner flag (38.5, 26.9),
seen by the left camera. All three lie inside the field-of-play filter's 3-m margin, so the broad
searches keep finding them. On the left camera the broad searches took the spare ball 156 times,
all from one tile (r0c4), and kept a track on it through global sweeps until the survey at frame 9900
made it a static spot, 900 frames after its first sighting.

## Do the searches find the ball?

Both cameras. "Took" = the tracker took the search's candidate (a track started or continued, or a
probation staged); "kept" = then shown in 15 of the next 30 frames, junk excluded.

| Trigger | Whole minute: searches | Share of model time | Took | Junk | Ball kept | Last 840 frames: searches | Share | Took | Ball kept |
|---|---|---|---|---|---|---|---|---|---|
| `weak_track_global` (track too new or unsure for the local search) | 330 | 26.8% | 198 | 128 | 38 | 58 | 15.8% | 31 | 23 |
| `idle_global` (no track, every frame) | 330 | 25.3% | 82 | 37 | 18 | 53 | 14.7% | 15 | 11 |
| `held_lost_global` | 163 | 12.9% | 43 | 29 | 7 | 76 | 21.0% | 5 | 3 |
| `held_periodic_global` | 132 | 11.1% | 75 | 58 | 9 | 23 | 6.5% | 8 | 7 |
| `held_full_frame` | 110 | 5.0% | 23 | 19 | 2 | 71 | 11.3% | 4 | 2 |
| `cold_start_full_frame` + `pending_full_frame` | 61 | 2.8% | 53 | 48 | 2 | 6 | 0.9% | 4 | 2 |
| `survey` (looks for static objects, takes nothing) | 105 | 4.8% | - | - | - | 55 | 8.7% | - | - |
| `local` | 2,908 | 11.2% | 2,364 | 388 | 1,821 | 1,567 | 21.1% | 1,417 | 1,303 |
| **Broad searches for the ball** | **1,126** | **83.8%** | **474** | **319** | **76** | **287** | **70.2%** | **67** | **48** |

`pending_local` (32 searches, 0.1%) is the local search that confirms a full-frame candidate on
probation.

- In the steady state the searches that start or confirm a track pay best: 34 of 111 idle and
  weak-track sweeps gave a ball the camera kept, and the periodic sweep 7 of 23.
- The lost-track searches (`held_lost_global`, then `held_full_frame` when that finds nothing) run on
  every frame of a held track's misses, up to 5: 32% of the steady state's model time for 5 balls
  kept in 147 searches. Every one of the 18 balls they took over the whole minute (junk aside) lay
  within 135 px of where the camera had shown it, a median 1 frame and 1-2 px earlier: the local
  search had just missed a ball the sweep found at its own scale.

## The cross-camera gate

The idea: skip a camera's sweeps while the other camera holds a confident track at least d metres
outside this camera's view (d from the ball's top speed and the lag between the cameras), still
sweeping the tiles where the ball would come in.

**The views overlap.** Both cameras hang on one pole at the halfway line (QF-era camera model:
x 18.4 m, y 28 m, 5.6-5.8 m up). On the pitch, 60% is seen by both, 15% by the left camera alone (the
near-right corner), 22% by the right alone (the near-left corner), 2.5% by neither (under the
pole).
[`footprints_and_gated_balls.png`](../evidence/benchmarks/ball-sweep-budget-2026-10/footprints_and_gated_balls.png)
shows each view with the other camera's detections: all but the corner junk lie inside the view or
within 10 m of it.

**QF-1.** Share of each camera's ball model time the gate would skip, the other camera's detection
one frame earlier counting as its track (`budget.json` also has "any ball shown" and "as the tracker
sees it live", which includes junk later dropped: within 1.4 points of these):

| d | Left camera | Right camera | Both | Both, keeping the entry tiles | Both, last 840 frames |
|---|---|---|---|---|---|
| 5 m | 1.7% | 4.6% | 3.1% | 2.1% | 0% |
| 10 m | 0% | 4.6% | 2.2% | 1.4% | 0% |
| 15 m | 0% | 0% | 0% | 0% | 0% |

The entry tiles are the tiles whose pitch lies within 5 m beyond the point of the view nearest the
other camera's ball (4-5 tiles per gated search). Every one of the right camera's 33 searches gated
at 10 m came while the left camera was following the corner junk (pitch 39, 27), not the ball; none
of the 43 gated searches gave a ball the camera kept.

**Paired ground truth** (`ball_sweep_budget gate-check`, paired_benchmark_v2 pairs with a
calibration for their pose: anchor_jan19 and jan19_g2 with `calibration_game4_pose_recovered.yaml`;
qf1 and prokick_game1 with the QF-era camera model, Game 1's pose assumed to be the afternoon's,
not checked; the validated MacBook run of the production config). The gate fires on camera c at
frame t when the other camera's tracker reported a detection at t-1 that projects more than d
outside c's view; c's own label is the truth:

| d | Labelled frames gated (of 750) | Ball-visible frames gated (of 400) | False-sighting frames gated (of 89) |
|---|---|---|---|
| 5 m | 36 (4.8%) | 1 (the camera reported the ball anyway) | 3 |
| 10 m | 5 (0.7%) | 0 | 1 |
| 15 m | 0 | 0 | 0 |

The geometry holds: on the 36 frames where one camera labels a box and the other labels the ball
visible, the box never projects outside the second camera's view. And when a camera's label says
the ball is out of frame, the other camera's detection puts it only a median 0.3-7.4 m outside the
view (by clip), at most 10.4 m.

**Where the search time goes instead** (steady state, both cameras, share of all ball model time):
53% is spent on searches while the other camera shows the ball inside this camera's view, 16% while
neither camera shows one, 1% while the other camera's ball is up to 10 m outside, 0% beyond (the rest
is local searches and surveys). The camera has lost a ball it could in principle see: occluded,
blurred, or missed at the local search's scale. Because the cameras share a pole, the other
camera's ground position maps into this camera's frame almost exactly even for a ball in the air:
where such a search took the ball, it was a median 4.3 px (left, 19 of 24 within 135 px) and 11.8 px
(right, 29 of 33) from the other camera's ball projected into this frame. A cued search (8 tiles
around that point, 61 ms) in place of the full sweep would save up to 14% of this minute's ball model
time and 35% of the steady state's, if it found every ball the full sweep found; when the cue misses
the full sweep still has to run, and the other camera's track can itself be junk.

## The slice warm-up

Live split processing (PR #21) tracks the ball over 960 frames before each slice's own frames, so
that the 30-s static-spot rule has re-learned any junk by then (`MATCH_CHUNKS_2026_10_13.md`). A
slice is 4,440 frames (2.5 min); the last 6,240 frames of a match are cut into 1,200-frame (40-s)
tail slices, on the critical path after the final whistle. With this minute's costs (cold start:
96.0 ms per camera-frame over the first 960 frames, 70.1 over the first 120; afterwards 44.1):

| | Frames added | Ball model time added | Added if the slice knew the static spots (120-frame warm-up) |
|---|---|---|---|
| 2.5-min slice | 22% | 47% | 4% |
| 40-s tail slice | 80% | 174% | 16% |
| 60-min match (29 slices, 26,880 warm-up frames) | 25% | 54% | 5% |

- The warm-up frames cost more than the slice's own because they are a cold start: the tracker
  re-acquires the junk until it learns it.
- Shortening the warm-up alone would not save that: the junk would be learned during the slice's own
  frames instead, at the same cost, and those frames would lose the ball: here the left camera,
  following the spare ball, showed the real ball in 209 of its first 960 frames against 809 of the
  840 after (the junk frames are dropped after the run, not replaced).
- A slice could start knowing the spots in two ways, both untested: hand over the spots the previous
  slice learned (live slices are queued 2.5 min of recording apart, and at this minute's cost a
  warm-up takes about 3 min of T4 model time for both cameras, so the next slice would wait about
  half a minute), or warm up with surveys alone (both spots here were created by the survey at
  frame 9900; 32 surveys of 15 tiles are about 3.8 s of T4 model time per camera against about 92 s
  for 960 tracked frames), then track the last 120 frames. Upper bound:
  29% less ball model time per 2.5-min slice, 58% per 40-s tail slice (about 4.8 -> 2.0 min of T4
  model time for both cameras' ball tracking of a tail slice), 32% over a 60-min match.

## Fewer tiles

A broad search's model time steps with its trace: 8, 16, 24 or 32 tiles. Dropping 4 of the left
camera's 28 global tiles would move its sweeps from the 32-tile to the 24-tile trace (236 -> 178 ms,
-25%); 7 of the right's 23 to the 16-tile trace (178 -> 118 ms, -34%); 7 of the full-frame search's
15 to the 8-tile trace (118 -> 61 ms). Global sweeps were 80% (left) and 72% (right) of this minute's
ball model time, so a trace step could save up to 20% and 24%.

This minute cannot say which tiles to drop. Junk aside, the cameras took the ball from 9 (left) and
13 (right) different global tiles; each piece of junk came mostly from one tile (the spare ball:
left global r0c4, 156 takes, right full-frame r0c3, 58; the corner object: left global r3c7, 58);
19 of the left camera's 28 global tiles never yielded the ball, but in 60 s the ball does not visit
the whole pitch. The search log records each taken candidate's tile, so a whole-match log would
answer it.

The junk itself has a cheaper fix to test: broad searches keep candidates up to 3 m off the pitch
(the field-of-play margin, for balls in the air over the far touchline), and all three junk objects
lay 0.8-1.3 m off it.

## Position check on the benchmark: centre distance next to IoU

`evaluate_ball_track_v2_gt.evaluate_run` now also reports, on the GT-boxed frames, the distance
between the reported ball's centre and the labelled one, in pixels and in ball widths (the labelled
box's mean side; the labelled balls are 3-23 px). `ab_ball_track_v2_paired_benchmark` adds
`boxed_hits`, `centre_within_1_bw`, `centre_within_2_bw` and `centre_beyond_5_bw` per clip, and
the pooled distribution. Re-scored without re-tracking: the validated MacBook run of the production
config (the run of record: 403 found / 71 IoU >= 0.25 / 107 false sightings, reproduced exactly) and
of the previous config.

| 133 boxed frames | Production config | Previous (exit gate only) |
|---|---|---|
| Ball reported ("found" on these frames) | 91 | 77 |
| Centre within 1 ball width | 77 | 65 |
| Within 2 ball widths | 78 | 66 |
| Between 2 and 5 ball widths | 0 | 0 |
| More than 5 ball widths away (another object) | 13 | 11 |
| IoU >= 0.25 | 71 | 59 |
| Median centre error | 0.29 ball widths | 0.31 ball widths |

- The reported ball is either on the ball or somewhere else entirely: nothing lies between 2 and 5
  ball widths, and the 13 misses are 6-166 ball widths away (median 61). "Within 2 ball widths" is a
  clean position check.
- "Found" overstates on-ball sightings on these frames by 13 of 91 (14%); IoU >= 0.25 understates
  them by 7 (71 against 78): a box one or two pixels off a 4-px ball fails IoU.
- The misses concentrate on QF-era footage: 5 of 10 found there (qf1_cam0 2 of 2, prokick_game1_cam1
  2 of 2, qf1_cam1 1 of 4) against 8 of 81 on the Jan-19 and night clips.
- The T4 runs of record (396 / 64 / 105) live on the Modal volume and were not re-scored here.

## The search log (opt-in, off by default)

`BallTrackManagerV2(..., log_sweeps=True)` keeps one record per detector search, local or broad:
frame, trigger, tiles run (after the pitch filter), candidates left after every filter, Mac wall
time, static spots it created, the outcome (`ball`: its candidate became the frame's ball;
`probation`: staged for confirmation next frame; `picked_dropped`, `static_reset`, `none`), the
taken candidate's tile, score and pixel position, and the tracker's state at the start of the frame
(track id, mode, hits, misses, confidence, position, frames since the last confirmed ball,
probation). `run_ball_tracking_single_camera(..., log_sweeps=True)` returns it as `sweep_log`;
`research/ball_sweep_budget.py track` writes it as JSONL next to the camera's ball timeline.

Triggers: `survey` (static-spot survey, every 30 frames while a track is held; full-frame tiles),
`held_lost_global` (a held track's local search found nothing and the track has missed),
`held_periodic_global` (the same on a track that has not missed, every 3rd frame), `held_full_frame`
(the global sweep found nothing either), `idle_global` (no track: every frame), `weak_track_global`
(a track too new or too unsure for the local search), `cold_start_full_frame` (no track: every 5th
frame since the last ball), `pending_local` / `pending_global` / `pending_full_frame` (confirming a
full-frame candidate on probation), `local`.

With the log off nothing is recorded or timed and the tracker decides exactly as before.
`tests/test_ball_sweep_log.py` runs a scripted scene through every trigger with the log off and on
(identical observations, debug output, stats and static spots; the log accounts for every model call;
every reported detection matches a search with outcome `ball`), and checks that the runner's result
without the log is unchanged. On real footage, QF-1 frames 9000-9300, the code before the change
(`a8ea322`) and the new code with the log off and with it on wrote byte-identical ball outputs on
both cameras (SHA-256 of the dumped result: left `649556f8...`, right `e888e68a...`).

## Limits

- One minute of one match on Mac numerics. Per-frame ball cost varies with play (equal QF-1 chunks
  took 18-31 min), and how much junk lies around a pitch varies by ground and day.
- Savings are model-call time on a T4, upper bounds that assume the cheaper search finds everything
  the one it replaces found. Each lever changes tracker decisions and needs the ball benchmark of
  record per camera (ADR-0004), never fused coverage.
- "Kept" is not ground truth; the gate check is the only ground-truth test here, on 750 labelled
  frames of four pairs.
- The QF-era calibration has no held-out evidence (`calibration/QF_ERA_CAMERA_MODEL_2026_10_13.md`).

## Reproduce

From the repo root; `.vision` venv; QF-1 videos in
`~/Desktop/Footy-videos-Adi/Game Data/Pro Kick - Tournament/QF-1`. Runs and logs are local in
`output/ball_sweep_budget_2026_10/` (not in git); `budget.json`, the gate checks, the re-scored
benchmark summary and four figures are in `evidence/benchmarks/ball-sweep-budget-2026-10/`.

```bash
O=output/ball_sweep_budget_2026_10/qf1_9000_10800; mkdir -p $O
Q="$HOME/Desktop/Footy-videos-Adi/Game Data/Pro Kick - Tournament/QF-1"
git show feature/qf-era-calibration:product_pipeline/calibration/calibration_qf_era_camera_model.yaml > $O/calibration_qf_era_camera_model.yaml
git show feature/qf-era-calibration:product_pipeline/calibration/camera_intrinsics_qf_era.json > $O/camera_intrinsics_qf_era.json
CAL=(--left-video "$Q/cam0_2025-07-05_16-52-17.mp4" --right-video "$Q/cam1_2025-07-05_16-52-17.mp4"
     --calibration-points $O/calibration_qf_era_camera_model.yaml --camera-intrinsics $O/camera_intrinsics_qf_era.json
     --field-spec product_pipeline/calibration/field_37_25x27_75.yaml --undistort-mode fisheye --fisheye-balance 0.0)
export DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=product_pipeline/src

# 1. both cameras with the search log (about 34 min each, run side by side)
for camera in left right; do
  caffeinate -i .vision/bin/python -m product_pipeline.research.ball_sweep_budget track --camera $camera "${CAL[@]}" \
    --weights models/ball-rfdetr-base-phase2i.pth --start 9000 --frames 1800 --output-dir $O &
done; wait

# 2. join, price and plot: $O/budget.json and $O/figures/
.vision/bin/python -m product_pipeline.research.ball_sweep_budget analyze "${CAL[@]}" --run-dir $O

# 3. the gate on paired ground truth (no tracking: the validated MacBook run of the production config)
RUNS=data_output/ball_track_v2_runs/ab_static_spots_30s_2026_10_11/combined
GT=data_output/ball_track_v2_gt/paired_benchmark_v2/gt_labels; V=data/test_videos/paired_benchmark_v2
for pair in anchor_jan19 jan19_g2 qf1 prokick_game1; do
  case $pair in
    anchor_jan19|jan19_g2) C=(--calibration-points product_pipeline/calibration/calibration_game4_pose_recovered.yaml
                              --camera-intrinsics product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json);;
    *) C=(--calibration-points $O/calibration_qf_era_camera_model.yaml --camera-intrinsics $O/camera_intrinsics_qf_era.json);;
  esac
  .vision/bin/python -m product_pipeline.research.ball_sweep_budget gate-check --pair $pair \
    --left-video $V/${pair}_cam0.mp4 --right-video $V/${pair}_cam1.mp4 "${C[@]}" \
    --field-spec product_pipeline/calibration/field_37_25x27_75.yaml --undistort-mode fisheye --fisheye-balance 0.0 \
    --runs-root $RUNS --gt-root $GT --out output/ball_sweep_budget_2026_10/gate_check/$pair.json
done

# 4. centre distance on the benchmark run of record: copy the raw detections, re-score (no tracking)
SRC=data_output/ball_track_v2_runs/ab_static_spots_30s_2026_10_11; OUT=output/ball_sweep_budget_2026_10/pb_v2_centre_rescore
for clip in $(ls $SRC/combined); do
  mkdir -p $OUT/baseline/$clip $OUT/candidate/$clip
  cp $SRC/baseline/$clip/detections_{meta,coco}_baseline.json $OUT/baseline/$clip/
  cp $SRC/combined/$clip/detections_meta_combined.json $OUT/candidate/$clip/detections_meta_candidate.json
  cp $SRC/combined/$clip/detections_coco_combined.json $OUT/candidate/$clip/detections_coco_candidate.json
done
.vision/bin/python -m product_pipeline.research.ab_ball_track_v2_paired_benchmark \
  --baseline-config product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json \
  --candidate-config product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json \
  --output-root $OUT
```
