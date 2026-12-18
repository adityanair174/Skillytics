# Ball tracker V3: pre-registered protocol and gates (2026-12-12)

Written before any V3 result exists. Changing a gate after a V3 number has been seen requires the
owner's sign-off, recorded here with the date and the reason.

## What V3 is

An offline ball tracker per camera, built for the post-match pipeline (Gemini's "Ball Tracker V3"
blueprint, adapted to what the code and evidence show):

1. **Candidates** (`ball_v3/candidates.py`): every frame, up to 8 ball candidates, with no tracking
   state. Phase 1 uses the existing detector (RF-DETR, phase2i weights) on crops chosen by the existing
   motion proposer, crops around the previous frame's candidates, and a periodic full sweep. Phase 2
   may replace this with a multi-frame network behind the same candidate format.
2. **Context and solver** (`ball_v3/solver.py`): candidates are linked into short tracklets, scored
   (detector score, motion, static off-pitch clusters, later player boxes and the other camera), and
   one path through the whole slice is chosen by dynamic programming, with an explicit "no ball" state.
3. Output in the tracker's existing per-camera format, so fusion, touches, the report and the app are
   unchanged.

## Data and rulers

- **Benchmark of record** (ADR-0004): `paired_benchmark_v2`, 10 camera clips, scored per camera after
  the benchmark post-stack (`research/ab_ball_track_v2_paired_benchmark.post_stack`), never on fused
  coverage.
- **V2 baseline**: the run of record, `output/ball_proposer_2026_11/ab_v2/baseline` (production config
  `ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json`, weights
  `ball-rfdetr-base-phase2i.pth`). Totals on today's labels: loose visible hits 403/474, on-ball
  (centre within 2 ball widths) 78/133 boxed, off-ball (beyond 5 widths) 13, false sightings 107/512.
  V2 with the proposer (`ab_v2/candidate`): 394, 81, 6, 79 (reference, not the baseline).
- **Same ruler for both**: when the owner boxes the 341 visible-but-unboxed frames
  (`label_focus_visible_unboxed.json`), V2 is re-scored on the new labels without re-tracking, and every
  gate below uses the new totals for both.
- **Tuning set** (V3 parameters are set here, never on the benchmark): the proposer's dev clips
  (`evidence/benchmarks/ball-proposer-2026-11/dev_gt/`, videos in `output/ball_proposer_2026_11/dev_eval/videos`):
  QF-2 780-870 s, Mediamint game 3, practice 14 Nov 2025, Pro Kick 26 Jan game 5, both cameras, 261 boxed
  frames. None overlaps the benchmark.
- **Benchmark looks are capped**: at most 3 benchmark evaluations of V3 before the pilot (v3.0, v3.1,
  v3.2). Every one is recorded in `RESULTS.md` with what changed since the previous one, whether or not it
  passes. Only a version that passes every required gate can become the default.

## Required gates (all must pass for V3 to become the default)

| # | Gate | Rule |
|---|---|---|
| R1 | On-ball | On-ball rate on boxed visible frames >= V2's + 5 points; off-ball count <= V2's; no camera clip loses more than max(2, 10% of its boxed frames) on-ball frames against V2 |
| R2 | Loose recall | Loose visible hits >= 98% of V2's |
| R3 | False sightings | <= 50% of V2's in total, and no camera clip above V2's own count on that clip + 2 |
| R4 | Spare ball | QF-2 right camera, the stuck windows of the still-lock / stuck-retry test: the report's top-spot share below its 25% withholding line in every window; QF-1 windows: no top spot above 10% |
| R5 | Touches | The 5 labelled touch windows (QF-1, QF-2), touch layer unchanged: pooled touch F1 >= V2's, and no window more than 0.02 below V2's |
| R6 | Cost | Ball model time on the benchmark, priced at T4 call times (`research/ball_proposer_cost` method), <= V2 production's 86.1 ms/frame |

## Targets (Gemini's blueprint; recorded, not required)

On-ball >= 82% overall and >= 70% on balls under 8 px; false sightings <= 5% (worst clip <= 8%); QF-2
top spot <= 3% without a retry pass; touch candidate ceiling >= 90% on all 5 windows, touch F1 >= 0.80,
team touches within 15% on 10 of 10 team-windows; ball model time <= 65 ms/frame (Phase 1) and
<= 15 ms/frame (Phase 2).

## What does not change

V2 stays in the code and stays selectable (`--ball-tracker v2|v3`) for an exact A/B and for rollback.
No ground switches to V3 without the owner's approval after the gates.

## Round 2 (written 2026-12-13, before V3 1.3.0 is run on any fresh clip)

**Why.** V3 1.2.1 failed R1 (look v3.2: a slow-rolled ball at rest dropped), R4 (QF-2 right camera: a spare ball
by the motorbikes taken as the ball) and R6 (the proposer's 39 ms a frame). The paired benchmark is spent, and
the fixes were designed on it and on the Colab windows, so a pass there would be by construction. Round 2
judges the fixed V3 on clips no part of V3 has seen. **The gates do not change**; only the clips and labels
for R1-R3 are new. Owner sign-off: **signed off 2026-12-13** ("Signed off", in chat, after reading this section; the fresh runs had started, no fresh output had been looked at).

**What V3 is in round 2.** Solver 1.3.0 at its defaults (`ball_v3/solver.py` sha256 2551737f), three rule
changes from 1.2.1, each with a synthetic test:
1. *A stay at one spot* (`static_resume_s` 10 s): rests at the same spot this close in time are one stay
   (a player stood in front of it). The stay is launched only by a move off its last rest and arrived only
   by a move into its first rest, and every rest in the stay shares the verdict. This is the R4 fix: the
   spare ball's rest 14310-17999 was "arrived" because its earlier rest ended 4 s before.
2. *Ball-width reach*: a move counts once it covers max(static radius, 4 ball widths), not the radius plus 4
   widths, so a small far ball's 5-width roll counts. This is the R1 fix (anchor_jan19_cam1 457-700).
3. *Ball-like movers only*: a tracklet launches or lands a rest only with 3 or more sightings and a mean
   score at least the solver's score threshold (a faint 7-sighting blip launched a 5-minute stay in QF-1).
Stage 1 is unchanged (`ball_v3/candidates.py` fe0c0bc8). The proposer now builds its input on the GPU
(`ball_proposer.py` 6080f836); the network gets the same input bit for bit (tests on CPU and Apple GPU; the
T4 timing run checks it again), so Stage 1's candidates, and everything re-solved from them, are unchanged.
`ball_v3/track.py` 8f4360ae, `research/ball_v3_eval.py` aae849c8.

**The fresh benchmark** (`data/test_videos/ball_v3_fresh_2026_12/`, 10 clips, 1350 frames each, both cameras;
SHA256SUMS sha256 50ed4307; cut by `cut_clips.sh`). It mirrors the old benchmark's mix (two Jan-19 games,
QF-1, a 5 Jul 2025 group game, the floodlit Night Game) on the two pilot grounds' poses. Each start is the
first 45 s on a 15-s grid at or after 10:00 that is at least 30 s from every frame the motion proposer was
trained on (`dataset_spec_v2.json`: the mined human labels and QF-1's pseudo-labelled slices), outside every
span used before (old benchmark, tuning clips, touch windows, stuck windows), with play on (checked on
thumbnails, no tracker output looked at):

| clip | source | start |
|---|---|---|
| jan19_g3_cam0/1 | Tournament-ProKick-26th Jan-2026-3/Game-3 (2026-01-19_20-15-23) | 14:30 (11:00-11:30 is half-time) |
| jan19_g4_cam0/1 | Tournament-ProKick-26th Jan-2026-4/Game-4 (2026-01-19_20-44-31) | 13:30 |
| prokick_game2_cam0/1 | Pro Kick - Tournament/Game2 (2025-07-05_16-23-25) | 10:00 |
| qf1_13m_cam0/1 | Pro Kick - Tournament/QF-1 (2025-07-05_16-52-17) | 13:00 (the only proposer-free span after 10:00) |
| night_13m30_cam0/1 | Night Game (2026-01-02_20-15-25) | 13:30 (the old night clip is 9:00-9:45) |

MediaMint Game-6 was considered and dropped: it is a day game (the recorder's clock is off) on a ground that
is not a pilot ground, and the old benchmark had none. Field-of-play masks
(`data_output/ball_track_v2_runs/field_of_play_masks_ball_v3_fresh_2026_12/`, SHA256SUMS 93840e45; margin 3 m,
checked by eye on `all_previews.jpg`): the Jan-19 games from `calibration_game4_pose_recovered.yaml`, Game2
and QF-1 from `calibration_qf1_fisheye.yaml`; the night clips run with the filter off, as before.

**How both trackers run** (`output/ball_v3_2026_12/fresh/run_all.sh`, sha256 17026f65; this Mac, same weights
and masks): V2 = `run_ball_track_v2` with the production config
(`...static_spots.field_of_play.json`, phase2i); V3 = Stage 1 (`research/ball_v3_candidates`, proposer
`ball-proposer-v2.pt`) then solver 1.3.0. Both go through the benchmark post-stack with no hand-confirmed
static spots (none exist for these clips).

**What is labelled** (`research/ball_v3_fresh_pack.py` sha256 9ddef992, run once both trackers finish): per clip
75 frames, 750 in all. 45 sparse frames (every 30th from frame 15) and 30 focus frames: up to 10 where only V3
reports a ball, up to 10 where only V2 does, up to 10 where both report one more than 5 ball widths apart,
drawn at random with a seed fixed per clip, at least 5 frames apart; a short pool is topped up at random from
the rest of the clip. The owner labels them in `serve_ball_box_picker` (boxes from both sources drawn alike,
unnamed): the ball's box, or occluded, or out of frame; a ball held in hands is visible. Frames skipped are
left out for both trackers. The label files are frozen (SHA256SUMS recorded) before scoring.

**One look.** `ball_v3_eval --set fresh` runs once, on the frozen labels. No V3 change is scored on these
labels before that look, and the look's result stands, pass or fail.

**Gates in round 2** (same rules as above):
- **R1-R3** on the fresh labels, V2 re-scored on the same labels: on-ball rate >= V2's + 5 points, off-ball <=
  V2's, no clip losing more than max(2, 10% of its boxed frames) on-ball frames; loose hits >= 98% of V2's;
  false sightings <= 50% of V2's, no clip above V2's own + 2.
- **R4** on the 12 Colab windows re-solved with 1.3.0 from their saved candidates
  (`ball_window_test resolve`, exact: re-solving with 1.2.1 reproduced the T4 run's frames), the same rule as
  the Colab run. *Caveat:* these windows are development data (qf2_w1_right was used to build fix 1) and no
  fresh spare-ball footage exists, so R4 can only show the fix holds where it was built. Reported beside it:
  the top-spot share of both trackers on every fresh clip.
- **R5** on the 5 touch windows re-solved the same way: pooled touch F1 >= V2's, no window more than 0.02
  below (also development data; no fix was built on touches).
- **R6** from a new T4 timing session (`research/ball_v3_t4_timing` e8d50be0, owner runs it on Colab): the
  same two readings as the Colab rule, with V3's detector calls from `candidates_v1` (unchanged) and the
  proposer's measured median for the GPU-input path. Both readings must pass. If the T4 shows a different
  network input for any frame (`proposer_identity.same_input` below `frames`), R6 is unsettled and goes to
  the owner.

If every gate passes, the owner decides whether V3 becomes the default; no ground switches without that
approval. If any fails, V3 stays opt-in for the pilot (`--ball-tracker v3`) and V2 with the stuck retry stays
the default.

### Round 2, amendment 1: the night clips (2026-12-13, before any score)

**What happened.** While labelling (positions 1-613 done: all eight day clips and the first 13 frames of
night_13m30_cam0), the owner found that from frame 225 the night clips show the kickabout before the match:
several balls on the pitch, no single match ball. The full recording agrees: no bibs and a loose kickabout for
the first ~13 minutes, the bibbed match only from about 13:30. The 13:30 start passed "play on" on a single
thumbnail. With no match ball, those frames have no right answer for R1-R3.

**The change.** night_13m30_cam0/1 are replaced by **night_16m45_cam0/1** (start 16:45 = 1005 s, same source
files), the next start the same selection rule allows: 13:45 to 16:30 are within 30 s of the proposer's mined
night frames at 14:52 and 16:12. "Play on" was checked every 5 s over 16:45-17:30 on both cameras (bibs against
non-bibs, players in match shape, one ball in play); no tracker output was looked at.
- The old night clips, their outputs and their 13 labels stay on disk and are left out of scoring for both
  trackers.
- Both trackers run on the new clips exactly as on the others (`output/ball_v3_2026_12/fresh/run_night_16m45.sh`:
  run_all.sh's job with only the clip list changed; no mask, filter off, as for every night clip).
- Their frames are chosen by the same rule (`research/ball_v3_fresh_pack.py` 9ddef992, `--clip`, into a separate
  folder) and merged into the pack: their gt files, V2/V3 outputs, and their entries in manifest.json,
  focus.json, focus_sources.json and PACK.json replace the old night entries; the files before the merge are kept
  as `*.before_night_swap.json`, and the checksums before any label stay in `PACK_SHA256SUMS_prelabel.txt`.
- The one look is `ball_v3_eval --set fresh` with the ten clips named by `--clip` (jan19_g3, jan19_g4,
  prokick_game2, qf1_13m, night_16m45, cam0 and cam1), so the scoring code is unchanged (aae849c8).
- Gates, solver and everything else are unchanged.

No score of either tracker had been computed or seen on any fresh label; the owner had seen only the picker's
unnamed boxes. Owner approval: "Yes, use 16:45" (in chat, 13 Dec, after the change and its cost were set out).

## Round 3 (written 2026-12-16, before V3 1.4.0 is run on any round-3 clip)

**Why.** Round 2's one look (13 Dec) failed R1 on one clip (jan19_g3_cam1: a resting ball nudged 23 px and never
seen leaving) and R3 (79 false sightings against a limit of 70, 17 of them a second ball lying still for 6.5 s).
Those labels are now spent. `ROUND3_PLAN.md` set out the fixes and this test; owner approval: "Yes, start
building" (13 Dec), **including the stop rule below**. The gates do not change. Owner sign-off of this section:
**signed off 2026-12-16** ("Signed off", in chat, after reading this section, the QF-1 exception and its
alternative; the round-3 runs had started, no round-3 output had been looked at).

**What V3 is in round 3.** Solver 1.4.0 at its defaults (`ball_v3/solver.py` sha256 972cccda), two changes from
1.3.0, each with a synthetic test built from the observed case that fails on 1.3.0, plus two guards that fail when
their condition is removed (`test_ball_v3_solver.py` ad419984):
1. *Short rests* (`static_min_s` 8 -> 5 s): something lying still for 5 s is a rest, so a second ball still for a
   few seconds is penalised unless it is launched or arrives, instead of being followed.
2. *Nudged rests*: a stay that begins after a stay of the match ball ended (never overlapping it), within
   `static_resume_s`, within the launch distance and the same size, when that stay was never seen leaving, is the
   match ball rolled a short way. The rule only adds the match ball.
Not built: the plan's F2 (window edges) and F4 (hidden rests); the evidence did not need them.
Stage 1 is unchanged since commit 8932eeb (`ball_v3/candidates.py` fe0c0bc8, `ball_proposer.py` 6080f836,
`research/run_ball_track_v2.py` and V2's config untouched). `ball_v3/track.py` 8f4360ae.
Development results (round 2's spent labels, old benchmark, tuning set, windows): RESULTS.md, "Round 3 development".

**The ruler: the dead-ball filter measured over the whole clip (owner's decision).** The benchmark post-stack's
dead-ball filter drops a still spot spanning half of the frames between a tracker's first and last report. A
tracker that stops reporting junk near a clip's ends shrinks that range, and a match ball resting through a
stoppage is then removed as a dead ball (qf1_13m_cam1 in development: 17 correct on-ball frames). In round 3 the
filter's span is a fraction of the whole clip (1350 frames) **for both trackers**; nothing else in the post-stack
or the scorer changes, and no gate threshold changes. Code: `ball_static_object_filter.py` 9d7c954f (new
`whole_clip` option, default off), `research/ab_ball_track_v2_paired_benchmark.py` e0726887 (passes it through),
`research/ball_v3_fresh_pack.py` 6a6564dc and `research/ball_v3_eval.py` db45276a (`--dead-ball-over clip`; the
eval refuses a pack whose stored V2 detections were filtered the other way). With the option off, both rounds'
earlier numbers reproduce exactly; with it on, V2's scores are unchanged on every clip of both spent sets. The
quirk was found during V3 development and the change helps V3 on that clip, so it is the owner's decision.
Owner decision: **"Yes, whole clip"** (in chat, 16 Dec, after the quirk, its effect on both trackers and that
caveat were set out). In production a slice is 2.5 min, so a 19-s rest is never near half of it.

**The round-3 clips** (`data/test_videos/ball_v3_round3_2026_12/`, 10 clips, 1350 frames each, both cameras;
SHA256SUMS sha256 88243df2; cut by `cut_clips.sh`, round 2's encoder settings). The mix is round 2's (two Jan-19
games, a 5 Jul 2025 Pro Kick group game, QF-1, the floodlit Night Game), taking the games round 2 did not use where
there is a choice. Each start is the first 45 s on a 15-s grid at or after 10:00 at least 30 s from every frame the
motion proposer was trained on and from every span used before: old benchmark, tuning clips, touch windows, stuck
windows with their warm-up, **and round 2's clips, including the replaced night_13m30**
(`round3_spans.py` sha256 8e48ffda prints every used span and every eligible start). "Play on" was checked on
a frame every 5 s across each clip's 45 s on both cameras (`output/ball_v3_2026_12/round3/play_on/*.jpg`: two kits
in match shape, a referee, no warm-up); no tracker output was looked at.

| clip | source | start | note |
|---|---|---|---|
| jan19_g1_10m_cam0/1 | Tournament-ProKick-26th Jan-2026-1/Game-1 (2026-01-19_18-59-13) | 10:00 | proposer never trained on this game |
| jan19_g2_10m_cam0/1 | Tournament-ProKick-26th Jan-2026-2/Game-2 (2026-01-19_19-38-21) | 10:00 | |
| prokick_game1_10m_cam0/1 | Pro Kick - Tournament/Game1 (cam*_game1.mp4) | 10:00 | proposer never trained on this game; old clip at 1:15-2:00 (found by frame matching) |
| qf1_0m_cam0/1 | Pro Kick - Tournament/QF-1 (2025-07-05_16-52-17) | **0:00** | **exception, see below** |
| night_18m_cam0/1 | Night Game (2026-01-02_20-15-25) | 18:00 | first eligible start after 17:30 |

**The QF-1 exception.** No start in QF-1 at or after 10:00 meets the rule: 2:00-8:00 and 15:00-21:00 are touch and
stuck windows (with warm-up), 2:28-12:20, 14:48-20:56, 21:36-22:56 and 23:36-24:25 are proposer training slices (the gaps left are 40 s each), and
13:00-13:45 was round 2's clip. The only eligible 45 s in the whole match is 0:00-0:45, and play is on there (a
restart in the first 15 s, then open play). The 10:00 floor was there to keep warm-ups out, which the 5-s play-on
check now does. The alternative, keeping the floor and taking another 5 Jul 2025 game, gives only Pro Kick Game2 at
16:15 (its one eligible start, near the end of an 18-min game, from the group game round 2 already used). This
choice was made before any tracker ran on any round-3 clip, and the owner's sign-off covers it.

**Field-of-play masks** (`data_output/ball_track_v2_runs/field_of_play_masks_ball_v3_round3_2026_12/`, SHA256SUMS
sha256 22616423; `output/ball_v3_2026_12/round3/masks.sh`, round 2's script with clip names changed; margin 3 m,
checked by eye on `all_previews.jpg`): the Jan-19 games from `calibration_game4_pose_recovered.yaml` (all Jan-19
games share one pose), Game1 and QF-1 from `calibration_qf1_fisheye.yaml`; the night clips run with the filter off.

**How both trackers run** (`output/ball_v3_2026_12/round3/run_all.sh` sha256 32e785e4: round 2's `run_all.sh` with
only the paths and the clip list changed; this Mac, same weights, config and masks). The runs were started on
16 Dec, before this sign-off, as in round 2; no output is looked at before the sign-off.

**What is labelled.** `ball_v3_fresh_pack build --name ball_v3_round3_2026_12 --dead-ball-over clip` (the ten
clips by `--clip`) into `data_output/ball_track_v2_gt/ball_v3_round3_2026_12/`, run once both trackers finish, with
round 2's frame rule unchanged: per clip 45 sparse frames and 30 focus frames (V3 only, V2 only, both far apart;
seeded per clip; at least 5 frames apart; short pools topped up at random), 750 in all. The owner labels them in
`serve_ball_box_picker` (boxes from both sources drawn alike, unnamed); frames skipped are left out for both. The
label files are frozen (SHA256SUMS recorded) before scoring.

**One look.** `ball_v3_eval --set fresh --pack data_output/ball_track_v2_gt/ball_v3_round3_2026_12
--dead-ball-over clip` with the ten `--clip`, once, on the frozen labels. The result stands, pass or fail.

**Gates in round 3** (same rules as above):
- **R1-R3** on the round-3 labels, V2 re-scored on the same labels, as in round 2.
- **R4** on the 12 Colab windows re-solved with 1.4.0 (`ball_window_test resolve`, as in round 2): already run
  in development and passing (QF-2 right 2.0 / 1.3 / 2.8%, qf2x 12.8 / 2.3%; QF-1 at most 6.1%). These windows are
  development data. Reported beside it: both trackers' top-spot share on every round-3 clip.
- **R5** on the 5 touch windows re-solved the same way: already run and passing (pooled F1 0.725 vs V2 0.710, no
  window more than 0.02 below). Development data.
- **R6** carries over from round 2's T4 session (passed): Stage 1 and its detector and proposer calls are
  unchanged. The solver runs on the CPU; on this Mac 1.4.0 takes 0.9 ms a frame against 1.3.0's 1.1 (both measured
  while the round-3 runs were using the CPU).

**Stop rule (approved with the plan).** Round 3 is the last round before the pilot. If any gate fails, V3 stays
opt-in through the pilot (`--ball-tracker v3`), V2 with the stuck retry stays the default, and labelled pilot
matches become the material for any later round. If every gate passes, a whole-match Colab run (QF-2 for spare
balls, and the Night Game; the owner runs it) checks the report's top-spot withholding and the app's outputs before
any ground switches, and the owner decides the default per ground.
