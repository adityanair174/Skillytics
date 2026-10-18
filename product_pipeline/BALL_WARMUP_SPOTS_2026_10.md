# Short ball warm-ups that start knowing the static spots (2026-10-18)

Every match slice's ball tracker starts fresh. It re-learns each static object around the pitch (a
spare ball, bags) with the 30-s static-spot rule and follows it as the ball meanwhile; the 960-frame
tracked warm-up before each slice exists for that. `BALL_SWEEP_BUDGET_2026_10.md` named "start the
slice knowing the static spots, warm up for 120 frames" as the top cost lever. This record builds it
as an opt-in trial in two forms, a survey-only warm-up and a hand-over, and checks it on QF-1 and on
the ball benchmark of record per camera. No tracker default changed.

## In short

- **The junk is handled from the slice's first frame.** On QF-1 both forms know the spare ball
  before the slice starts (the survey learned it at frame 8850 left / 8820 right; the hand-over
  carried it from a survey 4,300 frames earlier) and drop its candidates from frame 9000 on: neither
  camera follows it for a single frame, where a cold start reported it in 627 (left) and 120 (right)
  of its first 960 frames.
- **The warm-up gets 3-10 times cheaper.** Today's 960 tracked frames took 65.6 s (left) and 98.4 s
  (right) of T4 model time before this slice; the survey warm-up with the global tiles 21.3 s and
  18.9 s, the plain survey 13.7 s and 13.2 s, the hand-over 9.9 s and 9.5 s. The slice's own 1,800
  frames cost the same after each (343-345 s for both cameras), so the whole slice costs 24-29% less.
  Scaled, for survey-global: 12% of a 2.5-min slice's ball model time, 31% of a 40-s tail slice's
  (about 2 min of T4 time off the last slice after the whistle), 14% of a 60-min match's (0.96 T4
  GPU-hours, $0.56 at $0.579/h).
- **The budget record's premise was wrong, so the third check fails as written.** The slice's first
  960 frames do not drop toward the steady 44 ms: they cost 190 ms per frame on the left camera
  after any warm-up, today's included (192), because the left camera sweeps the whole frame every
  frame for a ball it does not see in that stretch of play. A cold start looked cheaper there (102)
  only because following the spare ball replaced those sweeps with local searches. The warm-up's
  frames cost about what the slice's do (68-102 ms), not 2.2 times, so the lever is worth about half
  the budget's 32% upper bound.
- **Ball shown in the first 960 frames, left camera:** 417 after the survey or the hand-over against
  209 cold, but 169 of them are a second piece of junk, a small object by the corner flag 1.3 m off
  the pitch. Today's warm-up learns it during the slice (frame 9448) and drops those frames after the
  run; the survey cannot see it (the full-frame tiles score it 0.07-0.08, under their 0.32 floor;
  the global sweep's tiles up to 0.38). **Surveying with the global tiles as well (`survey-global`)
  fixes it:** the slice then comes out exactly as after today's warm-up, every frame of both cameras
  (253 frames showing the ball in the first 960 on the left, 670 on the right), for 40.2 s of warm-up
  instead of 164.0 s: 12% of a 2.5-min slice, 31% of a tail slice, 14% of a match ($0.56).
- **Sparse surveys call a resting ball static sooner than tracking does.** On the benchmark the
  survey before `anchor_jan19` learned the match ball waiting on the halfway line for kick-off
  (more than 30 s still, [`anchor_jan19_cam0_kickoff_ball.jpg`](../evidence/benchmarks/ball-warmup-spots-2026-10/anchor_jan19_cam0_kickoff_ball.jpg));
  handed over, it hid the ball until the kick, 66 frames: 3 and 1 fewer labelled frames found on
  the two cameras. A tracked warm-up over the same frames did not learn it: its denser positions
  wandered 8.5 px, past the rule's 6 (corrected [below](#the-confirm-guard): the 8.5 px include the
  kick's first frame; at rest they span 5.5 px).
- **Benchmark per camera** (ADR-0004; each clip starts knowing what the global-tile survey learned
  over the 32 s of video before it): found unchanged on both cameras (cam0 224 of 264, cam1 179 of
  210); on cam1 two more IoU hits (36 -> 38); false sightings up on both, 35 -> 40 on cam0 (all five
  the ball held in a player's hands, labelled occluded) and 72 -> 76 on cam1 (low-score reports on
  out-of-frame frames). Pooled: 403 found, IoU 71 -> 73, false sightings 107 -> 116. Only 5 of the 10
  clips had anything to hand over.
- **Verdict:** survey-global is the form to carry on with, opt-in, and not a default yet. On QF-1 it
  gives today's slice for a quarter of the warm-up; before a default it needs a guard for the resting
  ball, live-slice wiring, and a whole-match check of the stitched output against today's warm-up.
  The plain survey misses small junk, and the hand-over saves 9-11 s more per camera than
  survey-global but needs slices to pass spots to each other.
- **Follow-up, same day ([below](#the-pitch-guard-and-the-whole-match-check)):** an opt-in pitch
  guard removes the anchor_jan19 losses and keeps QF-1's slice and benchmark gains, but on a
  whole match on T4s it costs real-ball frames wherever junk lies on the pitch. Survey-global
  stays opt-in; `track` stays the default.
- **Second follow-up ([below](#the-confirm-guard)):** an opt-in confirm guard, which keeps a surveyed or handed-over
  spot provisional until its first 120 tracked frames confirm it within 6 px, keeps every gain (QF-1's slice and
  boundary 5 unchanged, the qf1 benchmark gains) but does not protect the resting ball. A ball waiting for kick-off
  sits as still as junk (0.4-1.4 px), so the rule confirms it: the anchor_jan19 losses come back on the benchmark
  (cam0 found 224 -> 224, cam1 179 -> 177). In a real slice the survey's cell is completed by the tracked rule
  before the guard can see it, and the ball is hidden until kicked (0 of 67 frames, today's warm-up 67).

## What was built (opt-in, off by default)

- **Survey-only warm-up.** `BallTrackManagerV2.survey_step(frame, index)` runs the static-spot
  survey on every 30th frame whether or not a track is held, and nothing else: no ball search, no
  track, no output. The spots it learns, and the places it is still watching, carry into `step()`;
  the track state stays a fresh tracker's. With `global_tiles=True` it also surveys with the global
  sweep's tiles. `run_ball_tracking_single_camera(survey_from=F, survey_global_tiles=...)` surveys
  frames F to `start_frame` first and returns only the tracked frames, with a `warm_up` summary.
- **Hand-over.** `BallTrackManagerV2.seed_static_spots(spots, frame)` starts knowing spots learned
  elsewhere, as if each had just been seen at that frame: their candidates are dropped from there
  on, and a spot nobody sees again expires after `static_spot_ttl_frames` (600) like a learned one.
  `ball_tracking.load_static_spots` reads them from a survey file or any ball result, per camera.
  Seeded spots are marked `seeded` in the result; the retroactive drop and the chunk merge treat them
  as spots known from the seeding frame.
- **Chunks.** `match_chunks chunk --ball-warm-up survey` (or `survey-global`) surveys the 960 frames
  before the last 120 and tracks those 120; `--ball-warm-up seeded --ball-static-spots
  spots_{camera}.json` tracks 120 knowing the spots handed over. `track` (960 tracked frames) stays
  the default. Live slices (`feature/live-processing`) do not use these yet: their job fetches
  segments from `Chunk.ball_from`, which a survey warm-up would move 120 frames earlier.
- **Search log** (opt-in, records only): a search that creates a spot logs where
  (`new_static_spot_xy`); one that drops candidates on a known spot logs them (`suppressed_xy`).
- **Research tools.** `ball_sweep_budget track --warm-up-frames / --survey-frames /
  --survey-global-tiles / --seed-static-spots`; `survey` (the survey-only warm-up alone, written as
  a hand-over file); `analyze` prices a run's warm-up apart from its stretch; `warm-up-compare` sets
  runs side by side (cost, ball shown, when each piece of junk was known, followed or dropped, and a
  figure of where each run reported the ball); `run_ball_track_v2 --seed-static-spots`;
  `ab_ball_track_v2_paired_benchmark --candidate-static-spots`, with cam0 and cam1 totals.

The survey runs over 960 frames, not 840. A place becomes a static spot once it has been seen across
900 frames (`static_spot_min_frames`) and at least 8 times; surveys every 30 frames over 840 frames
span 810, so 840 survey-only frames (the brief's "960 minus the last 120") could never learn a spot
on their own. 960 frames hold 32 surveys spanning 930, two to spare. The survey warm-up reads 1,080
frames, 120 more than today's, and runs the model on 152 of them.

Off by default, checked: `tests/test_ball_warmup_spots.py` runs the cold, surveyed and handed-over
cases on scripted scenes and on video; a runner call with a survey of no frames gives the default
result byte for byte; the chunk command passes each mode on and keeps `track` as the default; the new
search-log fields change no decision. Full suite: 644 passed.

## QF-1, frames 9000-10800: a slice starting at 9000

Production config, QF-era calibration (as the budget record), MacBook, one process per camera,
search log on, every search priced at its T4 model-call time. Five starts for the same slice:

- **cold**: the budget record's run, tracker started at 9000 with no warm-up (what a 120-frame
  warm-up without known spots comes to);
- **today**: 960 tracked warm-up frames, 8040-8999 (`chunk` default);
- **survey**: 960 survey-only frames, 7920-8879, then 120 tracked, 8880-8999;
- **survey-global**: the same, surveying with the global sweep's tiles as well;
- **hand-over**: 120 tracked frames, 8880-8999, knowing the spots a survey of frames 3600-4559
  learned (2.4 min earlier: what the slice before would have learned at its own start): the spare
  ball, left (1010.4, 216.7), right (1711.8, 297.0).

Left camera:

| | cold | today | survey | survey-global | hand-over |
|---|---|---|---|---|---|
| Warm-up, T4 model time | none | 65.6 s | 13.7 s (3.8 s in 32 surveys) | 21.3 s (11.3 s in surveys) | 9.9 s |
| Spare ball (1011, 217) known as a static spot from | 9900 | 8940 | 8850 | 8820 | 8880 |
| ... frames reported on it, 9000-9959 | 627, dropped after the run | 0 | 0 | 0 | 0 |
| ... candidates dropped on it, 9000-9959 | not logged | 616 | 606 | 613 | 606 |
| Corner object (1770, 670), 1.3 m off the pitch: known from | never | 9448 | never | 9450 | never |
| ... frames reported on it, 9000-9959 | 73 shown | 114, dropped after the run | 169 shown | 117, dropped after the run | 169 shown |
| First 960 frames: T4 model ms per frame | 102.1 | 192.2 | 190.2 | 192.2 | 190.2 |
| ... frames showing a ball | 209 | 253 | 417 | 253 | 417 |
| ... of them not on the corner object | 136 | 253 | 248 | 253 | 248 |
| Last 840 frames: ms per frame, frames showing a ball | 45.5, 809 | 45.5, 809 | 45.5, 809 | 45.5, 809 | 45.5, 809 |

Right camera:

| | cold | today | survey | survey-global | hand-over |
|---|---|---|---|---|---|
| Warm-up, T4 model time | none | 98.4 s | 13.2 s | 18.9 s | 9.5 s |
| Spare ball (1713, 297) known from | 9900 | 9000 | 8820 | 8820 | 8880 |
| ... frames reported on it, 9000-9959 | 120, dropped after the run | 0 | 0 | 0 | 0 |
| First 960 frames: ms per frame, frames showing a ball | 90.0, 606 | 90.2, 670 | 90.2, 670 | 90.2, 670 | 90.2, 670 |
| Last 840 frames | 42.8, 804 | 42.8, 804 | 42.8, 804 | 42.8, 804 | 42.8, 804 |

![Model time per frame and frames showing a ball](../evidence/benchmarks/ball-warmup-spots-2026-10/qf1_warmup_compare.png)

- **Survey-global gives today's slice:** on both cameras every frame that shows a ball after one
  shows it after the other, in the same place (within 2 px), and the corner object is learned at
  9450 against 9448 and dropped after the run the same way; for 40.2 s of warm-up against 164.0 s.
- **Survey and hand-over give the same slice**, byte for byte, on all 1,800 frames of both cameras:
  spots handed over from 2.4 min earlier were as good as spots surveyed just before.
- **Survey and hand-over against today's warm-up:** on the right camera every frame shows the ball
  in the same place (within 2 px), and so does the left camera's last 840 frames. In the left
  camera's first 960 frames 238 frames agree, 8 show the ball in different places, 7 show it only
  after today's warm-up and 171 only after a short one, 169 of those on the corner object.
- **Why the first 960 frames cost what they cost** (left camera, T4 ms per frame): sweeps with no
  track or a weak one 172.6 after a short warm-up, 179.2 after today's, 62.2 cold; local searches
  3.1, 2.9, 7.4. The cold tracker held a track on the spare ball and searched locally; once the
  spare ball is known there is no track to hold, and the camera sweeps every frame for a ball the
  right camera shows in 670 of these 960 frames. That is the cue lever of the budget record, not this
  one.
- **The corner object** sits in the global sweep's region. Probed on frames 8550-9300, the
  full-frame tiles (1.7x, floor 0.32) score it 0.07-0.08 or miss it; the global tiles (2.0x, floor
  0.27) score it 0.07-0.38. Today's warm-up saw it from 8545 in its own sweeps and learned it at
  9448, in the slice, so its frames there were dropped after the run; after a short warm-up the
  tracker took it first at 8977 and last at 9729, 752 frames later, short of the 900 the rule needs.
  Surveying with the global tiles as well, the warm-up starts watching it at 8550 and learns it at
  9450.

[`qf1_positions_left.jpg`](../evidence/benchmarks/ball-warmup-spots-2026-10/qf1_positions_left.jpg) shows
where each start reported the ball over the first 960 frames (green kept, red dropped after the
run as a static object).

## What a slice costs

T4 model time for both cameras, measured on this slice:

| | today | survey | survey-global | hand-over |
|---|---|---|---|---|
| Warm-up | 164.0 s | 26.9 s | 40.2 s | 19.4 s |
| The slice's 1,800 frames | 345.3 s | 343.4 s | 345.4 s | 343.4 s |
| Total | 509.3 s | 370.4 s (-27%) | 385.6 s (-24%) | 362.8 s (-29%) |

At this stretch's cost per frame pair (191.9 ms) and these warm-ups:

| | today: warm-up adds | survey: saving | survey-global: saving | hand-over: saving |
|---|---|---|---|---|
| 2.5-min slice (4,440 frames) | 19% | 13.5% | 12.2% | 14.2% |
| 40-s tail slice (1,200 frames) | 71% | 34.8% | 31.4% | 36.7% |
| 60-min match, 29 live slices (28 warm-ups) | 22% | 15.2% (3,840 s) | 13.7% (3,470 s) | 16.0% (4,050 s) |

- The budget record put today's warm-up at +47% / +174% / +54%, pricing it at the cold minute's
  96 ms per frame; measured here it costs 68 (left) and 102 (right) ms per frame, about what the
  slice's own frames cost (124 and 68).
- 3,470 s (survey-global) is 0.96 T4 GPU-hours per match, $0.56 at the on-demand g4dn.xlarge
  $0.579/h, about a tenth of the budget record's $6.20 (the survey and the hand-over: 1.07 and 1.12
  h, $0.62 and $0.65). The last 40-s tail slice's ball work drops from about 394 to 270 s of T4 time
  for both cameras (survey-global), which run on one T4: about 2 min sooner after the whistle.
- One minute of one match: per-frame cost follows the play, and the warm-up's share follows the
  ratio of its frames' cost to the slice's.

## Paired benchmark, per camera

paired_benchmark_v2 with the production post stack (`ab_ball_track_v2_paired_benchmark`). Baseline:
the run of record of the production config (copied, as in the budget record; re-scored here it gives
403 found / 71 IoU >= 0.25 / 107 false sightings again). Candidate: the same config, starting each
clip knowing the spots the survey-only warm-up, with the global tiles as well, learned over the 960
frames of the clip's source video just before the clip (the clips are 45-s cuts, same pixels: start
frames matched on two frames each, `pb_v2_handover_spots/clip_sources.json`). The candidate gets no
tracked warm-up; the baseline starts cold.

| | cam0 baseline | cam0 candidate | cam1 baseline | cam1 candidate |
|---|---|---|---|---|
| Visible frames found (loose; of 264 / 210) | 224 | 224 | 179 | 179 |
| Boxed frames found (of 65 / 68) | 43 | 43 | 48 | 49 |
| ... IoU >= 0.25 | 35 | 35 | 36 | 38 |
| ... centre within 2 ball widths | 37 | 37 | 41 | 43 |
| ... more than 5 ball widths away | 6 | 6 | 7 | 6 |
| False-sighting frames (of 175 / 337 labelled not visible) | 35 | 40 | 72 | 76 |

What was handed over, and what changed:

| Clip | Handed over | Changes against the baseline |
|---|---|---|
| anchor_jan19_cam0 | the match ball resting for kick-off (1221, 563) | found 72 -> 69 (frames 0, 30, 60: the ball hidden until kicked at frame 66) |
| anchor_jan19_cam1 | the same ball (718, 561) | found 56 -> 55 (frame 60) |
| qf1_cam0 | the spare ball (1011, 217) | found 51 -> 54; false sightings 1 -> 6, all the ball in a player's hands (frames 575-595, labelled occluded; [`qf1_cam0_ball_in_hands.jpg`](../evidence/benchmarks/ball-warmup-spots-2026-10/qf1_cam0_ball_in_hands.jpg)) |
| qf1_cam1 | the spare ball (1712, 298) | found 39 -> 40; false sightings 4 -> 5 (low-score reports on out-of-frame frames, 2 new, 1 gone) |
| night_cam1 | one of the four spots the clip learns, (987, 377) | IoU 9 -> 11 and within 2 ball widths 9 -> 11 (the labelled ball at frames 649 and 654); false sightings 32 -> 35 (3 new on out-of-frame frames, scores 0.24-0.25, 1 gone; the ball by the edge on 2 occluded frames, 1 gone) |
| the other five | nothing (no spot before the clip) | none: the candidate is the baseline (an empty hand-over re-run of jan19_g2_cam1 gave byte-identical annotations) |

- The benchmark sets the hand-over against a cold start, not against today's warm-up. On qf1 the
  gains are frames the cold start spent on the spare ball; a slice after today's warm-up knows the
  spare ball as well. On the anchor clips the losses are against both: today's warm-up keeps the
  resting ball (`anchor_jan19_cam0_tracked_warmup_check.json`: no spot learned in 960 tracked frames,
  the ball shown at rest in frames 0-66 of the clip).
- The plain survey (full-frame tiles only) handed over less: the same spot on the anchor clips and
  qf1_cam1, nothing on qf1_cam0 or night_cam1, so it shares the anchor losses without the qf1_cam0
  gains (`pb_v2_handover_spots/full_frame_survey/`; its anchor runs are the ones copied into the
  candidate here).

## The pitch guard and the whole-match check

Same day, same branch. An opt-in guard for the resting ball, the two checks above re-run with it,
and a whole-match check of the stitched output on T4s. No default changed.

- **The guard.** A mask of the pitch and a margin around it, built from the calibration on a 2-px
  grid (`field_of_play.build_field_of_play_mask`, margin 0.5 m here). With it, the survey-only
  warm-up neither watches nor learns places inside the mask, and spots handed over inside it are not
  taken: what lies on the pitch is left to the tracked rule, as after today's warm-up. Off by default
  everywhere: `run_ball_tracking_single_camera(warm_up_pitch_guard_m=...)`, `match_chunks chunk
  --ball-warm-up-pitch-guard-m`, `ball_sweep_budget track --warm-up-pitch-guard-m`,
  `run_ball_track_v2 --warm-up-pitch-guard-mask`, `ab_ball_track_v2_paired_benchmark
  --candidate-pitch-guard-masks` (a clip without a mask, i.e. without a calibration, is handed
  nothing). The search log notes the candidates it left unwatched (`pitch_guarded_xy`). Five new
  tests (a survey cannot hide a ball waiting for kick-off; spots handed over on the pitch are
  dropped; the tracked rule still learns what rests on the pitch; no guard changes nothing; the
  runner builds it from the calibration); 649 pass.
- **QF-1 9000-10800 is unchanged.** Survey-global with the guard gives the unguarded survey-global
  slice byte for byte on all 1,800 frames of both cameras, so it still matches today's warm-up: the
  same 1,062 (left) and 1,474 (right) frames show the ball, all within 2 px. The guard left 42 and 26
  survey candidates on the pitch unwatched and kept every spot: the spare ball (0.69 / 0.80 m beyond
  the far touchline), the corner object (1.24 m). Warm-up 21.3 + 18.9 = 40.2 s of T4 model time, as
  before.
- **Benchmark: the anchor losses are gone and the qf1 gains stay** (per camera, against the same
  copied run of record):

| | cam0 baseline | cam0 hand-over | cam0 + guard | cam1 baseline | cam1 hand-over | cam1 + guard |
|---|---|---|---|---|---|---|
| Visible frames found (of 264 / 210) | 224 | 224 | 227 | 179 | 179 | 180 |
| Boxed frames found (of 65 / 68) | 43 | 43 | 43 | 48 | 49 | 48 |
| ... IoU >= 0.25 | 35 | 35 | 35 | 36 | 38 | 36 |
| ... centre within 2 ball widths | 37 | 37 | 37 | 41 | 43 | 41 |
| False-sighting frames (of 175 / 337) | 35 | 40 | 40 | 72 | 76 | 73 |

  The kick-off ball lies inside the guard on both anchor clips, so nothing is handed over and their
  annotations are byte-identical to the run of record (found 72 and 56, against 69 and 55 handed
  over). The spare ball lies outside it on both qf1 clips (0.59 / 0.80 m by the benchmark's
  calibration), so their annotations are byte-identical to the unguarded hand-over (found 51 -> 54
  and 39 -> 40; the five cam0 false sightings are still the ball in a player's hands). night_cam1 has
  no calibration, so with the guard it is handed nothing and its two IoU hits go. Pooled: found
  403 -> 407, IoU 71 -> 71, false sightings 107 -> 113.

![The guard masks with the spots each clip would be handed](../evidence/benchmarks/ball-warmup-spots-2026-10/pitch_guard_masks.jpg)

- **At the far touchline the guard decides on 2-3 pixels.** There a pixel spans about 0.2 m of
  ground down the frame (8 px: 1.5-1.7 m). The spare ball's box is 6 px, so its centre sits 3 px
  above where it touches the ground and projects about 0.6 m further out: by its ground contact
  it lies within 0.2 m of the line, inside the calibration's error. The guard keeps it only because
  it tests the ball's centre, and by the same token a ball resting on the far touchline would
  count as off the pitch.

### The whole match on T4s

QF-1 (43,969 frames, 24.4 min) split into 10 chunks of 4,440 frames, each on an on-demand T4 with
4 CPUs (Modal, `deploy/gpu/cloud_tests/chunked_match.py`), gpu compute profile, mock players,
merged with `match_chunks merge`: once with today's `track` warm-up, once with `survey-global` and
the 0.5-m guard. Same code (db1acc4), calibration and videos; about 5.9 container-hours, $5.3-5.8.

| | left: track | left: survey-global + guard | right: track | right: survey-global + guard |
|---|---|---|---|---|
| Frames showing the ball, whole match | 30,743 | 30,729 | 28,390 | 28,370 |
| ... in the same place (within 2 px) | 30,614 | | 28,356 | |
| ... in different places | 19 | | 9 | |
| ... shown by one only, not on a known static spot | 101 | 19 | 18 | 1 |
| ... shown by one only, on a static spot | 9 | 77 | 7 | 4 |
| Dropped after the run on a static spot | 785 | 1,034 | 1,076 | 1,105 |

- **Of the frames today's warm-up shows the ball in, 99.6% (left) and 99.9% (right) show it in
  the same place after survey-global, and the differences sit after the boundaries:** 161 of the left camera's 206 one-sided frames, and 19 of
  the right's 30, fall in the first 960 frames of a chunk.
- **Ball tracking T4 time 10,814 -> 9,883 s, 931 s (8.6%) less.** Per chunk (track / survey-global):
  771 / 786 (chunk 0, no warm-up in either), 1,324 / 1,130, 1,303 / 1,161, 1,300 / 1,223, 951 / 720,
  976 / 978, 1,370 / 1,211, 1,000 / 823, 950 / 822, 869 / 1,031: a median of 142 s less per
  boundary. Each chunk ran on its own T4 host and these runs keep no search log, so the per-chunk
  times carry host noise (chunk 0's +14 s; chunk 9's +162 s is not explained); the like-for-like
  price is the warm-up's model time above (164 -> 40 s per boundary).
- **The guard's cost: junk on the pitch.** A small piece of debris lies on the turf just inside the
  near touchline in the left camera's view, (1444, 1044), 0.0 m off the pitch, all match. Today's
  warm-up learns it before each slice; the guarded survey cannot, so the slice follows it as the
  ball until the 30-s rule learns it, about 900 frames in, and misses the real ball meanwhile. At
  boundaries 5, 6 and 8 survey-global's static stretch for the debris began 930, 845 and 1,020
  frames after today's (so it was learned that much later), and today's showed 37, 18 and 39 real-ball frames there that survey-global did not
  (the ball in play, e.g. frame 23080 in [`whole_match_qf1_objects.jpg`](../evidence/benchmarks/ball-warmup-spots-2026-10/whole_match_qf1_objects.jpg)).
  Checked like for like on the Mac at boundary 5 (standard profile, left camera, frames
  22200-23160 after the same survey-global warm-up with and without the guard): unguarded, the
  survey watched the debris from 21150 and the slice learned it at 22410; guarded, the survey
  ignored it 12 times and the slice showed it as the ball in 63 of its first 960 frames. Today's
  warm-up over the same stretch learned it from 21270; the unguarded run gives its slice exactly
  (904 frames showing the ball, all within 2 px), the guarded run differs from it in 66. Boundaries 6 and 8 were not checked without the guard, and at
  boundary 4 the unguarded survey missed the debris too (next point), so the guard accounts for
  some, not necessarily all, of the 94.
- **Not the guard: boundary 4.** There a second red ball rests on the far touchline, (619, 191),
  0.26 m beyond it, 40 px from the ball in play. Today's warm-up learned it (and the debris) before
  the slice; survey-global, guarded or not, learned neither (Mac, frames 17760-18720: identical with
  and without the guard, 697 frames showing the ball; today's warm-up over the same stretch learned
  the debris, the resting ball and an object at (1802, 728) from 17103-17296, and survey-global
  showed 47 frames it did not, 34 of them on the debris). In chunk 4 survey-global showed the debris
  in 33 frames, the resting ball in 13 and the (107, 217) object in 7 where today's showed nothing,
  and the resting ball in 13 frames where today's showed the ball in play. The right camera's few differences (boundaries 4 and 7) involve
  spots 1-2 m off the pitch, also survey-vs-tracking timing.
- **Verdict.** The pitch guard does what it was built for, and the benchmark and the QF-1 slice
  show no cost, but it is not the guard to make survey-global a default: on a whole match it hands
  every on-pitch static object back to the slice's first minutes, and at the far touchline it
  works on 2-3 pixels. The next candidate is the other one named above: keep a surveyed spot only
  once the tracked rule confirms it, its candidates staying within 6 px over the first tracked
  frames (static debris passes; a placed ball that wanders 8.5 px does not). Survey-global stays
  opt-in, without the guard by default; `track` stays the default. (Tried [below](#the-confirm-guard): the
  placed ball does not wander, and the confirm guard does not keep it.)

## The confirm guard

Same branch, same day: the other guard named above, built opt-in and checked per camera. No default changed.

- **The guard.** `BallTrackManagerV2(warm_up_confirm_frames=N)`: a spot the survey-only warm-up learned, or one
  handed over, stays provisional over the first N tracked frames. Every tracked sighting within 10 px of it
  (`static_spot_radius_px`) counts. Once those sightings span more than 6 px (`static_spot_max_wander_px`), the
  spot is released and forgotten (no retroactive drop). After N tracked frames with at least two sightings it is
  confirmed, and from then on works like a learned spot, known from its first sighting, so the frames it was
  followed in are dropped after the run. Off by default everywhere:
  `run_ball_tracking_single_camera(warm_up_confirm_frames=...)`, `match_chunks chunk
  --ball-warm-up-confirm-frames`, `ball_sweep_budget track --warm-up-confirm-frames`, `run_ball_track_v2
  --warm-up-confirm-frames`, `ab_ball_track_v2_paired_benchmark --candidate-confirm-frames`. Here N = 120, the
  short warm-up's tracked frames, so a slice starts with the verdict. It needs no calibration. Six new tests, one
  of them pinning its limit (below); 655 pass.
- **Provisional means watched, not dropped.** step() drops none of a provisional spot's candidates, so whatever
  lies there is followed, as by a tracker that never knew the spot. The trade-off:
  - *Dropped* would keep all of the survey's gains from the first tracked frame (junk never followed). But it
    hides a resting ball until the ball wanders, and always on the first frames. In production
    (`static_spot_require_competitor` off) a spot's candidates are dropped whatever else is in view, so the ball
    could be released only by sightings made while it was hidden, from broad searches alone.
  - *Watched* lets the tracker follow junk until the verdict. With N inside the slice's tracked warm-up this
    costs no slice frames: the junk is followed in warm-up frames, and once confirmed its frames are dropped
    after the run. A hand-over with no tracked warm-up (the benchmark) follows the junk for its first N frames.

  The choice does not decide the outcome below: the rule confirms the kick-off ball either way.
- **The kick-off ball sits still, so the 6-px rule cannot release it.** The "8.5 px" above includes the kick. In
  today's tracked warm-up before anchor_jan19 (left camera), the resting ball's reported positions span 8.5 px
  over frames 2191-3217, but frame 3217 is the first of the kick. Over its rest, 2191-3216, they span 5.5 px, at
  most 5.5 px in any 120 frames, and 0.4 px (left) and 0.5 px (right) in the 120 frames before the clip
  (3030-3149). Within the clip, before the kick, the run of record's positions span 1.4 px (cam0, frames 0-66)
  and 0.5 px (cam1, frames 0-65; it moves at 66 there). Why today's warm-up never learned it is not shown
  here. Its reported positions never wandered 6 px, so some candidate it did not report must have restarted
  the cell, perhaps in one of the two short stretches where the reported position moved 2-4 px (2195-2213
  and 2893-2901). Either way, the tracked rule kept this ball by a margin of under a pixel.
- **Benchmark, per camera** (as step 7, against the same copied run of record): the qf1 gains stay, but the
  anchor losses come back, on cam1 worse than without a guard.

| | cam0 baseline | cam0 hand-over | cam0 + pitch guard | cam0 + confirm guard | cam1 baseline | cam1 hand-over | cam1 + pitch guard | cam1 + confirm guard |
|---|---|---|---|---|---|---|---|---|
| Visible frames found (of 264 / 210) | 224 | 224 | 227 | 224 | 179 | 179 | 180 | 177 |
| Boxed frames found (of 65 / 68) | 43 | 43 | 43 | 43 | 48 | 49 | 48 | 49 |
| ... IoU >= 0.25 | 35 | 35 | 35 | 35 | 36 | 38 | 36 | 38 |
| ... centre within 2 ball widths | 37 | 37 | 37 | 37 | 41 | 43 | 41 | 43 |
| False-sighting frames (of 175 / 337) | 35 | 40 | 40 | 40 | 72 | 76 | 73 | 76 |

  - anchor_jan19_cam0 / cam1: the kick-off ball, handed over, is watched over the clip's first 120 frames and
    followed through its rest. Its 70 and 69 sightings, the kick's first frame included, span 5.27 and 2.6 px,
    so it is confirmed at frame 120. Known from frame 0, the retroactive drop then removes the frames it was
    followed in. Found 72 -> 69 (frames 0, 30, 60) and 56 -> 53 (frames 0, 30, 60; the unguarded hand-over lost
    only 60).
  - qf1_cam0 / cam1: the spare ball is confirmed at frame 120 (2 and 3 sightings, 0.23 and 0.83 px); the
    annotations are byte-identical to the unguarded hand-over (found 51 -> 54 and 39 -> 40; the five cam0 false
    sightings are still the ball in a player's hands).
  - night_cam1: its spot (987, 377) is confirmed at frame 120 (9 sightings, 0.7 px) and the annotations are
    byte-identical to the unguarded hand-over (IoU 9 -> 11, false sightings 32 -> 35). The confirm guard needs no
    calibration, so unlike the pitch guard it hands this clip its spot.
  - The other five clips have nothing to hand over: copied from `pb_v2_ab_global/candidate`.
- **The anchor clip as a real slice** (Mac, Jan-19 Game-1, both cameras): 960 survey frames (2070-3029), 120
  tracked frames (3030-3149), then the clip's frames 3150-3299. This is a short warm-up as a live slice runs it;
  the benchmark's hand-over instead starts tracking at the clip's first frame.

| | left: today | left: survey-global | left: + confirm guard | right: today | right: survey-global | right: + confirm guard |
|---|---|---|---|---|---|---|
| Resting ball learned as a static spot | never | 3090, tracked | 3090, tracked | never | 3030, tracked | 3030, tracked |
| Spots provisional at the first tracked frame | | | 0 | | | 0 |
| Clip frames 0-66 (before the kick) showing the resting ball | 67 | 0 | 0 | 67 | 0 | 0 |
| ... showing something else as the ball | 0 | 6 | 6 | 0 | 15 | 15 |
| Clip frames 67-149 showing the ball | 81 | 81 | 81 | 83 | 82 | 82 |

  The survey does not finish learning the ball before tracking starts. Its sightings sit in an open cell (from
  2190 left, 2130 right), which the tracked rule completes in the first tracked frames, at 3090 and 3030. The
  guard covers only spots learned before the first tracked frame, so it has nothing to watch: with and without
  it the slice is byte-identical on both cameras. The kick-off ball is hidden in all 67 frames until it is
  kicked, where today's warm-up shows it in every one. Had the guard covered the cell, 0.35-0.5 px over the 120
  tracked frames would have confirmed it all the same. The pitch guard avoids this only because it never lets
  the survey watch a place on the pitch.
  ([`anchor_real_slice.png`](../evidence/benchmarks/ball-warmup-spots-2026-10/confirm_guard/anchor_real_slice.png),
  [`anchor_real_slice_check.json`](../evidence/benchmarks/ball-warmup-spots-2026-10/confirm_guard/anchor_real_slice_check.json))

![The anchor clip as a real slice: where each warm-up showed the ball](../evidence/benchmarks/ball-warmup-spots-2026-10/confirm_guard/anchor_real_slice.png)

- **QF-1 9000-10800 is unchanged.** With the guard, survey-global shows the ball in the same 1,062 (left) and 1,474
  (right) frames as today's warm-up, all within 2 px; on the right the slice is byte-identical to the unguarded
  survey-global. The spare ball, learned by the survey, is provisional from 8880 and confirmed at 9000 (35 and 2
  sightings spanning 1.29 and 0.12 px). Watched, the left camera follows it in 37 of the 120 tracked warm-up
  frames, where the unguarded survey followed it in none. So the left slice differs from the unguarded one in
  its track numbers and in where its first frames' dropped reports sat: 3 frames on the spare ball and 115 on
  the corner object were dropped after the run, against 0 and 117 unguarded (today's: 0 and 114). Warm-up: 20.1
  + 18.9 = 39.1 s of T4 model time (unguarded 40.2 s), cheaper because following the spare ball takes local
  searches instead of sweeps; the slice's own frames cost the same (222.7 and 122.6 s).
  ([`qf1_confirm_compare.json`](../evidence/benchmarks/ball-warmup-spots-2026-10/confirm_guard/qf1_confirm_compare.json),
  [`qf1_survey_global_confirm_warmup_budget.json`](../evidence/benchmarks/ball-warmup-spots-2026-10/confirm_guard/qf1_survey_global_confirm_warmup_budget.json))
- **Boundary 5 is unchanged** (QF-1 left camera, slice 22200-23159, Mac, standard profile). With the guard the
  slice is byte-identical to the unguarded survey-global on all 960 frames, so it is still today's: 904 frames
  show the ball, all within 2 px of today's. The debris at (1444, 1044) goes as without the guard: the survey
  watches it from 21150 and the slice learns it at 22410. The unguarded survey had not learned it before the
  slice either: the slice learns it from the survey's cell. It is never shown as the ball, against 63 frames
  with the pitch guard. Again the guard had nothing to watch.
  ([`boundary5_c22200_compare.json`](../evidence/benchmarks/ball-warmup-spots-2026-10/confirm_guard/boundary5_c22200_compare.json))
- **Not run: the T4 whole-match check.** At both real boundaries checked the guard changed nothing, and on the
  benchmark it fails, so a whole-match run (~$3) would price a guard that does not do its job.
- **Verdict.** The confirm guard keeps every gain (QF-1, boundary 5, the qf1 clips), but it does not protect the
  resting ball. A ball waiting for kick-off sits within 0.4-1.4 px, as still as junk, so the 6-px rule confirms it.
  In two of the three slices checked (the anchor clip, boundary 5) the survey's cell was completed by the
  tracked rule in the slice's tracked frames, outside the guard altogether. How still something is does not separate a ball waiting for kick-off from debris; where it
  lies does (the pitch guard), at the cost of on-pitch debris. Survey-global stays opt-in, with neither guard by
  default; `track` stays the default.

## Limits and what is left

- **One minute of one match** for cost and for the comparison with today's warm-up. Costs are
  model-call time priced at the T4 traces (`BALL_SWEEP_BUDGET_2026_10.md`), from Mac runs of the
  standard profile; reading 120 more frames per slice (the survey warm-up reads 1,080) is not
  priced. Wall times in the manifests are meaningless here: the MacBook was on battery in Low Power
  Mode, shared its GPU with other sessions' runs, and slept overnight.
- **The benchmark compares a hand-over with a cold start,** not a short warm-up with today's: the
  clips start cold at frame 0 and cannot be given 960 tracked frames before it. The candidate gets
  the spots but no tracked warm-up, which is harsher than a real slice.
- **The resting ball.** Learning spots from sparse surveys calls a ball resting for 30 s (before a
  kick-off, in a stoppage) static where tracking does not, and the hand-over then hides it until it
  moves. The pitch guard (below) fixes the kick-off case but leaves on-pitch junk to the tracked
  rule; the confirm guard (below), which checks a surveyed spot over its first tracked frames, does not fix it:
  the waiting ball is as still as junk. In a real slice the trouble is also the survey's open cells, which the
  tracked rule completes in the first tracked frames, not only the spots the survey finished.
- **Live slices** (`feature/live-processing`) do not take these warm-ups yet: the slice job fetches
  segments from `Chunk.ball_from`, which `survey` / `survey-global` move 120 frames earlier. A
  hand-over between live slices also needs a slice to publish the spots it knows, and the next one
  to wait for them.
- **QF-1's hand-over came from a survey,** 4,300 frames earlier, so it carried what a survey can see.
  Spots handed over from a slice that tracked (the corner object, learned at 9448) would carry more.

## Reproduce

From the repo root (worktree of `feature/ball-warmup-spots`), `.vision` venv, QF-1 videos in
`~/Desktop/Footy-videos-Adi/Game Data/Pro Kick - Tournament/QF-1`. Runs are local in
`output/ball_warmup_spots_2026_10/` (not in git); the comparison, budgets, hand-over files,
benchmark summary and figures are in `evidence/benchmarks/ball-warmup-spots-2026-10/`. The cold
run is the budget record's (`output/ball_sweep_budget_2026_10/qf1_9000_10800`).

```bash
R=output/ball_warmup_spots_2026_10; mkdir -p $R
Q="$HOME/Desktop/Footy-videos-Adi/Game Data/Pro Kick - Tournament/QF-1"
git show feature/qf-era-calibration:product_pipeline/calibration/calibration_qf_era_camera_model.yaml > $R/calibration_qf_era_camera_model.yaml
git show feature/qf-era-calibration:product_pipeline/calibration/camera_intrinsics_qf_era.json > $R/camera_intrinsics_qf_era.json
CAL=(--left-video "$Q/cam0_2025-07-05_16-52-17.mp4" --right-video "$Q/cam1_2025-07-05_16-52-17.mp4"
     --calibration-points $R/calibration_qf_era_camera_model.yaml --camera-intrinsics $R/camera_intrinsics_qf_era.json
     --field-spec product_pipeline/calibration/field_37_25x27_75.yaml --undistort-mode fisheye --fisheye-balance 0.0)
export DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=product_pipeline/src
T=(caffeinate -i .vision/bin/python -m product_pipeline.research.ball_sweep_budget)
S=(--weights models/ball-rfdetr-base-phase2i.pth --start 9000 --frames 1800)

# 1. QF-1: the slice 9000-10800 after each warm-up, both cameras (a camera per process)
for camera in left right; do
  $T track --camera $camera "${CAL[@]}" "${S[@]}" --warm-up-frames 960 --output-dir $R/qf1_tracked_warmup_960
  $T track --camera $camera "${CAL[@]}" "${S[@]}" --warm-up-frames 120 --survey-frames 960 --output-dir $R/qf1_survey_warmup
  $T track --camera $camera "${CAL[@]}" "${S[@]}" --warm-up-frames 120 --survey-frames 960 --survey-global-tiles \
    --output-dir $R/qf1_survey_global_warmup
  $T survey --camera $camera "${CAL[@]}" --weights models/ball-rfdetr-base-phase2i.pth --start 3600 --end 4560 \
    --out $R/qf1_seed_spots/static_spots_$camera.json
  $T track --camera $camera "${CAL[@]}" "${S[@]}" --warm-up-frames 120 \
    --seed-static-spots "$R/qf1_seed_spots/static_spots_{camera}.json" --output-dir $R/qf1_seeded_warmup
done

# 2. price each run (budget.json) and set them side by side
for run in qf1_tracked_warmup_960 qf1_survey_warmup qf1_survey_global_warmup qf1_seeded_warmup; do
  $T analyze "${CAL[@]}" --run-dir $R/$run --no-figures
done
$T warm-up-compare --run cold=output/ball_sweep_budget_2026_10/qf1_9000_10800 --run tracked960=$R/qf1_tracked_warmup_960 \
  --run survey=$R/qf1_survey_warmup --run survey_global=$R/qf1_survey_global_warmup --run handover=$R/qf1_seeded_warmup \
  --junk left=1011,217 --junk left=1770,670 --junk right=1713,297 --out $R/qf1_warmup_compare.json \
  --figure $R/qf1_warmup_compare.png --video "left=$Q/cam0_2025-07-05_16-52-17.mp4" \
  --video "right=$Q/cam1_2025-07-05_16-52-17.mp4" --positions-figure $R/qf1_positions --positions-frame 9400

# 3. the corner object in the survey's tiles and the global sweep's
.vision/bin/python evidence/benchmarks/ball-warmup-spots-2026-10/corner_object_probe.py 8550 8640 8730 8850 8970 9030 9300

# 4. benchmark: hand-over files from the 960 source frames before each clip (sources and start frames S in
#    pb_v2_handover_spots/clip_sources.json; cam0 = left, cam1 = right; night clips: --no-field-of-play)
M=data_output/ball_track_v2_runs/field_of_play_masks_2026_10_12
$T survey --camera left --video "<source of the clip>" --start $((S - 960)) --end $S --field-of-play-mask $M/<clip>.npz \
  --global-tiles --weights models/ball-rfdetr-base-phase2i.pth --out $R/pb_v2_seeds_global/<clip>.json
# the baseline is the run of record, copied as in BALL_SWEEP_BUDGET_2026_10.md step 4, into $R/pb_v2_ab_global/baseline
CONFIG=product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json
caffeinate -i .vision/bin/python -m product_pipeline.research.ab_ball_track_v2_paired_benchmark \
  --baseline-config $CONFIG --candidate-config $CONFIG --field-of-play-masks $M \
  --candidate-static-spots $R/pb_v2_seeds_global --output-root $R/pb_v2_ab_global

# 5. today's warm-up before the anchor clip: does it learn the kick-off ball?
G="$HOME/Desktop/Footy-videos-Adi/Game Data/Tournament-ProKick-26th Jan-2026-1/Game-1"
$T track --camera left --left-video "$G/cam0_2026-01-19_18-59-13.mp4" --right-video "$G/cam1_2026-01-19_18-59-13.mp4" \
  --calibration-points product_pipeline/calibration/calibration_game4_pose_recovered.yaml \
  --camera-intrinsics product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json \
  --field-spec product_pipeline/calibration/field_37_25x27_75.yaml --undistort-mode fisheye --fisheye-balance 0.0 \
  --weights models/ball-rfdetr-base-phase2i.pth --start 3150 --frames 150 --warm-up-frames 960 \
  --output-dir $R/anchor_jan19_tracked_warmup_960
```

Step 4 ran clip by clip; clips whose hand-over file holds no spot were not tracked again (their
candidate is the baseline: an empty hand-over re-run of `jan19_g2_cam1` gave annotations byte-identical
to the run of record), and both anchor clips' candidates come from the full-frame survey's hand-over,
whose spots lie within 0.4 px of the global survey's (`pb_v2_ab_global/candidate/PROVENANCE.md`).

The pitch guard and the whole-match check (same variables; code at 9b4e2d4 for the Mac runs, db1acc4 on
the T4s; runs in `$R/qf1_survey_global_guard_warmup`, `$R/pb_v2_ab_guard`, `$R/whole_match`; summaries,
chunk metas, the Modal logs and figures in `evidence/benchmarks/ball-warmup-spots-2026-10/`):

```bash
# 6. QF-1 9000-10800 with the guard, both cameras, then price it and compare (ball_*.json frame by frame)
for camera in left right; do
  $T track --camera $camera "${CAL[@]}" "${S[@]}" --warm-up-frames 120 --survey-frames 960 --survey-global-tiles \
    --warm-up-pitch-guard-m 0.5 --output-dir $R/qf1_survey_global_guard_warmup
done
$T analyze "${CAL[@]}" --run-dir $R/qf1_survey_global_guard_warmup --no-figures

# 7. benchmark with the guard: masks of the pitch + 0.5 m on a 2-px grid, with the calibrations of the 3-m masks
#    (field_of_play_masks_2026_10_12/README.md; no night masks), then the A/B (baseline: the run of record, copied)
for clip in anchor_jan19_cam0 anchor_jan19_cam1 jan19_g2_cam0 jan19_g2_cam1 qf1_cam0 qf1_cam1 prokick_game1_cam0 prokick_game1_cam1; do
  case $clip in anchor_jan19*|jan19_g2*) cal=calibration_game4_pose_recovered.yaml;; *) cal=calibration_qf1_fisheye.yaml;; esac
  case $clip in *cam0) cam=left_camera;; *) cam=right_camera;; esac
  .vision/bin/python -m product_pipeline.research.build_field_of_play_mask --calibration-points product_pipeline/calibration/$cal \
    --camera $cam --camera-intrinsics product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json \
    --video data/test_videos/paired_benchmark_v2/$clip.mp4 --frame 300 --margin-m 0.5 --cell-px 2 \
    --out $R/pb_v2_pitch_guard_masks/$clip.npz --preview $R/pb_v2_pitch_guard_masks/$clip.jpg
done
caffeinate -i .vision/bin/python -m product_pipeline.research.ab_ball_track_v2_paired_benchmark \
  --baseline-config $CONFIG --candidate-config $CONFIG --field-of-play-masks $M \
  --candidate-static-spots $R/pb_v2_seeds_global --candidate-pitch-guard-masks $R/pb_v2_pitch_guard_masks \
  --output-root $R/pb_v2_ab_guard --clip anchor_jan19_cam0 --clip anchor_jan19_cam1 --clip qf1_cam0 --clip qf1_cam1
# (the other six candidates copied as pb_v2_ab_guard/candidate/PROVENANCE.md says; then re-run with no --clip to score all)

# 8. the whole match on T4s (Modal; inputs on the skillytics-bench volume as deploy/gpu/cloud_tests/README.md says)
git ls-files -co --exclude-standard product_pipeline scripts requirements.txt ruff.toml | grep -v __pycache__ \
  | tar -czf code_warmup_guard.tar.gz -T -
modal volume put skillytics-bench code_warmup_guard.tar.gz /code_warmup_guard.tar.gz
B=(--game qf1 --chunks 10 --no-whole --no-finish --players mock --code code_warmup_guard.tar.gz)
modal run --detach deploy/gpu/cloud_tests/chunked_match.py "${B[@]}" --tag qf1_10chunks_ball_track
modal run --detach deploy/gpu/cloud_tests/chunked_match.py "${B[@]}" --tag qf1_10chunks_ball_survey_global_guard \
  --chunk-args "--ball-warm-up survey-global --ball-warm-up-pitch-guard-m 0.5"
modal volume get skillytics-bench /chunked/qf1_10chunks_ball_track $R/whole_match/track
modal volume get skillytics-bench /chunked/qf1_10chunks_ball_survey_global_guard $R/whole_match/survey_global_guard
.vision/bin/python evidence/benchmarks/ball-warmup-spots-2026-10/whole_match_qf1_t4/compare_whole_match.py \
  $R/whole_match/track/qf1_10chunks_ball_track $R/whole_match/survey_global_guard/qf1_10chunks_ball_survey_global_guard

# 9. the guard alone at two boundaries (Mac, left camera): survey-global with and without it, and today's warm-up
for s in 17760 22200; do
  $T track --camera left "${CAL[@]}" --weights models/ball-rfdetr-base-phase2i.pth --start $s --frames 960 \
    --warm-up-frames 120 --survey-frames 960 --survey-global-tiles --warm-up-pitch-guard-m 0.5 --output-dir $R/whole_match/heads_mac/c${s}_guard
  $T track --camera left "${CAL[@]}" --weights models/ball-rfdetr-base-phase2i.pth --start $s --frames 960 \
    --warm-up-frames 120 --survey-frames 960 --survey-global-tiles --output-dir $R/whole_match/heads_mac/c${s}_noguard
  $T track --camera left "${CAL[@]}" --weights models/ball-rfdetr-base-phase2i.pth --start $s --frames 960 \
    --warm-up-frames 960 --output-dir $R/whole_match/heads_mac/c${s}_track
done
```

The confirm guard (same variables; code at 3169866; runs in `$R/qf1_survey_global_confirm_warmup`,
`$R/pb_v2_ab_confirm`, `$R/whole_match/heads_mac/c22200_confirm`, `$R/anchor_jan19_*`; `confirm_guard.sh` and
`pb_v2_ab_confirm/run_candidate.sh` there are these commands; comparisons and figure in
`evidence/benchmarks/ball-warmup-spots-2026-10/confirm_guard/`):

```bash
E=evidence/benchmarks/ball-warmup-spots-2026-10/confirm_guard
# 10. QF-1 9000-10800 with the confirm guard, both cameras; price it; compare with today's warm-up frame by frame
for camera in left right; do
  $T track --camera $camera "${CAL[@]}" "${S[@]}" --warm-up-frames 120 --survey-frames 960 --survey-global-tiles \
    --warm-up-confirm-frames 120 --output-dir $R/qf1_survey_global_confirm_warmup
done
$T analyze "${CAL[@]}" --run-dir $R/qf1_survey_global_confirm_warmup --no-figures
.vision/bin/python $E/compare_slices.py $R/qf1_tracked_warmup_960 $R/qf1_survey_global_confirm_warmup left --junk 1011,217 --junk 1770,670
.vision/bin/python $E/compare_slices.py $R/qf1_tracked_warmup_960 $R/qf1_survey_global_confirm_warmup right --junk 1713,297

# 11. benchmark with the confirm guard: baseline the run of record (copied from pb_v2_ab_guard/baseline), the five
#     clips with nothing to hand over copied from pb_v2_ab_global/candidate; then re-run with no --clip to score all
caffeinate -i .vision/bin/python -m product_pipeline.research.ab_ball_track_v2_paired_benchmark \
  --baseline-config $CONFIG --candidate-config $CONFIG --field-of-play-masks $M \
  --candidate-static-spots $R/pb_v2_seeds_global --candidate-confirm-frames 120 --output-root $R/pb_v2_ab_confirm \
  --clip anchor_jan19_cam0 --clip anchor_jan19_cam1 --clip qf1_cam0 --clip qf1_cam1 --clip night_cam1

# 12. boundary 5 with the confirm guard (Mac, left camera), against step 9's runs
$T track --camera left "${CAL[@]}" --weights models/ball-rfdetr-base-phase2i.pth --start 22200 --frames 960 \
  --warm-up-frames 120 --survey-frames 960 --survey-global-tiles --warm-up-confirm-frames 120 \
  --output-dir $R/whole_match/heads_mac/c22200_confirm
.vision/bin/python $E/compare_slices.py $R/whole_match/heads_mac/c22200_noguard $R/whole_match/heads_mac/c22200_confirm left --junk 1444,1044

# 13. the anchor clip as a real slice (Jan-19 Game-1, step 5's calibration), both cameras; step 5 ran today's on the left
J=(--left-video "$G/cam0_2026-01-19_18-59-13.mp4" --right-video "$G/cam1_2026-01-19_18-59-13.mp4"
   --calibration-points product_pipeline/calibration/calibration_game4_pose_recovered.yaml
   --camera-intrinsics product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json
   --field-spec product_pipeline/calibration/field_37_25x27_75.yaml --undistort-mode fisheye --fisheye-balance 0.0
   --weights models/ball-rfdetr-base-phase2i.pth --start 3150 --frames 150)
for camera in left right; do
  $T track --camera $camera "${J[@]}" --warm-up-frames 120 --survey-frames 960 --survey-global-tiles \
    --output-dir $R/anchor_jan19_survey_global
  $T track --camera $camera "${J[@]}" --warm-up-frames 120 --survey-frames 960 --survey-global-tiles \
    --warm-up-confirm-frames 120 --output-dir $R/anchor_jan19_survey_global_confirm
done
$T track --camera right "${J[@]}" --warm-up-frames 960 --output-dir $R/anchor_jan19_tracked_warmup_960
.vision/bin/python $E/anchor_real_slice.py $R $E/anchor_real_slice_check.json $E/anchor_real_slice.png
```
