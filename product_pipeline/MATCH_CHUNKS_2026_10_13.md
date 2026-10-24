# Splitting a match across GPUs (2026-10-13)

`gpu/match_chunks.py` splits a match into time chunks that track on separate GPUs, stitches them
back together, and hands the result to `run_game --reuse-detections-from` for the whole-match
stages. Commands: README, "Splitting a match across GPUs".

## Why

A 60-min two-camera match takes about 9-10 h on one T4 with the gpu profile, and one GPU is held
back by per-frame tracking logic, not by its own speed (`GPU_COMPUTE_PROFILE_2026_10_13.md`). The
work that scales with match length (player detection and tracking, ball tracking) can run on as
many GPUs as there are chunks.

## How it works

- **Chunks.** Boundaries fall every 120 frames, so the player detector batches the same 8
  frames as a whole run and the ball tracker's 30-frame surveys keep their rhythm; frames keep
  their index in the whole video. OpenCV seeks frame-exactly on these MP4s (checked at four
  points of both practice videos; a seek that lands elsewhere raises).
- **Warm-ups.** A chunk starts tracking players 120 frames early (longer than a lost track is
  kept, 90 frames) and the ball 960 frames early (longer than the 30-s static-spot rule), so that
  each tracker reaches the chunk's first frame in the state a whole run would be in. On trial,
  opt-in (`chunk --ball-warm-up survey`, or `seeded` with `--ball-static-spots`): the ball tracker
  learns the static spots from surveys alone, or is handed them, and tracks only the last 120
  warm-up frames (`BALL_WARMUP_SPOTS_2026_10.md`).
- **Stitching (`merge`, CPU, seconds).** Player tracks are linked across each boundary by the
  detections both chunks reported in the warm-up frames (identical boxes, at least 3 shared
  frames, one to one), and ids are numbered as one whole run numbers them. Ball frames are joined,
  positions on spots any chunk learned to be static are dropped across the whole match, and each
  chunk's ball track numbers move to their own range.
- **Finish.** `run_game --reuse-detections-from bundle` (without `--ball-weights`, which it now
  refuses for a stitched bundle) runs identity, statistics and renders over the whole match.

On synthetic video a 3-chunk run stitches back to exactly the whole-video run, track ids included
(`tests/test_match_chunks.py`).

## Check: the 4.9-min Pro Kick practice, whole on one T4 against 4 chunks on 4 T4s

Every machine a T4 with 4 CPUs capped (an AWS g4dn.xlarge), gpu profile, production ball config,
ReID identity, practice session (`deploy/gpu/cloud_tests/chunked_match.py`).

| | Whole, one T4 | 4 chunks + finish |
|---|---|---|
| Player detection + tracking | 296 s | 91-99 s per chunk |
| Ball tracking | 1,639 s | 378-722 s per chunk |
| Stitching | - | 9 s |
| Identity (ReID) | 397 s | 390 s (finish) |
| Renders | 461 s | 458 s (finish) |
| **Wall time** | **47.5 min** | **29.8 min** (slowest chunk 13.8 min, finish 15.2 min) |
| GPU time | 47.5 min | 57 min |

Results:

- **Players:** 9 confirmed players of 23 tracks in both. Distances identical for 7 of the 9; the
  other two 121.0 / 117.9 m against 118.0 / 114.4 m (3%). Detection boxes are identical in
  8,801 / 8,806 (left) and 8,790 / 8,806 (right) frames, and 98.6% (left) / 99.98% (right) of
  the chunked rows sit on the track that holds them in the whole run.
- **Ball:** shown in 6,467 against 6,497 of 8,806 frames (0.5% fewer).
- **How much of the difference is chunking.** Chunk 0 tracks frames 0-2,279 exactly as the whole
  run does (no warm-up, no stitching), so its differences come from the two runs being on
  different machines: there the per-camera ball tracks disagree on whether the ball is seen in
  0.9% (left) and 9.4% (right) of frames. In the stitched chunks 1-3: 0.8% and 4.0%. Chunking adds
  no difference beyond what two GPU machines already produce. The right camera's 9.4% in the
  first 76 s is itself a finding: the ball tracker follows its own past detections, so tiny
  numeric differences between machines grow into different tracks for a while.

Costs of chunking: every chunk loads its models and warms up, so GPU time grows (here +20%: the
960-frame ball warm-up is up to half again of a 76-s chunk's ball work; on a 5-min chunk it is
11%). Ball tracking time also varies with play (378-722 s for equal chunks), so the slowest chunk
sets the pace.

## Identity in the chunks (added the same day)

With ReID identity a chunk also stores an appearance feature for every tracked person box it
reports (`gpu/identity_features.py`, keyed by frame and box: a chunk cannot know where in a stitched
track its boxes fall), and `merge` joins the stores into the bundle. The identity stage then takes
exactly the boxes it would have sampled (every 3rd box of each track) from the store instead of
reading the video, and does not even load the appearance model. On synthetic video the stored
features are bit-identical to the video pass's, and the identity result is identical.

Same practice, 4 chunks (against the 4-chunk run above; the whole run is unchanged):

| | Before | Features in the chunks |
|---|---|---|
| Chunk (slowest) | 830 s | 796 s (features 86-93 s per chunk) |
| Finish | 909 s (identity 390 s) | 619 s (identity 111 s) |
| **Wall time** | **29.8 min** | **24.6 min** |

The identity outcome is the same as reading the video in the finish: 96 identities, 29 merge
clusters, the same splits (left 107 tracks into 1,018 pieces, right 175 into 1,630), the same 9
confirmed players and distances.

**What the remaining 111 s are, and why they matter.** Profiled locally (94 s): about 80 s are
comparisons of every pair of track pieces, mostly `_candidate_pairs` (3.6 million pairs from the
2,648 pieces, each computing an appearance distance and re-normalising both vectors in Python),
`_merge_clusters`, `_geometry_strong_pairs`, the duplicate-fragment check and the physics filter.
Pairs grow with the square of the match length: a 60-min match has about 12 times the pieces and
144 times the pairs, so identity alone would take about 3 h on one machine, chunking or not. The
projections below assumed it grows linearly; that was wrong. Making these comparisons fast with
identical results (cheap time checks first, distances from precomputed norms, a vectorised
pre-filter before the exact per-pair checks) is the next step.

## Identity at full-match size (added the same day)

The pairwise steps were rewritten to give the same output with far fewer comparisons; the identity
stage's full output on the practice bundle is byte-identical before and after (a 396 MB JSON
fingerprint), and randomised tests check the new pair finder against the original:

- **Candidate pairs** (`_feasible_candidate_pairs`): the physics filter rejects every same-camera
  pair more than 12 s apart, so those are only counted (one matrix product per camera; pairs within
  0.001 of the appearance threshold re-decided with the exact per-pair distance); every other pair
  gets the original per-pair checks, with each record's norm computed once. Cross-camera pairs are
  compared only when their field-frame spans overlap. Practice: 24.4 s -> 1.7 s.
- **Cluster merging**: a cluster's frames are kept as runs, and the overlap test stops at the
  2nd shared frame instead of intersecting two whole players' frame sets.
- **Geometry links**: only records whose spans overlap by the required 50 frames are compared.
- **Handoff trim**: outgoing tracks are looked up by end frame instead of trying every track.

Practice identity stage: 58 s -> 15.6 s. A synthetic 60-min match (the practice repeated 12 times
in time: 105,672 frames per camera) takes **11.7 min** instead of the ~3 h the old comparisons
would need. What remains is one rule whose output itself grows with the square of the match
length: **goal-zone links** (`_goal_zone_link_pairs`) pair every two records from different
cameras that dwell in the same goal zone with close appearance, however far apart in time. On the
practice 60% of records dwell in a goal zone, so the synthetic match produced 21.5 million such
pairs: 230 s to generate, about 60 s to de-duplicate and sort, and most of the merge's 210 s. Every
other step together takes about 3 min. Bounding that rule (for example to records within a time
window of each other) would change identity results, so it needs the identity GT before it ships.

### Goal-zone links within 5 minutes (added the same day; default off since 2026-10-14)

New identity setting `goal_zone_link_max_gap_s`: goal-zone links only between records at most that
many seconds apart. It shipped with a 300-s default; after the QF-1 measurement below (a third of
the boxes regrouped for 7 s saved) the default went back to no limit (`null`) on 2026-10-14
(adityanair174), and the window stays available as a setting. Measured against the unbounded rule:

| Check | 30 s | 60 s | 120 s | 300 s |
|---|---|---|---|---|
| Game 4 identity ground truth (90 s; unbounded IDF1 0.930, 28 switches) | 0.929, 30 switches | identical | (cannot differ on a 90-s clip) | identical |
| Pro Kick practice (4.9 min, no GT): player boxes grouped as before | 85% | 84-86% | 87-91% | **100%** |

- 5 minutes changes no identity on any clip we have (all are 5 minutes or shorter): the practice
  identity output is byte-identical to the unbounded rule's apart from the new setting itself.
  Shorter windows change who is who on the practice, which has no ground truth to say whether for
  better or worse, so they are not used.
- On the synthetic 60-min match the identity stage takes **6.3 min instead of 11.7** (peak
  memory 9.7 GB).
- **On a real full match it matters (measured later, QF-1 below):** a third of the player boxes are
  grouped differently from the unbounded rule, for 7 s saved. Which grouping is right is unknown (no
  full-match ground truth); the unbounded rule is the one the Game 4 ground truth scored. The
  synthetic match exaggerated the cost: practice players stand in the goal areas far more than
  match players do.
- For reference, today's identity code scores **0.930 approximate IDF1** on the Game 4 ground truth
  (28 identity switches, 1 cross-camera conflict), against 0.771 for the July product run (v4).

## A real match: QF-1 (24.4 min) on 10 GPUs (2026-10-13)

Pro Kick QF-1 (2025-07-05, 43,969 frames per camera) with the QF-era calibration
(`calibration/QF_ERA_CAMERA_MODEL_2026_10_13.md`), split into 10 chunks of 4,440 frames (2.5 min)
on 10 T4s with 4 CPUs each, then joined and finished on one more T4. Production settings, ReID
identity, match session; team detection skipped (no team seeds: the first pass of the match flow).
`deploy/gpu/cloud_tests/chunked_match.py --game qf1 --chunks 10 --no-whole`.

| Step | Wall time | Notes |
|---|---|---|
| Upload of both videos from the Mac (2.6 GB) | 6.8 min | before the run; ~50 Mbps |
| 10 chunks at once | **37.5 min** | each 24-37 min: ball tracking 18-31 min (80% of chunk time), player detection 2.5 min, identity features 3.5 min |
| Join (`merge`) | 0.7 min | |
| Finish: videos | **41.3 min** | field map 27.0 min, camera overlays 14.3 min |
| Finish: identity | 4.0 min | 696 identities from 13,650 track pieces |
| Finish: the rest | 5.1 min | setup, projection, distances, statistics |
| **Total after the upload** | **90.8 min** | |

GPU time 6.1 h (chunks 5.2 h, finish 0.85 h); Modal charged $5.92 (credit). Outputs: ball found in
73% of frames (both cameras together), 77% of player positions with full calibration support.

What it says about a 60-min match:

- **Chunks:** with the same 2.5-min chunks (24 GPUs) they still take about 37 min, and ball
  tracking is most of it. A real match tracks the ball much more slowly than the practice did
  (0.29 s per frame of both cameras, warm-ups included, against 0.19 s for the practice's whole
  run), presumably because the ball is in play far more of the time.
- **Videos:** about 100 min on one machine. They must be split across machines or cut to the ones
  the app shows.
- **GPU time and cost:** about 15 GPU-hours, so about $8.60 on on-demand T4s (AWS Mumbai), about
  $3.40 on spot, about $13.50 on Modal. That is about 1.5 times the practice-based estimate.
- **Upload:** about 17 min at this upload speed, unless the cameras upload during the match.

**Goal-zone window on QF-1.** Identity run twice on the stitched bundle (CPU container), 300 s
against an unbounded window: 696 against 681 identities (83 against 68 merge clusters), 103,813
against 206,334 goal-zone link pairs, 133.5 s against 140.5 s. Box-level agreement: 66.6% purity,
66.7% coverage. On a real match the window regroups a third of the boxes and saves almost no time.
(A first attempt with `goal_zone_link_max_gap_s: null` in the config silently ran with 300 s:
`merge_identity_config` dropped every null override. Fixed: a null now reaches the identity stage
as "any gap". The unbounded run above used a 1e9-s window. Earlier comparisons were unaffected:
every clip they used was 5 minutes or shorter, where 300 s and unbounded are the same.)

## A 60-min match (projected from the practice's per-frame costs, before QF-1)

| | Wall time | GPU time |
|---|---|---|
| Whole on one GPU | ~9.7 h | ~9.7 h |
| 12 chunks of 5 min + finish | ~3.6 h (chunks ~37 min, finish ~3 h) | ~10.4 h |

Superseded by the QF-1 run above (a real match costs more ball tracking). This table also took the
identity stage as linear (81 min); it grows with the square of the match length instead (about
3 h on its own), until the speedups above brought it to minutes. Next:

1. done: identity appearance features inside the chunks (the finish no longer reads video for
   identity);
2. done: identity's pairwise comparisons scale (synthetic 60-min match: 11.7 min with identical
   results, 6.3 min with goal-zone links limited to 5 minutes);
3. split the renders across machines (each renders its stretch, then join the videos) and/or
   render only the videos the app uses;
4. run chunk jobs on several AWS GPU workers from the job queue, then the finish job.

## Reproduce

```bash
modal run --detach deploy/gpu/cloud_tests/chunked_match.py --chunks 4
modal run --detach deploy/gpu/cloud_tests/chunked_match.py --game qf1 --chunks 10 --no-whole
```

Outputs on the `skillytics-bench` volume under `/chunked/<tag>/{whole,chunks,bundle,game}` (tags
`4chunks`, `qf1_10chunks`); the stitching report is `bundle/match_chunks.json`. QF-1 needs its
videos under `/qf1_videos` and the QF-era calibration and lens file under
`/payload/output/qf_era_calibration` on the volume.
