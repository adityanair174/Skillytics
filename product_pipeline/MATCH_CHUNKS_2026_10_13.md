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
  each tracker reaches the chunk's first frame in the state a whole run would be in.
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

### Goal-zone links within 5 minutes (added the same day)

New identity setting `goal_zone_link_max_gap_s`, default **300 s**: goal-zone links only between
records at most 5 minutes apart. Measured against the unbounded rule:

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
- On a real full match it drops links between moments more than 5 minutes apart: unmeasured,
  because no full match has identity ground truth, but those are the links most likely to join
  two people who took turns in goal (keepers rotate in these games), on appearance alone.
- For reference, today's identity code scores **0.930 approximate IDF1** on the Game 4 ground truth
  (28 identity switches, 1 cross-camera conflict), against 0.771 for the July product run (v4).

## A 60-min match (T4, 4 CPUs; projected from the practice's per-frame costs)

| | Wall time | GPU time |
|---|---|---|
| Whole on one GPU | ~9.7 h | ~9.7 h |
| 12 chunks of 5 min + finish | ~3.6 h (chunks ~37 min, finish ~3 h) | ~10.4 h |

This table predates the identity work above. It took the identity stage as linear (81 min); it
grows with the square of the match length instead (about 3 h on its own), until the speedups
above brought it to minutes. The finish's long step is now the renders: 461 s on the 4.9-min
practice, so about 1.5 h for a 60-min match on one machine. Next:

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
```

Outputs on the `skillytics-bench` volume under `/chunked/4chunks/{whole,chunks,bundle,game}`; the
stitching report is `bundle/match_chunks.json`.
