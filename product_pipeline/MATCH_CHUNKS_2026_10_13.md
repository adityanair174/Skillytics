# Splitting a match across GPUs (2026-10-13)

`match_chunks.py` splits a match into time chunks that track on separate GPUs, stitches them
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
ReID identity, practice session (`scripts/modal_gpu/chunked_match.py`).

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

## A 60-min match (T4, 4 CPUs; projected from the practice's per-frame costs)

| | Wall time | GPU time |
|---|---|---|
| Whole on one GPU | ~9.7 h | ~9.7 h |
| 12 chunks of 5 min + finish | ~3.6 h (chunks ~37 min, finish ~3 h) | ~10.4 h |

The finish is now the bottleneck: identity and renders still run over the whole match on one
machine (81 + 94 min of the ~3 h). Next:

1. compute the identity appearance features inside the chunks, which already decode every frame
   (`split_tracklets` and the merge already take precomputed features), leaving the finish only
   the identity logic;
2. split the renders across machines (each renders its stretch, then join the videos) and/or
   render only the videos the app uses;
3. run chunk jobs on several AWS GPU workers from the job queue, then the finish job.

With 1 and 2 the finish should take minutes, and a 60-min match about 40-45 min on 12 GPUs.

## Reproduce

```bash
modal run --detach product_pipeline/scripts/modal_gpu/chunked_match.py --chunks 4
```

Outputs on the `skillytics-bench` volume under `/chunked/4chunks/{whole,chunks,bundle,game}`; the
stitching report is `bundle/match_chunks.json`.
