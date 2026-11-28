# Ball proposer: a small motion heatmap that tells the broad searches where to look (2026-10-30)

The RF-DETR ball model's broad searches (32-tile global sweeps, 16-tile full-frame searches) are
most of the ball tracker's GPU time (`BALL_SWEEP_BUDGET_2026_10.md`). This record builds and tests a
first-pass ball finder: a tiny network looks at the last three frames and proposes where a moving
ball is; the broad searches then run the ball model only on crops around its proposals, with an
ordinary sweep now and then as a fallback. Everything is opt-in; no tracker default changed.

## In short

- **It halves the ball model's time on the benchmark of record without losing position-checked
  recall.** On paired_benchmark_v2 (10 camera clips, Mac, priced at T4 model-call times) the
  production tracker spends 1,162 s of ball model time and the tracker with the proposer 570 s
  (2.04 times less; the broad searches 2.31 times less). Not the hoped 2-3 times on the whole: every
  proposal search still pays the GPU's smallest broad-search trace (8 images, 61 ms) however few
  crops it holds, and the local search and static-spot survey are untouched. With 2- and 4-image
  traces (estimated, not measured) it would be 2.53 times.
- **Accuracy, per camera.** The ball within 2 ball widths of the label on 81 of 133 boxed frames
  against 78 (IoU >= 0.25: 74 against 71); reports on another object 6 against 13; false sightings on
  non-visible frames 79 against 107 (-26%). Loose visible hits (any report on a frame labelled
  visible) 394 against 403 (-9): anchor_jan19_cam0, jan19_g2_cam1, night_cam0 and qf1_cam0 lose 3-4
  each, others gain up to 3. Those frames carry no box, so whether the lost reports were the ball or
  another object cannot be told; boxing them (below) settles it.
- **The network beats plain motion where it matters** (ball ranked first 44% against 22% of boxed
  frames) and holds its recall when 30-fps footage is seen at 15 or 10 fps. It is weakest on 4-6 px
  balls against the far fence.
- **Labelling is worth it, starting small**: box the benchmark's 341 visible frames that have no box
  (about 40 minutes, focus list ready); then, if the losses turn out to be far balls, about 1,200
  far-ball boxes on non-benchmark matches for training.
- **Not yet a default.** It needs that labelling, a T4 run that measures the proposer on a whole
  match (QF-1 ball tracking with the proposer against tonight's production AWS run: about 2
  T4-hours, about $1.20 on demand; not run, it needs your OK), and wiring into the live slices.

## What was built

- **Network** (`ball_proposer.py`): a four-level U-Net, 0.34 M parameters, on three stacked RGB
  frames (t-2, t-1, t) scaled to a 960-px-wide working frame whatever the recording size
  (1920x1080 and 2304x1296 become 960x544, 4056x3040 becomes 960x720). Output: a heatmap at
  stride 4 (240x136 cells); proposals are its local maxima at least 120 px apart, best first.
  7.2 GFLOP per frame, about 9% of one RF-DETR crop (at least 78 GFLOP at its 560-px input).
  Exported as TorchScript (float32 on disk; the GPU profile casts it to half on load, like the ball
  traces).
- **Tracker integration** (`ball_track_manager_v2.py`, config `proposer_*`, off by default). With
  `proposer_enabled`, the global and full-frame searches and their probation checks run the ball
  model on crops centred on the top `proposer_top_k` proposals, each the size of the replaced
  search's tiles (about 267x233 px at 1080p for a global search, 585x323 for a full-frame one), so
  the model sees the scale it would have seen. With `proposer_track_tile` the first crop is where
  the camera last had the ball (a held, new or unsure track, or a candidate on probation): a ball
  that stops moving is not proposed, but a sweep that found it must find it again to confirm it. A
  crop must lie in the region of the search it replaces (the global sweep's region for global
  searches, the frame for full-frame ones), is searched once per frame, and with the field-of-play
  filter a crop wholly off the pitch gives its place to the next proposal. Once `proposer_full_sweep_interval` frames have passed since the last ordinary broad
  search, the next one runs on every tile as before. The local search and the static-spot survey
  (which looks for objects that do not move) are unchanged. A single crop goes to the single-crop
  model, 2-8 crops to the 8-image trace on the GPU.
- **Runner**: `research.run_ball_track_v2 --ball-proposer W` and an opt-in `--log-sweeps` (the
  search log of `BALL_SWEEP_BUDGET_2026_10.md` as JSONL).
- **Research tools**: `ball_proposer_data` (training crops), `train_ball_proposer`,
  `eval_ball_proposer` (top-k recall on the benchmark, with a no-learning frame-difference
  baseline), `ball_proposer_cost` (prices two runs' search logs at T4 model-call times).
- **Candidate config**: `configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.proposer.json`
  = the production config + `proposer_enabled`, `proposer_top_k` 7, `proposer_min_score` 0.05,
  `proposer_full_sweep_interval` 15, `proposer_track_tile`.

## Training data (no new labels)

Every sample is a crop of seven consecutive working frames (t-6 .. t), so training can pick a frame
step of 1, 2 or 3 (the 30-fps footage seen at 30, 15 or 10 fps), with the ball's centre or none.

| Source | What | Train samples | Dev samples |
|---|---|---|---|
| Hand labels | `ball_detector_diverse_mining_v1`: the 289 boxed + 131 no-ball full frames behind the RF-DETR fine-tune's diverse crops (42 videos: MediaMint, practice, Night Game, Pro Kick Jul, Jan-19 G3-G5), 6 crops of each boxed frame | 1,416 ball (246 small) + 474 no ball | 306 ball + 67 no ball (MediaMint G3, practice 14 Nov, Jan-19 G5) |
| Pseudo-labels, QF-1 | tonight's AWS run (11 finished live slices, both cameras, each slice's own frames): confident detections | 9,759 ball (4,458 small) + 2,352 no ball + 321 static junk | |
| Pseudo-labels, Jan-19 G2 (420-510 s), G4 (53-143 s), QF-2 (780-870 s) | earlier local production runs | 3,107 ball + 747 no ball | QF-2: 1,209 ball + 366 no ball |

- A pseudo-label is a detection (not a prediction) scoring at least 0.35, on a track seen 15+
  frames that moves at least 30 px, with a detection of the same track a frame before or after;
  sampled every 5th (QF-1) or 2nd frame, with 2 extra crops of balls under 8 px. Static junk: crops
  on the tracker's learned static spots (spare balls, bags) without a ball. A no-ball crop keeps the
  labelled ball 96 working px outside it.
- The RF-DETR fine-tune's Roboflow crops were not used: they are single images with no source video,
  so there are no neighbouring frames for motion. Its phase2i additions come from the benchmark
  clips and are excluded below.
- The AWS QF-1 frame indices match the local QF-1 video exactly (964 detections shared with a Mac
  run of the same slice head: median 0.06 px apart).
- 20,124 samples (3.2 GB of JPEG strips, local, not in git): `output/ball_proposer_2026_11/data/v2`.

**Held out.** Each benchmark clip was located in its source video by frame matching (low-res MSE
0.1 at the match, 7-39 at the next best; cam0 and cam1 start at the same frame): anchor_jan19 = Jan-19 Game 1 at 105 s, jan19_g2 = Jan-19
Game 2 at 35 s, qf1 = QF-1 at 75 s, prokick_game1 = Pro Kick Game 1 at 75 s, night = Night Game at
540 s. Jan-19 Game 1 and Pro Kick Game 1 are not used at all (unseen matches); QF-1, Jan-19 Game 2
and the Night Game lose the clip's window plus 60 s each side. Model choices (checkpoint, k) were made
on the dev groups, never on the benchmark.

## Proposer recall on the held-out benchmark

paired_benchmark_v2 has positions only on its 133 GT-boxed frames, all labelled visible; 93 of those
balls are under 8 px (far side). A labelled ball counts as proposed at k when its centre lies inside
one of the top-k global-tile crops. Occluded frames (170 labelled) carry no box and cannot be
scored; out-of-frame frames show what the proposer fires on without a ball. These numbers are the
proposer alone (no tracker, no field-of-play filter), frame step 1 unless stated.

![Recall at k](../evidence/benchmarks/ball-proposer-2026-11/recall_at_k.png)

| 133 boxed balls | k=1 | k=2 | k=4 | k=7 | k=8 |
|---|---|---|---|---|---|
| Frame differencing (no learning) | 29 | 59 | 86 | 110 | 113 |
| Proposer v1 (10k samples, few small balls) | 46 | 63 | 80 | 94 | 98 |
| **Proposer v2 (chosen)** | **59** | **77** | **96** | **107** | **110** |
| v2 seen at 15 fps (frame step 2) | 54 | 77 | 93 | 107 | 110 |
| v2 seen at 10 fps (frame step 3) | 58 | 80 | 96 | 106 | 111 |

| Proposer v2 by split | boxed | k=1 | k=2 | k=4 | k=7 | Frame differencing k=7 |
|---|---|---|---|---|---|---|
| Night (night_cam0/1) | 45 | 20 | 25 | 36 | 41 | 41 |
| Day (Jan-19, Pro Kick Game 1, QF-1) | 88 | 39 | 52 | 60 | 66 | 69 |
| Ball under 8 px (far) | 93 | 37 | 51 | 62 | 69 | 76 |
| Ball 8 px or more (near) | 40 | 22 | 26 | 34 | 38 | 34 |
| Production reported the ball (within 2 ball widths) | 78 | 32 | 42 | 54 | 62 | 66 |
| Production missed it | 55 | 27 | 35 | 42 | 45 | 44 |

| Per camera clip (v2) | boxed | k=1 | k=2 | k=4 | k=7 |
|---|---|---|---|---|---|
| anchor_jan19_cam0 | 25 | 9 | 13 | 16 | 17 |
| anchor_jan19_cam1 | 17 | 5 | 10 | 12 | 14 |
| jan19_g2_cam0 | 7 | 6 | 7 | 7 | 7 |
| jan19_g2_cam1 | 18 | 2 | 3 | 6 | 9 |
| night_cam0 | 24 | 14 | 17 | 20 | 22 |
| night_cam1 | 21 | 6 | 8 | 16 | 19 |
| prokick_game1_cam0 | 7 | 6 | 6 | 6 | 6 |
| prokick_game1_cam1 | 3 | 1 | 3 | 3 | 3 |
| qf1_cam0 | 2 | 2 | 2 | 2 | 2 |
| qf1_cam1 | 9 | 8 | 8 | 8 | 8 |

- **The network ranks the ball first far more often than raw motion** (59 against 29 at k=1) and
  holds up on near balls, at night and at 15 and 10 fps. But at k=7-8 plain frame differencing
  catches as many balls, and more of the far ones (76 against 69 of 93): the misses are 4-6 px balls
  against the far fence, where the network's peak lands on the players nearby and the crop just
  misses the ball ([`proposals_on_benchmark.jpg`](../evidence/benchmarks/ball-proposer-2026-11/proposals_on_benchmark.jpg)).
- **Dev and benchmark disagree.** On the dev frames v2 holds the ball in its top 4 on 244 of 261
  (93%), on the benchmark 96 of 133 (72%). The benchmark's boxed frames lean on hard frames by
  construction: 83 of the 133 sit in the longest no-ball gaps of the tracker the pack was built
  from, and 70% are far balls.
- 2-3 of the 7 proposals on a typical benchmark frame sit on off-pitch frame corners (sky, fence).
  The integrated tracker skips those with the field-of-play filter (8 of the 10 clips have a pitch
  mask) and searches the next proposal instead, which the recall above does not count.
- Scores barely separate ball from no ball (median top score 0.16 on a hit, 0.13 on out-of-frame
  frames), so a score floor cannot skip searches when no ball is visible; the floor stays at 0.05.

## Integrated test: paired_benchmark_v2 per camera

Production config (`...static_spots.field_of_play.json`, the run of record) against the same config
with the proposer (`....proposer.json`, `proposer_v2.pt`), same code, weights and clips, the
production post-filter stack, field-of-play masks for all clips but the night pair (as in the run of
record). Each clip is one camera, scored on its own (ADR-0004; never fused). The production re-run
with the search log on gives exactly the run of record's boxes on all 10 clips (403 / 71 / 107), so
the log and the proposer code change nothing while the proposer is off.

| Camera clip | Visible hits (of) | Ball within 2 ball widths (boxed) | IoU >= 0.25 | On another object | False-sighting frames (of) |
|---|---|---|---|---|---|
| anchor_jan19_cam0 | 72 -> **68** (80) | 18 -> **16** (25) | 16 -> 14 | 1 -> 2 | 21 -> 15 (47) |
| anchor_jan19_cam1 | 56 -> 56 (58) | 15 -> 15 (17) | 12 -> 13 | 2 -> 1 | 17 -> 10 (54) |
| jan19_g2_cam0 | 30 -> 31 (34) | 4 -> 6 (7) | 4 -> 5 | 1 -> 0 | 6 -> 2 (56) |
| jan19_g2_cam1 | 54 -> **51** (63) | 14 -> **12** (18) | 12 -> 11 | 1 -> 0 | 2 -> 3 (18) |
| night_cam0 | 36 -> **33** (48) | 13 -> 14 (24) | 13 -> 14 | 2 -> 1 | 7 -> 7 (30) |
| night_cam1 | 13 -> 14 (26) | 9 -> 10 (21) | 9 -> 10 | 1 -> 0 | 32 -> 27 (132) |
| prokick_game1_cam0 | 35 -> 38 (41) | 2 -> 3 (7) | 2 -> 3 | 0 -> 1 | 0 -> **4** (29) |
| prokick_game1_cam1 | 17 -> 16 (18) | 0 -> 0 (3) | 0 -> 0 | 2 -> 1 | 17 -> 9 (80) |
| qf1_cam0 | 51 -> **47** (61) | 0 -> 0 (2) | 0 -> 0 | 2 -> 0 | 1 -> 2 (13) |
| qf1_cam1 | 39 -> 40 (45) | 3 -> 5 (9) | 3 -> 4 | 1 -> 0 | 4 -> 0 (53) |
| **All** | **403 -> 394** (474) | **78 -> 81** (133) | **71 -> 74** | **13 -> 6** | **107 -> 79** (512) |

Median centre error on the boxed hits 0.27 ball widths (production 0.29); 90th percentile 0.71
(production 36: production's off-ball reports).

How the integration got here, all on this benchmark (so the final numbers are not a blind test of
the integration rules; the network and k were chosen on the dev set):

1. Proposal crops anywhere in the frame (v1 network): on anchor_jan19_cam0 the tracker followed an
   object by the bottom-left corner, below the region the global sweep ever searches, for 300 frames
   (on the ball in 6 of 25 boxed frames). Fix: a crop must lie in the region of the search it replaces.
2. Global-tile-sized crops for every search, the held track's crop for held tracks only (v2 network):
   anchor_jan19_cam0 on the ball in 6 of 25 again, for two reasons: a crop replacing a full-frame
   search showed the same corner object at a scale the full-frame search never uses, and a resting
   ball found by a full sweep was never confirmed, because the next frame's search ran on motion
   proposals alone. Fix: crops take their search's tile size; the first crop of every proposal search
   is where the camera last had the ball (a candidate on probation included). The unit tests pin both
   behaviours.
3. Final (this table).

## Cost

Ball model time per camera-frame, every search priced as in `BALL_SWEEP_BUDGET_2026_10.md` (one crop
10 ms; broad searches in the smallest 8/16/24/32-image trace that holds their crops: 61/118/178/236
ms; a proposal search with nothing to search 0), plus the proposer's network calls at 2.5 ms each
(4,772 calls, 35% of frames; at 5 ms the total is 2.00 times instead of 2.04).

| Camera clip | Production (ms per frame) | With proposer | Times less | Broad searches: times less | With 2-/4-image traces (est.) |
|---|---|---|---|---|---|
| anchor_jan19_cam0 | 80.7 | 41.2 | 1.96 | 2.24 | 2.61 |
| anchor_jan19_cam1 | 82.5 | 43.2 | 1.91 | 2.11 | 2.55 |
| jan19_g2_cam0 | 85.4 | 35.8 | 2.38 | 2.83 | 3.20 |
| jan19_g2_cam1 | 55.5 | 32.5 | 1.71 | 2.04 | 2.14 |
| night_cam0 | 80.5 | 42.3 | 1.90 | 2.15 | 2.14 |
| night_cam1 | 119.5 | 55.1 | 2.17 | 2.30 | 3.42 |
| prokick_game1_cam0 | 79.4 | 40.9 | 1.94 | 2.24 | 1.94 |
| prokick_game1_cam1 | 143.3 | 65.6 | 2.18 | 2.24 | 2.73 |
| qf1_cam0 | 62.2 | 32.0 | 1.94 | 2.56 | 1.95 |
| qf1_cam1 | 72.0 | 33.6 | 2.14 | 2.70 | 2.72 |
| **All (13,496 frames)** | **86.1** | **42.2** | **2.04** | **2.31** | **2.53** |

| Search (all clips) | Production: s (searches) | With proposer: s (searches) |
|---|---|---|
| `idle_global` (no track) | 469.6 (2,467) | 240.4 (3,614) |
| `weak_track_global` | 262.3 (1,286) | 72.8 (997) |
| `held_lost_global` | 125.0 (608) | 37.6 (426) |
| `held_periodic_global` | 81.4 (388) | 26.1 (233) |
| `held_full_frame` | 43.7 (370) | 22.1 (304) |
| `cold_start_full_frame` | 35.3 (299) | 30.5 (471) |
| `survey` (rule unchanged; runs while a track is held) | 42.0 (356) | 38.5 (326) |
| `local` (rule unchanged) | 96.8 (9,677) | 88.5 (8,847) |
| proposer network | - | 11.9 (4,772 calls) |

- One broad search in ten (607 of 6,061) is still an ordinary sweep: the 15-frame fallback, and
  the first frames of a clip before the proposer has three. The idle searches grow in number because
  the tracker holds a track on fewer frames (it drops more junk); each costs about a third.
- **A whole match will gain less than these clips.** Each benchmark clip starts cold, so broad
  searches are 88% of production's ball model time here, against 70-78% in QF-1's steady state
  (`BALL_SWEEP_BUDGET_2026_10.md`). With the broad searches 2.31 times cheaper, a steady state at
  70-78% gives 1.7-1.8 times less ball model time; live slices, which start with a cold warm-up, sit
  between. In money (estimate): ball tracking is 75-80% of a match's GPU time, so 41-44% less ball
  model time is about a third of a 60-min match's 10.7 T4-hours, about $2 of $6.20 at the on-demand
  g4dn.xlarge's $0.579/h.
- Not counted: feeding the proposer (a 1080p frame to the working size, 1.5 ms of one CPU thread on
  the M5; 2304x1296 4.5 ms; 12 MP 9 ms), every frame, both cameras. On a 4-vCPU T4 machine that is
  worth checking.
- Mac wall time is not a measure here (up to five tracker processes shared the M5's GPU); for the
  record the proposer runs took 7-30 min per clip against 40-140 min for production.

## Is user labelling worth it?

Yes, in this order. The first set is cheap and helps every ball decision, not only this one.

**1. Box the benchmark's visible frames that have no box (341 frames, about 40 minutes).** Today
only 133 of the 474 frames labelled visible carry a box, and 83 of those 133 sit in the longest
no-ball gaps of the tracker the pack was built from, so position checks lean on hard frames and
per-camera differences of 1-3 frames are within noise. Boxing the rest gives 474 boxed frames on the
same clips (the benchmark of record stays the benchmark of record, ADR-0004), with the sparse,
ordinary frames that dominate a match.

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.serve_ball_track_v2_gt_labeler \
  --manifest-json data_output/ball_track_v2_gt/paired_benchmark_v2/manifest.json \
  --focus-json evidence/benchmarks/ball-proposer-2026-11/label_focus_visible_unboxed.json
```

Open http://127.0.0.1:8790 and draw a box on each listed frame (anchor_jan19 96, jan19_g2 72,
qf1 95, prokick_game1 49, night 29). In phase 2i, 146 boxes took about 15 minutes. It settles: whether
the proposer's per-camera losses above are real or noise, and the proposer's recall on ordinary
frames rather than on gaps. Re-score without re-tracking (step 5 of Reproduce, and
`eval_ball_proposer` for recall).

**2. Then, only if set 1 confirms that the losses are far balls: dense far-ball labels for
training (about 1,200 boxes, 2 hours).** The proposer's misses are 4-6 px balls against the far
fence, and pseudo-labels cannot teach those, because they come from the tracker that misses them.
Matches not in the benchmark: Jan-19 Game 3 and Game 5 (the anchor clips' ground and pose, daylight),
QF-2 (the QF-era cameras) and the Night Game outside 480-645 s (the benchmark clip and its margin). Per match and camera, 5 windows of
2 s where the ball is in the far third of the frame (the earlier production runs' no-ball gaps on
that side are a good place to look), every second frame boxed: 30 boxes per window, about 1,200 in
all. Cut each window as a clip, build a pack with `bootstrap_ball_track_v2_gt_pack` and label it with
the same labeller; `ball_proposer_data` takes a pack's labels as a `kind: gt` source (boxed frames as
balls, out-of-frame frames as negatives). It
settles: whether far-ball recall at 4 crops can reach the near-ball level (34 of 40 at k=4 here),
which is what would let the proposer search fewer crops and run in a 4-image trace.

**3. When the ground test picks a recording format: 200 boxed frames per camera from one match in
that format**, as a held-out check. The proposer scales every format to the same 960-px working
frame and holds its recall when 30-fps footage is seen at 15 or 10 fps, but it has never seen real
2304x1296 or 12-MP frames (their noise, blur and compression differ).

Not worth labelling: occluded frames (the proposer cannot see an occluded ball and the local search
already covers them), and more QF-1 (68% of the training samples already).

## Limits

- The proposer's T4 time is estimated, not measured: 7.2 GFLOP against at least 78 GFLOP for one
  RF-DETR crop (10 ms on a T4) suggests about 1 ms; on the Mac GPU it took 0.25 times an RF-DETR crop
  side by side (contended), which suggests 2.5 ms. The cost tables price it at 2.5 ms.
- Model time is priced at the T4 trace times of `BALL_SWEEP_BUDGET_2026_10.md`; the Mac runs'
  wall times are not comparable (the Mac ran up to five tracker processes at once).
- 133 boxed frames on 10 clips; per-clip counts are small (qf1_cam0 has 2). No ground truth for
  the occluded frames' positions.
- Pseudo-labels come from the tracker the proposer is meant to speed up, so the proposer learns
  where the RF-DETR model already finds balls; QF-1 is 68% of the training samples.
- Mac numerics (MPS); tracks differ in detail on a T4 (`GPU_COMPUTE_PROFILE_2026_10_13.md`).

## Reproduce

From the repo root (main checkout: data, models and output are local), the `.vision` venv, code at
this branch. Runs, samples and checkpoints are local in `output/ball_proposer_2026_11/` (not in
git); specs, dev labels, recall summaries, training histories and figures are in
`evidence/benchmarks/ball-proposer-2026-11/`.

```bash
export DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=product_pipeline/src
O=output/ball_proposer_2026_11; E=evidence/benchmarks/ball-proposer-2026-11
G="$HOME/Desktop/Footy-videos-Adi/Game Data"; V=data/test_videos/paired_benchmark_v2

# 0. where each benchmark clip was cut from (gives the exclusion windows in the specs)
.vision/bin/python -m product_pipeline.research.ball_proposer_data locate \
  --clip $V/qf1_cam0.mp4 --source "$G/Pro Kick - Tournament/QF-1/cam0_2025-07-05_16-52-17.mp4"

# 1. QF-1 pseudo-labels from the AWS run (slices 1-4, 6-8, 10, 11, 13, 14)
for s in 0001 0002 0003 0004 0006 0007 0008 0010 0011 0013 0014; do for f in chunk ball_left ball_right; do
  aws s3 cp s3://skillytics-data-202059356538-aps1/matches/prokick-qf/2025-07-05_16-52-17_qf1/live/slices/slice_$s/$f.json \
    $O/aws_qf1_slices/slice_$s/$f.json; done; done

# 2. training samples (about 15 min, 5 processes) and training (14 epochs, about 1 h on an M5 shared with other runs)
.vision/bin/python -m product_pipeline.research.ball_proposer_data build --spec $E/dataset_spec_v2.json --out $O/data/v2 --workers 5
.vision/bin/python -m product_pipeline.research.train_ball_proposer --data $O/data/v2 --out $O/train_v2 --epochs 14
.vision/bin/python -c "from product_pipeline.ball_proposer import export_torchscript as e; e('$O/train_v2/best.pth', '$O/train_v2/proposer_v2.pt')"
# proposer_v2.pt sha256 fcb0f24c4fed5c7da97d388c487523554155081d8f0962aca479ed9589301de9

# 3. proposer recall: benchmark (frame step 1, 2, 3; the frame-difference baseline) and dev
.vision/bin/python -m product_pipeline.research.eval_ball_proposer --weights $O/train_v2/proposer_v2.pt --device mps \
  --frame-step 1 --out $O/recall/v2_benchmark_step1.json
.vision/bin/python -m product_pipeline.research.eval_ball_proposer --method diff --out $O/recall/diff_baseline.json
.vision/bin/python -m product_pipeline.research.eval_ball_proposer --weights $O/train_v2/proposer_v2.pt --device mps \
  --video-root $O/dev_eval/videos --gt-root $E/dev_gt --production-coco '' --out $O/dev_eval/v2_best.json
#   ($O/dev_eval/videos/<clip>.mp4 are links to the source videos listed in $E/dev_gt/videos.txt)

# 4. the benchmark of record, per camera clip: production (baseline) and production + proposer (candidate)
M=data_output/ball_track_v2_runs/field_of_play_masks_2026_10_12
for clip in anchor_jan19_cam0 anchor_jan19_cam1 jan19_g2_cam0 jan19_g2_cam1 night_cam0 night_cam1 \
            prokick_game1_cam0 prokick_game1_cam1 qf1_cam0 qf1_cam1; do
  [ -f $M/$clip.npz ] && F=(--field-of-play-mask $M/$clip.npz) || F=(--config-override field_of_play_filter_enabled=false)
  for v in baseline candidate; do
    C=product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json
    P=(); [ $v = candidate ] && C=${C%.json}.proposer.json && P=(--ball-proposer $O/train_v2/proposer_v2.pt)
    caffeinate -i .vision/bin/python -m product_pipeline.research.run_ball_track_v2 --input-video $V/$clip.mp4 \
      --weights models/ball-rfdetr-base-phase2i.pth --config-json $C "${P[@]}" "${F[@]}" \
      --output-dir $O/ab_v2/$v/$clip --run-tag $v --no-annotated-video --log-sweeps
  done
done

# 5. score (post-filter stack + GT; the runs exist, so nothing is re-tracked) and price
.vision/bin/python -m product_pipeline.research.ab_ball_track_v2_paired_benchmark --output-root $O/ab_v2 \
  --baseline-config product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json \
  --candidate-config product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.proposer.json
.vision/bin/python -m product_pipeline.research.ball_proposer_cost --runs-root $O/ab_v2 --proposer-ms 2.5 --out $O/ab_v2/cost.json
```
