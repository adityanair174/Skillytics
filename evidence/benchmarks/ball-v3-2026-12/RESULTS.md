# Ball tracker V3: results log

Every tuning step and every benchmark look, in order, whether or not it helped
(see `PREREGISTRATION.md`). Benchmark looks used: **3 of 3** (the benchmark is spent; v3.2 FAILS R1).
Colab run (R4-R6, 13 Dec): **R4 FAILS, R5 passes, R6 FAILS**. V3 stays opt-in (`--ball-tracker v3`).
Fixes (solver 1.3.0, proposer input on the GPU, 13 Dec): development checks pass; **round 2** (fresh clips, one
look, a T4 timing) signed off by the owner 13 Dec. **R6 passes** (T4: proposer 5.6 ms a frame). **One look: R1 FAILS (one clip), R2 passes, R3 FAILS; V3 stays opt-in.**
**Round 3** (solver 1.4.0, new clips, signed off 16 Dec), one look 18 Dec: **R1 FAILS (one clip), R2 passes, R3 FAILS.
Stop rule: V3 stays opt-in through the pilot; V2 with the stuck retry stays the default.**
**Whole-match check on QF-2** (signed off 18 Dec, after the owner asked to switch): every slice runs, not stuck,
coverage and possession hold, but **M4 FAILS** (team A touches -23.4% on the labelled window). V3 stays opt-in.
**Owner decision (18 Dec): V3 on the pilot grounds anyway**, against R1, R3 and M4 (ADR-0012; last section).

## Stage 1 candidate cache (`candidates_v1`)

`research/ball_v3_candidates`, phase2i weights, proposer v2, production config's crop geometry and size
gates, field-of-play mask where one exists; Mac, 4 processes sharing the GPU (about 2 s a frame each; Mac
speed, not the R6 price). Output: `output/ball_v3_2026_12/candidates_v1/<clip>.json.gz`.

| Clip | Crops/frame | Candidates/frame |
|---|---|---|
| qf2_cam0_780s_90s (tuning) | 9.4 | 2.63 |
| qf2_cam1_780s_90s (tuning) | 9.4 | 2.53 |
| anchor_jan19_cam0 | 7.9 | 2.47 |
| anchor_jan19_cam1 | 7.2 | 1.56 |
| jan19_g2_cam0 | 6.0 | 1.07 |
| jan19_g2_cam1 | 7.1 | 1.25 |
| qf1_cam0 | 8.3 | 2.00 |
| qf1_cam1 | 7.4 | 1.75 |
| prokick_game1_cam0 | 8.2 | 1.68 |
| prokick_game1_cam1 | 6.7 | 0.69 |
| night_cam0 | 9.3 | 3.15 |
| night_cam1 | 9.2 | 3.48 |

## Tuning on QF-2 780-870 s (2026-12-12)

**What the tuning set really is.** Of the pre-registered tuning clips only QF-2 780-870 s has labels dense
enough to score a tracker: 210 boxed frames over both cameras, every 10th frame. They are **pseudo-labels**
(`dataset_spec_v2.json`, group `pseudo:qf2_780s`: the detector's confident hits), with no "no ball"
frames. The three hand-labelled matches carry about 10 isolated frames per camera (51 visible in all)
spread over whole matches; scoring a tracker there would mean a window around every frame, hours on the
Mac for little power, so they were not run. Consequences: the Stage 1 ceiling on QF-2 (210/210) is
circular, QF-2 cannot measure false sightings, and it is used only to find structural faults, not to fit
thresholds. The benchmark (human labels, with "no ball" frames) stays the judge.

**Solver 1.0.0** (`eval/dev_try1`): on-ball 63/210, off-ball 0. The post-filter removed nothing; the solver
left out 147 labelled frames, 121 of them because the ball was at rest and scored as a spare ball. In this
window the match ball rests three times (0-473 before a kick, about 1720-2100, 2191-2520). The rest at
0-473 is carried off by its own tracklet at 474, on both cameras at once, but one stray candidate at the
same spot at frame 2104 (camera 1: 2037) stretched the spot's "static cluster" past the kick, and the
launch test only looked at tracklets near the cluster's end. The rest at 2191-2520 began with the ball
rolling in and ended with it moving too slowly to pass the launch distance before the clip ended.

**Solver 1.1.0** (`eval/dev_try2`), a rule change, no threshold fitted:
- a spot's candidates are split into **rests** in time (an absence over `static_split_s` = 2 s ends one),
  so a stray sighting later cannot hide a kick;
- a rest is the match ball if a tracklet carries the object away as it ends (**launched**) or brought it
  there, moving, as it began (**arrived**); a ball passing a spare ball mid-rest does neither, because the
  spare ball's rest goes on.

Result: on-ball 206/210, off-ball 0. The spare balls at (1495, 1055) on camera 0 and (270, 618) on camera 1
stay excluded for the whole clip. Three tests pin the cases (`test_ball_v3_solver.py`: the stray after a
kick, the ball that rolls to a stop, the ball passing a spare ball).

**Visual check of sightings between pseudo-labels** (`eval/dev_try2/gap_review/*.jpg`, 24 random frames
per camera, each more than 2 s from any pseudo-label): 45 of 48 show the ball. The other 3 (camera 0,
frames 2008-2019, scores 0.36-0.42) are a box about 2.5 ball widths wide on a player bending over: a
size-consistency gap, noted, not fixed before the first benchmark look.

## Benchmark looks

### v3.0 (2026-12-12): FAILS R1, R2, R3

What was looked at: solver 1.1.0 at its defaults (no `--param`), `candidates_v1`, on the pre-boxing label
snapshot (`output/ball_v3_2026_12/gt_snapshots/2026-12-12_pre_boxing`, SHA256SUMS there); V2's run of record
re-scored on the same files (it reproduces 403/78/13/107 exactly). Code: base 9d98ced plus the uncommitted
`ball_v3/` tree, sha256 solver.py a52376ca, candidates.py 70dcd8d3, ball_v3_eval.py 6255d7c1. Output:
`output/ball_v3_2026_12/eval/bench_v3.0_pre_boxing/`.

Each cell: loose visible hits, on-ball (within 2 ball widths) / boxed, off-ball (beyond 5), false sightings.

| Clip | V3.0 | V2 | Stage 1 ceiling (visible, boxed within 2 bw) |
|---|---|---|---|
| anchor_jan19_cam0 | 65/80, 18/25, 1, 11/47 | 72/80, 18/25, 1, 21/47 | 80/80, 18/25 |
| anchor_jan19_cam1 | 37/58, 4/17, 0, 8/54 | 56/58, 15/17, 2, 17/54 | 58/58, 16/17 |
| jan19_g2_cam0 | 30/34, 6/7, 0, 2/56 | 30/34, 4/7, 1, 6/56 | 32/34, 5/7 |
| jan19_g2_cam1 | 42/63, 9/18, 0, 1/18 | 54/63, 14/18, 1, 2/18 | 55/63, 16/18 |
| qf1_cam0 | 57/61, 2/2, 0, 5/13 | 51/61, 0/2, 2, 1/13 | 61/61, 2/2 |
| qf1_cam1 | 43/45, 9/9, 0, 1/53 | 39/45, 3/9, 1, 4/53 | 45/45, 9/9 |
| prokick_game1_cam0 | 38/41, 6/7, 0, 0/29 | 35/41, 2/7, 0, 0/29 | 41/41, 6/7 |
| prokick_game1_cam1 | 17/18, 2/3, 0, 2/80 | 17/18, 0/3, 2, 17/80 | 17/18, 2/3 |
| night_cam0 | 41/48, 19/24, 0, 4/30 | 36/48, 13/24, 2, 7/30 | 48/48, 20/24 |
| night_cam1 | 19/26, 17/21, 0, 17/132 | 13/26, 9/21, 1, 32/132 | 26/26, 19/21 |
| **Total** | **389/474, 92/133, 1, 51/512** | **403/474, 78/133, 13, 107/512** | 463/474, 113/133 |

Gates:
- R1 on-ball: 69.2% vs 58.6% (+10.5 points, needs +5) **pass**; off-ball 1 vs 13 **pass**; per clip
  **fail**: anchor_jan19_cam1 loses 11 on-ball frames (limit 2), jan19_g2_cam1 loses 5 (limit 2).
- R2 loose recall: 389 = 96.5% of 403 (needs 98%) **fail**: the same two clips lose 19 and 12; the other
  eight gain 22.
- R3 false sightings: 51 = 47.7% of 107 (needs <= 50%) **pass** in total; per clip **fail**: qf1_cam0 has
  5 against V2's 1 (limit V2 + 2).
- R4-R6 not yet measured (Colab windows, touch windows, T4 pricing).

The Stage 1 ceiling on both failing clips is high (58/58 and 55/63 visible), so the losses are the solver's
choices, not missing candidates.

**What v3.0's failures were** (traced per labelled frame, `diag_bench` in the session notes):
- anchor_jan19_cam1: a small ball (4-6 px) rolls into a spot (420-457), rests to 700 and is kicked; the kick
  blurs it and the next tracklet starts 180 px away at 713. Arrival (21 px < the 24 px reach) and launch
  (the new tracklet did not start at the spot) both missed it, so the rest was scored as a spare ball.
- jan19_g2_cam1: a duplicate sighting split the ball's run into two tracklets overlapping by two frames
  (301-418, 417-626); the path could take only one and dropped 301-418.
- qf1_cam0's extra false sightings: in 4 of the 5 frames (570-595) a player is holding the ball in his
  hands; the label says "occluded", V3 reports the ball (crops in the session notes). The fifth (1338) is a
  player bending over the ball at the fence. A labelling convention for the owner, not a tracker fault;
  labels unchanged.

### v3.1 (2026-12-12): FAILS R3 only

Changes from v3.0 (solver 1.2.0, sha256 solver.py b44c00e6; same candidates, same labels, same eval):
- **handover**: a tracklet may take over from one it overlaps by up to `link_overlap_max` = 5 frames, from
  that one's last sighting before it starts; the dropped tail's reward is taken off;
- **blurred kick / unseen arrival**: a rest also launched (arrived) when a tracklet starts (ends) within
  the launch window away from the spot, if the ball could cover that distance in the gap at top speed and
  the tracklet heads away from (towards) the spot.
No threshold changed. Tuning clips unchanged (on-ball 206/210, off-ball 0, no frame on either spare ball);
16 solver tests, including the brute-force check with handovers.

| Clip | V3.1 | V3.0 | V2 |
|---|---|---|---|
| anchor_jan19_cam0 | 67/80, 18/25, 1, 11/47 | 65/80, 18/25, 1, 11/47 | 72/80, 18/25, 1, 21/47 |
| anchor_jan19_cam1 | 55/58, 16/17, 0, 6/54 | 37/58, 4/17, 0, 8/54 | 56/58, 15/17, 2, 17/54 |
| jan19_g2_cam0 | 30/34, 6/7, 0, 2/56 | 30/34, 6/7, 0, 2/56 | 30/34, 4/7, 1, 6/56 |
| jan19_g2_cam1 | 52/63, 16/18, 0, 1/18 | 42/63, 9/18, 0, 1/18 | 54/63, 14/18, 1, 2/18 |
| qf1_cam0 | 57/61, 2/2, 0, 5/13 | 57/61, 2/2, 0, 5/13 | 51/61, 0/2, 2, 1/13 |
| qf1_cam1 | 43/45, 9/9, 0, 1/53 | 43/45, 9/9, 0, 1/53 | 39/45, 3/9, 1, 4/53 |
| prokick_game1_cam0 | 38/41, 6/7, 0, 0/29 | 38/41, 6/7, 0, 0/29 | 35/41, 2/7, 0, 0/29 |
| prokick_game1_cam1 | 17/18, 2/3, 0, 2/80 | 17/18, 2/3, 0, 2/80 | 17/18, 0/3, 2, 17/80 |
| night_cam0 | 41/48, 19/24, 0, 4/30 | 41/48, 19/24, 0, 4/30 | 36/48, 13/24, 2, 7/30 |
| night_cam1 | 21/26, 18/21, 0, 39/132 | 19/26, 17/21, 0, 17/132 | 13/26, 9/21, 1, 32/132 |
| **Total** | **421/474, 112/133, 1, 71/512** | 389/474, 92/133, 1, 51/512 | 403/474, 78/133, 13, 107/512 |

Gates:
- R1 on-ball: 84.2% vs 58.6% (+25.6 points) **pass**; off-ball 1 vs 13 **pass**; no clip loses on-ball
  frames against V2 **pass**.
- R2 loose recall: 421 = 104.5% of V2's **pass**.
- R3 false sightings: 71 = 66.4% of V2's (needs <= 50%) **fail**; per clip **fail** on night_cam1 (39 vs
  V2's 32, limit 34) and qf1_cam0 (the held ball, as in v3.0).
- R4-R6 not yet measured.

**What v3.1's remaining failures are:**
- night_cam1 (+22 false sightings): the new far-sighting branch of launch/arrival never checked that the
  far tracklet moves. A 12-frame tracklet 1458 px away that moved 2 px, and a 5-frame one scoring 0.13,
  marked two glare spots near the frame edge as "arrived", and their faint sightings became the ball.
- anchor_jan19_cam1 was rescued in v3.1 **partly by luck**: its rest was marked "arrived" by a faint
  tracklet (mean score 0.18) 152 px away, not by the kick the rule was written for. The "kick" at 713 is a
  still object (1 px of movement); after 700 the ball shows only as scattered single-frame sightings. The
  real evidence is a slow roll: 22 px (4.6 ball widths) over 37 frames, under the 24 px arrival reach.
- qf1_cam0: the held ball, as in v3.0.

### Solver 1.2.1 (2026-12-12, not looked at)

Bug fix only: the far-sighting branch now requires what it was meant to, a moving ball the size of the
resting one: the tracklet moves at least the launch distance, its mean score is at least
`score_threshold`, and its width is within 2x the rest's median width. One test pins the night_cam1
case. Tuning clips unchanged (206/210, off-ball 0). Rests marked as the match ball, by the rule alone (no
labels): QF-2 as before; QF-1 frames 0-360 on **both** cameras; Jan-19 g2 867-1120 on **both** cameras;
none at night or at Pro Kick; none on anchor_jan19 (so its cam1 slow roll is scored as a spare ball again,
as in v3.0). The two-camera agreement is independent evidence that these are real stoppages.

## The boxed ruler (2026-12-12)

The owner boxed all 341 visible-but-unboxed frames with `research/serve_ball_box_picker` (every detector
box in the frame offered alike, no source named; the ball clicked by hand where none was on it): 202 picked
boxes, 132 hand-placed, 7 relabelled (4 out of frame, 3 occluded); no frame outside the list changed. All
132 hand-placed boxes and a random 42 of the picked ones were checked by eye: every one is on the ball
(sheets in `output/ball_v3_2026_12/gt_snapshots/review_hand_placed/`). Frozen as
`gt_snapshots/2026-12-12_boxed` (SHA256SUMS there); every later score uses it for both trackers.

V2's run of record on it (`eval/v2_on_boxed`), re-scored, not re-tracked:

| Clip | Loose | On-ball | Off-ball | False |
|---|---|---|---|---|
| anchor_jan19_cam0 | 72/80 | 65/80 | 7 | 21/47 |
| anchor_jan19_cam1 | 56/58 | 54/58 | 2 | 17/54 |
| jan19_g2_cam0 | 30/33 | 29/33 | 1 | 6/57 |
| jan19_g2_cam1 | 54/63 | 53/63 | 1 | 2/18 |
| qf1_cam0 | 51/61 | 45/61 | 5 | 1/13 |
| qf1_cam1 | 37/43 | 36/43 | 1 | 6/55 |
| prokick_game1_cam0 | 34/40 | 33/40 | 1 | 1/30 |
| prokick_game1_cam1 | 17/18 | 13/18 | 4 | 17/80 |
| night_cam0 | 34/46 | 32/46 | 2 | 9/32 |
| night_cam1 | 13/25 | 12/25 | 1 | 32/133 |
| **Total** | **398/467** | **372/467 (79.7%)** | **25** | **112/519** |

So on the final ruler V3 needs: on-ball >= 84.7% with no clip losing more than max(2, 10% of its boxed
frames); off-ball <= 25; loose hits >= 390; false sightings <= 56 with no clip above V2's own + 2.

Open labelling question for the owner: a ball held in a player's hands. The original labels call it
"occluded" (qf1_cam0 570-595); the owner boxed it as visible at qf1_cam0 540. The last look waits for the
owner's call, which applies to both trackers.

## The final ruler (2026-12-12): held ball = visible

The owner's call: a ball held in a player's hands counts as visible. Every frame labelled "occluded" where
any detector box appeared (152 of 173; the other 21 have no box from either tracker's detector, so both
would miss them alike) was reviewed by the owner in the picker's review mode (`--review-log`; decisions in
`gt_snapshots/2026-12-12_final/held_ball_review.jsonl`): 33 to visible with a box, 1 to out of frame, 118
kept occluded. 9 of the 33 are held balls (anchor_jan19_cam0 180; night_cam0 406, 411, 450; qf1_cam0
560-595). The other 24 are balls the owner judged visible though labelled occluded, mostly a resting ball
at the far fence (anchor_jan19 cam0 376-598, cam1 374-597) whose neighbouring frames were already labelled
visible within 1-2 px. All 33 checked by eye and against neighbouring labels
(`review_hand_placed/held_review_visible.jpg`): every box is on the ball. Frozen as
`gt_snapshots/2026-12-12_final` (sha256 of its SHA256SUMS: a50f38fe). This replaces the boxed ruler above.

V2's run of record on it (`eval/v2_on_final`), re-scored, not re-tracked:

| Clip | Loose | On-ball | Off-ball | False |
|---|---|---|---|---|
| anchor_jan19_cam0 | 81/92 | 71/92 | 9 | 12/35 |
| anchor_jan19_cam1 | 60/64 | 57/64 | 3 | 13/48 |
| jan19_g2_cam0 | 30/35 | 29/35 | 1 | 6/55 |
| jan19_g2_cam1 | 54/63 | 53/63 | 1 | 2/18 |
| qf1_cam0 | 51/66 | 45/66 | 5 | 1/8 |
| qf1_cam1 | 37/44 | 36/44 | 1 | 6/54 |
| prokick_game1_cam0 | 34/40 | 33/40 | 1 | 1/30 |
| prokick_game1_cam1 | 17/18 | 13/18 | 4 | 17/80 |
| night_cam0 | 35/50 | 32/50 | 3 | 8/28 |
| night_cam1 | 14/28 | 13/28 | 1 | 31/130 |
| **Total** | **413/500** | **382/500 (76.4%)** | **29** | **97/486** |

Gates for V3 on this ruler: R1 on-ball >= 81.4% (407/500), off-ball <= 29, no clip losing more than
max(2, 10% of its boxed frames) on-ball frames against V2; R2 loose hits >= 405 (98% of 413); R3 false
sightings <= 48 (50% of 97), no clip above V2's own + 2.

### v3.2: what will be looked at (written before the look)

The last of the three looks. Solver 1.2.1 at its defaults (no `--param`), unchanged since the section
above (sha256 solver.py 57b978a2, candidates.py 70dcd8d3, ball_v3_eval.py 6255d7c1), `candidates_v1`, the
final ruler. Prediction from the rule alone: anchor_jan19_cam1's slow roll is scored as a spare ball, so
that clip may fail R1 per clip. No solver change is made after this look for this benchmark, whatever the
result.

### v3.2 (2026-12-12): FAILS R1 (one clip); passes R2, R3

As written above, nothing changed. Output: `output/ball_v3_2026_12/eval/bench_v3.2_final/` (+ `.log`).

| Clip | V3.2 | V2 | Stage 1 ceiling (visible, boxed within 2 bw) |
|---|---|---|---|
| anchor_jan19_cam0 | 73/92, 67/92, 5, 5/35 | 81/92, 71/92, 9, 12/35 | 92/92, 73/92 |
| anchor_jan19_cam1 | 39/64, **33/64**, 6, 6/48 | 60/64, 57/64, 3, 13/48 | 64/64, 58/64 |
| jan19_g2_cam0 | 31/35, 31/35, 0, 1/55 | 30/35, 29/35, 1, 6/55 | 33/35, 30/35 |
| jan19_g2_cam1 | 52/63, 52/63, 0, 1/18 | 54/63, 53/63, 1, 2/18 | 55/63, 49/63 |
| qf1_cam0 | 61/66, 61/66, 0, 1/8 | 51/66, 45/66, 5, 1/8 | 66/66, 61/66 |
| qf1_cam1 | 43/44, 43/44, 0, 1/54 | 37/44, 36/44, 1, 6/54 | 44/44, 43/44 |
| prokick_game1_cam0 | 38/40, 38/40, 0, 0/30 | 34/40, 33/40, 1, 1/30 | 40/40, 37/40 |
| prokick_game1_cam1 | 17/18, 17/18, 0, 2/80 | 17/18, 13/18, 4, 17/80 | 17/18, 17/18 |
| night_cam0 | 39/50, 37/50, 2, 6/28 | 35/50, 32/50, 3, 8/28 | 50/50, 40/50 |
| night_cam1 | 19/28, 18/28, 1, 17/130 | 14/28, 13/28, 1, 31/130 | 28/28, 23/28 |
| **Total** | **412/500, 397/500 (79.4%), 14, 40/486** | 413/500, 382/500 (76.4%), 29, 97/486 | 489/500, 431/500 |

Gates:
- R1 on-ball: 79.4% vs 76.4% (+3.0 points, needs +5) **fail**; off-ball 14 vs 29 **pass**; per clip
  **fail** on anchor_jan19_cam1 (24 on-ball frames lost, limit 6.4); every other clip within its limit,
  seven of them ahead of V2.
- R2 loose recall: 412 = 99.8% of V2's **pass**.
- R3 false sightings: 40 = 41.2% of V2's **pass**; no clip above V2's own + 2 **pass**.
- R4-R6 not measured.

**Why it fails, and only there:** all 24 lost frames on anchor_jan19_cam1 are the match ball at rest by
the far fence (frames 437-690, about (1225, 385)) after the 22 px slow roll that no tracklet carries past
the 24 px arrival reach. The rest (457-700, 151 sightings) is not marked launched or arrived, so the
solver scores it as a spare ball and leaves it. This is the failure predicted before the look. Without
that clip V3 is 364/436 on-ball (83.5%) against V2's 325/436 (74.5%); had V3 matched V2 there, the total
would be 421/500 (84.2%), a pass. The remaining weakness is specific: **a match ball that rolls slowly
to a stop and stays still is dropped** until something moves it.

**Status under the pre-registration:** the three looks are used and v3.2 does not pass every required
gate, so V3 cannot become the default from this benchmark. It stays opt-in (`--ball-tracker v3`; V2 is
the default). This benchmark is now spent and may be used as development data, saying so, for any later
change; a later version needs a fresh, untouched benchmark.

### After v3.2: is the miss trainable, and R6 (2026-12-12)

**Not a detector miss.** On all 24 frames anchor_jan19_cam1 lost, Stage 1 has a candidate on the ball
(score median 0.53, min 0.32). The detector saw it; the solver's rest rule (hand-written, not trained)
called it a spare ball. More training data, synthetic or real, would not change this. Synthetic tracks
are useful as solver tests (the 13 solver tests are synthetic) but cannot stand in for the pass/fail:
a fix designed on this failure and scored on this benchmark passes by construction.

**R6 cost, priced by the `ball_proposer_cost` method** (Stage 1 crops as logged in `candidates_v1`, one
model call per frame per upscale, proposer network 2.0 ms a frame): **104.9 ms/frame against 86.1:
fails.** Per clip 80.6 (prokick cam1) to 125.9 (night cam0). Why: about 1.8 calls a frame, mostly of
2-6 crops, and the price table has measured T4 traces only for 1, 8, 16, 24 and 32 images, so a 2-crop
call is charged the 8-image 61 ms. Estimates, not measurements: with the method's own small-trace option
(2- and 4-image traces interpolated) 77.6; with 2-7 all interpolated 65.0; with each frame's local crops
in one call (a code change, which changes detection and needs re-testing) 74.3. Settling R6 needs real
T4 times for 2-7-image calls.

R4 and R5 are not measured. They need V3 run over the 5 labelled touch windows (QF-1 03-08 and 16-21 min,
QF-2 00-05, 05-10 and 15-20 min, both cameras: 90,000 camera-frames), the windows of the still-lock
Colab test; R4 also names the stuck QF-2 right-camera slices of the stuck-retry test. Saving Stage 1
candidates there lets any later solver version be re-scored in seconds.

## R4, R5, R6: the Colab run's rule (written 2026-12-12, before it ran)

The owner asked for R4-R6 to be measured before any fresh labelling. They use no benchmark look (different
data, different gates). Nothing about V3 changes for this run: solver 1.2.1 (sha256 solver.py 57b978a2),
candidates.py fe0c0bc8 (adds the proposer's per-frame time, `pms`, to each saved frame; candidates
unchanged), track.py 9294a557.

**What runs** (`product_pipeline/colab/ball_v3_window_test.ipynb`, one T4 session; the owner runs it):
1. `research/ball_v3_t4_timing` (3095dcf6): `detect_batch` calls of 1-8, 16, 24 and 32 crops, built as V3
   builds its detector (GPU profile with the 2- and 4-image traces), wall time around each call as V2's
   `--log-sweeps` records it; and the proposer network per frame.
2. `ball_window_test run --ball-tracker v3` (2c539884) on the still-lock test's ten clips (the five
   touch-labelled windows, both cameras, 60 s warm-up; `still_lock_test_upload.zip`, sha256 f8de5eb2), and
   on QF-2's right camera at aligned frames 18000-27000 and 37440-42240 (`qf2x`, the stuck-retry test's
   stuck slices the touch windows do not cover; `ball_v3_test_extra.zip`, 70563f0a, code.tar.gz b447ddc0).
   Each clip's Stage 1 candidates are saved, so a later solver version is scored without the GPU.

**V2:** not re-run. Its results on the same ten clips are the still-lock test's `base` (28 Nov 2026,
production config, phase2i weights, a T4); V2's tracker and production config have not changed since
(no commits to them after 27 Nov). Both trackers go through today's post-filter, fusion and touch stage on
the Mac (`research/ball_v3_window_decision`, ede7e13b).

**The rule:**
- **R4 spare ball:** per clip, the report's top-spot share (`post_game_report._stuck_spot_share_pct`:
  sightings at the camera's most crowded spot over its frames), read inside the window. Every QF-2
  right-camera window (qf2 w1-w3, qf2x w1-w2) below the report's 25% line; every QF-1 window and camera at
  most 10%. A missing clip fails. QF-2's left camera is reported, not judged.
- **R5 touches:** pooled touch F1 over the five windows (2PR/(P+R); touches found pooled by labelled
  touches, real touches by run touches) at least V2's, and no window's F1 more than 0.02 below V2's.
- **R6 cost:** every detector call on the ball benchmark priced at the time of the trace it runs in (V3's
  calls from `candidates_v1`, one per frame per crop upscale, traces 1/2/4/8/16/24/32, plus the measured
  proposer per frame; V2's from its search logs, traces 1/8/16/24/32). (a) Both at this session's measured
  times: V3 <= V2. (b) The method's table (V2 = 86.1 ms/frame, reproduced exactly from V2's logs) with
  the measured 2- and 4-image traces added, scaled by the method's 8-image time over the measured one:
  V3 <= 86.1. R6 passes if both hold; if they disagree it is reported as unsettled, for the owner.
- **Reported, not judged:** V3's own T4 clock on the window clips beside the price of the same calls;
  V2 with the stuck-ball retry (PR #73, not on main) on QF-2 (`output/stuck_retry_qf2_2026_12_12/out_retry`),
  scored by the same touch labels.

Dry runs (Mac, standard profile, 10-15 frames a clip; not results): the notebook's commands from the
unzipped upload, the timing script, and the scorer end to end on V2 against itself.

**V2's numbers under this rule (the plumbing check, V2 scored against itself; fixed before V3 runs).**
Identical scores for both copies on every window, so splicing and scoring are sound. R4 shares (window): QF-1
w1 4.7% / 4.0%, w2 6.1% / 5.8% (left / right); QF-2 right w1 81.4%, w2 71.8%, w3 75.4% (left 1.2-2.9%):
the measure sees the known spare-ball lock. R5 touch F1: QF-1 w1 0.737, w2 0.710; QF-2 05-10 0.703, 15-20
0.717, 00-05 0.688; pooled 0.710 (found 0.655, real 0.775). Reference, V2 with the stuck retry on QF-2:
0.722, 0.764, 0.680 (pooled over QF-2 0.724). V2 tracked the ten clips on the T4 in 3.3 h
(8.7 frames/s).

**Launcher change (2026-12-13, before any result was looked at).** Three Colab attempts on 12 Dec lost their
connection before the run finished (none of their results has been read). What a run does is unchanged: the same
four commands, code (code.tar.gz b447ddc0) and zips. Only how the notebook starts them changed (notebook sha256
37d55c00): one background job on the Colab machine (`start_new_session`, so a dropped page, a stopped cell or a
restarted kernel does not stop it), with a 2-minute heartbeat and a copy of the job's log in `ball_v3_results/`.
Running the notebook again never starts a second copy. Before a new start, a result that does not parse
(cut short when a machine went away) is renamed `*.broken-<time>`, not deleted, and its clip is redone.
Checked on the Mac (CPU profile; not results): start, refuse a second start, progress, stop, restart, the
other-machine guard and a crashing clip. The V3 solver was also timed on window-length input
(`candidates_v1` repeated to 10,800 frames): 8-13 s and about 130 MB per clip, so the solver is not what
stopped the runs.

## The Colab run (2026-12-13): R4 FAILS, R5 passes, R6 FAILS

**What ran.** The notebook above on a Tesla T4. All 12 clips complete and full length (no frame limit),
every stage exit 0, job finished 2026-12-12 23:49 UTC. The first three clips (QF-2 w1 both cameras, w2
left) came from earlier attempts' identical commands; the last nine from the background job
(host 8f64aaf48dfe). Results zip sha256 20eecfc2, unpacked at `data_output/ball_track_v2_gt/ball_v3_results`
(each clip's Stage 1 candidates included). Scored on the Mac by `research/ball_v3_window_decision`
(ede7e13b), unchanged since the rule was written: `output/ball_v3_2026_12/window_test/decision.json`
(sha256 3f8a883e; the R4/R6 part matches the fast run `decision_r4_r6.json` exactly).

**R4 spare ball: FAILS (one window).** Top-spot share inside each window:

| clip | V3 | V2 | rule |
|---|---|---|---|
| qf1_w1_left | 4.7% | 4.7% | <= 10% |
| qf1_w1_right | 4.0% | 4.0% | <= 10% |
| qf1_w2_left | 6.5% | 6.1% | <= 10% |
| qf1_w2_right | 5.7% | 5.8% | <= 10% |
| qf2_w1_left | 2.3% | 2.1% | reported |
| qf2_w1_right | **28.0%** | 81.4% | < 25% |
| qf2_w2_left | 1.4% | 1.2% | reported |
| qf2_w2_right | 1.3% | 71.8% | < 25% |
| qf2_w3_left | 2.7% | 2.9% | reported |
| qf2_w3_right | 2.8% | 75.4% | < 25% |
| qf2x_w1_right | 12.8% | - | < 25% |
| qf2x_w2_right | 2.3% | - | < 25% |

V3 removes most of V2's spare-ball lock, but on qf2_w1_right it sits on the same spot V2 does
(pixel 270, 618: a spare ball lying against the parked motorbikes at the touchline, checked by eye in
`output/ball_v3_2026_12/window_test/qf2_w1_right_spare_ball.jpg`): 13 s from 2:57 into the window and
70 s from 3:50 to the window's end. In those 70 s, 48 of the 53 labelled touches are on the left camera,
but the match ball is in the right camera's view with 5 labelled touches at 4:21-4:28 and V3 stays on the
spare ball; Stage 1 had a confident (>= 0.5) candidate away from the spot in 977 of the 2104 frames.

**R5 touches: passes.** Pooled F1 V3 0.724 (found 0.689, real 0.763) against V2 0.710 (0.655, 0.775).
Per window (V2 / V3): QF-1 w1 0.737 / 0.734, w2 0.710 / 0.740; QF-2 05-10 0.703 / 0.697, 15-20
0.717 / 0.757, 00-05 0.688 / 0.695. No window more than 0.02 below V2's. Reported, not judged: on QF-2
alone V3 pools 0.719, V2 with the stuck retry (PR #73) 0.724, V2 0.703.

**R6 cost: FAILS (settled: both readings agree).** Measured on this T4 (median ms per call): 1 crop
12.7, 2 20.1, 4 38.8, 8 74.7, 16 154.3, 24 235.9, 32 325.2; the proposer 39.0 ms a frame (p10-p90
37.8-43.0). (a) Session table: V3 132.3 ms a frame, V2 115.0. (b) The method's table with the measured 2-
and 4-image traces: V3 113.8, limit 86.1. The proposer, priced the same in both, is what fails it: without
it V3's detector calls price at 93.3 (a) and 74.8 (b), both inside. It would need to cost at most about
11 ms a frame for both readings to pass. On the window clips themselves V3's own clock agrees: detector
98.0 ms and proposer 43.6 ms a frame, 141.6 ms measured against 136.6 priced; V3 tracked the ten clips in
4.39 h against V2's 3.34 h (+31%).

**Where V3 stands.** Of the six gates: R1 fails (v3.2, the slow roll after a pass), R2, R3 and R5 pass,
R4 fails (a spare ball at the touchline taken over the match ball), R6 fails (the proposer runs on every
frame). V3 is not promoted and stays opt-in. Any fix to R1, R4 or R6 changes V3's output, so it needs
fresh labelled clips for R1-R3 (the benchmark is spent) and another T4 run for R4-R6.

## After the Colab run: the three fixes and their development checks (2026-12-13; no benchmark look)

The owner's call: fix V3 before the pilot. What each failure was, traced on the saved candidates:
- **R4** (qf2_w1_right): the spare ball at (270, 618) rested over frames 7200-14188, went unseen for 4 s (a
  player in front), and a match-ball tracklet (14288-14299, ending 125 px short and heading its way) marked the
  new rest from 14310 to the window's end "arrived", so it became the ball.
- **R1** (anchor_jan19_cam1 457-700, ball about 4.7 px): the ball rolled 21-25 px in and out, and the reach was
  25.2 px (a fixed 8 px plus 4 ball widths).
- **R6**: on a Mac CPU thread the proposer's CPU-side input (`stack_input`) takes 9.4 ms and the network 82 ms
  (fp32). On the T4, the 39 ms is mostly the CPU building a 19 MB float input every frame and copying it over.

The fixes are solver 1.3.0 (`ball_v3/solver.py` sha256 2551737f: a stay at one spot, ball-width reach, ball-like
movers only) and the proposer's input built on the GPU (`ball_proposer.py` 6080f836). Both are described in
PREREGISTRATION.md, "Round 2". Four new solver tests (17 in all) fail on 1.2.1 and pass on 1.3.0, except the
faint-blip test, which guards the third rule against a regression the first two caused while being built
(qf1_w1_right 4.0% -> 13.8% before the third rule, back to 4.0% after). Two new proposer tests check that the
network input is bit-identical, and so are the heatmap and the proposals.

**Development checks.** All of these are on spent or development data, so they show the fixes do what they were
built to do. They are not gate results.

| Data | V2 | V3 1.2.1 | V3 1.3.0 |
|---|---|---|---|
| Spent benchmark, final ruler (loose / on-ball / off-ball / false) | 413, 382 (76.4%), 29, 97 | 412, 397 (79.4%), 14, 40 | 431, 422 (84.4%), 8, 37 |
| anchor_jan19_cam1 on-ball (of 64) | 57 | 33 | 58 |
| Tuning clips QF-2 780 s, on-ball (of 210) | - | 206 | 206 |

On the spent benchmark (`output/ball_v3_2026_12/eval/dev_1.3.0_final_old_benchmark`) every clip is within its
R1 loss limit (worst: anchor_jan19_cam0, 4 frames against a limit of 9.2). This would pass R1-R3, but only by
construction, since the R1 fix was built on this clip.

The 12 Colab windows re-solved with 1.3.0 from their saved candidates (`ball_window_test resolve`;
re-solving with 1.2.1 gave exactly the T4 run's frames on qf2_w1_right and qf1_w2_left), scored by
`ball_v3_window_decision` (`output/ball_v3_2026_12/window_test/resolved_try2/decision.json`):
- R4 top-spot share: QF-1 4.7 / 4.0 / 6.5 / 5.7%; QF-2 right 2.0 / 1.3 / 2.8% (qf2_w1_right was 28.0%); qf2x
  12.8 / 2.3%; QF-2 left 2.3 / 1.4 / 2.7%. Every window inside its rule. The spare-ball spot is never reported
  in frames 14000-18000.
- R5 touch F1: pooled 0.725 against V2's 0.710; per window (V2 / 1.3.0) QF-1 w1 0.737 / 0.734, w2 0.710 /
  0.740, QF-2 05-10 0.703 / 0.697, 15-20 0.717 / 0.760, 00-05 0.688 / 0.695. No window more than 0.02 below.

Proposer, real weights on qf2_w1_right: the same input, heatmaps (largest difference 0.0) and proposals on every
frame, on the Mac CPU (18 of 18 frames) and Apple GPU (38 of 38, fp32 and fp16). Apple GPU timing, idle Mac,
after warm-up: 10.9 ms a frame against the old path's 19.3. That is not a T4 number; R6 needs the T4 run of
round 2.

**Next: round 2** (PREREGISTRATION.md). Fresh clips are cut and V2 and V3 are running on them. The owner labels
750 frames, then one look. A short T4 timing run (`product_pipeline/colab/ball_v3_proposer_timing.ipynb`)
settles R6.

## Round 2, R6: the T4 timing (2026-12-13): PASSES (settled)

**What ran.** `product_pipeline/colab/ball_v3_proposer_timing.ipynb` on a Tesla T4, run by the owner, from
`ball_v3_timing_upload.zip` (sha256 8549f2d6: code with `ball_v3_t4_timing` and `ball_proposer.py` as recorded in
PREREGISTRATION.md "Round 2", the phase2i weights, the proposer, and the first 900 frames of qf2_w1_right, whose
frames 300-539 are the full clip's, checked pixel for pixel). Result: `t4_timing_round2.json` (sha256 7ed81979;
results zip db17386a, unpacked at `data_output/ball_track_v2_gt/ball_v3_timing_results_round2`).

**Same input, settled.** On all 58 compared frames the GPU-built network input equals the old CPU-built one bit for
bit (`same_input` 58 of 58), the heatmaps differ by 0.0 and the proposals are the same. So Stage 1 on a T4 is
unchanged, and V3's detector calls are still those in `candidates_v1`.

**The proposer on the T4:** 5.6 ms a frame median (p10-p90 5.5-5.9) with the input built on the GPU, against
43.7 ms (39.1-59.2) for the old path in the same session. Per step: push (resize and upload) 2.0, stack 0.75,
network 2.3, heatmap download and peaks 0.8.

**R6, priced exactly as in the Colab run** (`ball_v3_window_decision.decide_r6`, unchanged; on the round-1 timing
it gives round 1's numbers again: 132.3 / 115.0 / 113.8): this session's call times are 1 crop 12.5, 2 20.0,
4 36.4, 8 70.0, 16 140.3, 24 213.6, 32 286.2 ms.
- (a) both trackers at this session's times: **V3 93.1 ms a frame, V2 103.9: pass**.
- (b) the method's table with the measured 2- and 4-image traces scaled to it (2: 17.42, 4: 31.74): **V3 81.0,
  limit 86.1: pass**.

Both readings agree, so **R6 passes, settled** (`output/ball_v3_2026_12/round2_r6/decision_r6.json`, sha256
fbbb2ff6). R1-R3 wait for the fresh labels. R4 and R5 are the development re-solves above: they pass, with the
caveat recorded in the pre-registration.

## Round 2: the one look (2026-12-13): R1 FAILS (one clip), R2 passes, R3 FAILS

**What ran, once.** Labels frozen at `output/ball_v3_2026_12/gt_snapshots/2026-12-13_fresh_final` (SHA256SUMS
sha256 7c78a2f3; 750 frames, none skipped: 463 boxed, 139 occluded, 148 out of frame), then:
`ball_v3_eval --set fresh --candidates-root output/ball_v3_2026_12/fresh/candidates --gt-dir <frozen> --out
output/ball_v3_2026_12/eval/round2_fresh_one_look` with the ten clips by `--clip` (amendment 1). Code as
pre-registered: `ball_v3_eval.py` aae849c8, `solver.py` 2551737f, `track.py` 8f4360ae. V2 re-scored on the same
labels from the pack (`detections_coco_baseline.post.json`).

| | V3 1.3.0 | V2 | Rule | |
|---|---|---|---|---|
| On-ball (centre within 2 ball widths) | 375/463 = **81.0%** | 295/463 = 63.7% | >= V2 + 5 points | +17.3, pass |
| Off-ball (beyond 5 widths) | **17** | 59 | <= V2 | pass |
| Worst clip, on-ball frames lost | jan19_g3_cam1: 19 vs 31 (**-12**) | | <= max(2, 10% of boxed) = 5.3 | **fail** |
| Loose visible hits | **392** | 355 | >= 98% of V2 (347.9) | pass |
| False sightings (of 287 not visible) | **79** | 140 | <= 50% of V2 (70) | **fail** (56%) |
| Worst clip, false sightings over V2 | jan19_g3_cam1 10 vs 8 | | <= V2 + 2 | pass |

| clip | boxed | on-ball V3 / V2 | off-ball V3 / V2 | loose V3 / V2 | false V3 / V2 |
|---|---|---|---|---|---|
| jan19_g3_cam0 | 15 | 13 / 9 | 0 / 0 | 13 / 9 | 18 / 24 |
| jan19_g3_cam1 | 53 | 19 / 31 | 12 / 11 | 31 / 42 | 10 / 8 |
| jan19_g4_cam0 | 49 | 44 / 42 | 0 / 2 | 44 / 44 | 8 / 8 |
| jan19_g4_cam1 | 41 | 31 / 27 | 0 / 5 | 31 / 32 | 10 / 9 |
| prokick_game2_cam0 | 33 | 31 / 18 | 0 / 1 | 31 / 19 | 2 / 21 |
| prokick_game2_cam1 | 51 | 41 / 28 | 1 / 7 | 42 / 36 | 8 / 13 |
| qf1_13m_cam0 | 55 | 54 / 55 | 0 / 0 | 54 / 55 | 7 / 16 |
| qf1_13m_cam1 | 41 | 41 / 39 | 0 / 0 | 41 / 39 | 15 / 26 |
| night_16m45_cam0 | 61 | 53 / 23 | 1 / 22 | 54 / 45 | 0 / 11 |
| night_16m45_cam1 | 64 | 48 / 23 | 3 / 11 | 51 / 34 | 1 / 4 |

**Verdict, as pre-registered: round 2 fails (R1 on one clip, R3 on the total).** V3 stays opt-in
(`--ball-tracker v3`); V2 with the stuck retry stays the pilot default. The result stands; no gate is changed
after this look. (V3 beats V2 on every total and has more on-ball frames on eight clips, one fewer on qf1_13m_cam0; that does not change the verdict.)

**Why jan19_g3_cam1 fails (diagnosis only, no fix scored).** From frame 1065 to the clip's end (1338) the match
ball rests at one spot (~1563, 579), where it also rested around frames 795-915; 13 of the 20 frames V3 loses
against V2 are that rest, where V3 reports no ball. The rest is never launched before the clip ends, so the
stay is judged a spare ball and penalised: the price of the stay rule that fixed R4. V3 also sits for 178
frames at (1135, 460), where no labelled ball ever is.

**Top-spot share on the fresh clips** (reported, not judged; 1350 frames each; `top_spot_share.json`):

| clip | V2 | V3 |
|---|---|---|
| jan19_g3_cam0 | 13.4% | 13.0% |
| jan19_g3_cam1 | 21.0% | 13.2% |
| jan19_g4_cam0 | 7.8% | 7.6% |
| jan19_g4_cam1 | 7.8% | 7.7% |
| prokick_game2_cam0 | 8.9% | 2.8% |
| prokick_game2_cam1 | 2.1% | 3.4% |
| qf1_13m_cam0 | 42.5% | 40.7% |
| qf1_13m_cam1 | 46.7% | 39.0% |
| night_16m45_cam0 | 13.9% | 7.1% |
| night_16m45_cam1 | 7.0% | 6.6% |

QF-1's high shares are the match ball at rest during a stoppage: both trackers sit on the same spot, and 26
(cam0) and 18 (cam1) labelled ball boxes lie within 20 px of it.

**Any further round needs new fresh clips**: these labels are now spent for V3 changes, like the old benchmark.

## Round 3 development: solver 1.4.0 (2026-12-16; development data only, no new clip)

Plan: `ROUND3_PLAN.md` (owner approved "Yes, start building", with the stop rule). Development data: round 2's
fresh labels (spent), the old benchmark (spent), the tuning set, the 12 Colab windows re-solved.

**What changed (solver 1.3.0 -> 1.4.0, two changes, both from round 2's diagnosis):**
- **Short rests** (`static_min_s` 8 -> 5 s): a second ball lying still for 6.5 s during a stoppage (jan19_g3,
  both cameras) is now a rest, so it is penalised unless launched or arrived, instead of followed. Swept on
  development data: 4 s damages the old benchmark (anchor_jan19_cam1), 6 s keeps more false sightings; 5 s
  changes neither the old benchmark nor the tuning set.
- **Nudged rests** (new `nudged`): a stay that begins after a stay of the match ball ended (never
  overlapping it), within `static_resume_s`, within the launch distance and the same size, and whose
  predecessor was never seen leaving, is the match ball rolled a short way. It only adds the match ball.
- Not built: the plan's F2 (window edges; the observed case is the nudge) and F4 (hidden rests; false
  sightings are already at 55-58 without it). Fewer changes, less fitted to spent labels.

Tests (`test_ball_v3_solver.py`, 21): the nudge and the short second ball fail on 1.3.0 and pass on 1.4.0;
two guards (a spare ball near a spot the ball was kicked from; a spare ball put down beside the resting ball)
pass on both, and each fails when its condition is removed from the rule (checked on mutated copies).

**Development checks** (`output/ball_v3_2026_12/eval/dev_1.4.0.sh`):

| | 1.3.0 | 1.4.0 | V2 |
|---|---|---|---|
| Round 2 fresh (spent): on-ball / off / loose / false | 375 / 17 / 392 / 79 | 376 / 13 / 389 / **55** | 295 / 59 / 355 / 140 |
| ... worst clip against its R1 limit | jan19_g3_cam1 +6.7 | **qf1_13m_cam1 +10.9** | |
| Same, dead-ball filter over the whole clip | 375 / 17 / 392 / 79 | **393 / 13 / 406 / 58**, every clip inside | 295 / 59 / 355 / 140 |
| Old benchmark (spent) | 422 / 8 / 431 / 37 | 422 / 8 / 431 / 37 | 382 / 29 / 413 / 97 |
| Tuning set on-ball | 206 / 210 | 206 / 210 | |
| R4, 12 windows re-solved | pass | pass (QF-2 right 2.0 / 1.3 / 2.8%) | |
| R5 pooled touch F1 | 0.725 | 0.725 (no window > 0.02 below) | 0.710 |

**A quirk in the ruler, found here.** The benchmark post-stack's dead-ball filter
(`ball_static_object_filter.find_static_point_indices`, applied to both trackers) drops a still spot whose
span covers half of the frames between the tracker's first and last report (`observed_range`). On
qf1_13m_cam1 the match ball rests ~19 s. 1.4.0 no longer reports a still object at the bottom edge in the
clip's last 2 s (11 of 1.3.0's false sightings), so its first-to-last range shrinks and the real rest crosses
the half line: the filter removes 17 correct on-ball frames. The solver keeps the ball on every one of them.
Measured over the whole clip (frames 0-1349) instead, V2's scores do not change on any clip of either spent set,
and V3's change only on this clip. In production a slice is 2.5 min, so a 19-s rest is far from half of it.
Changing the ruler for round 3 is the owner's decision, applied to both trackers and written in the
pre-registration before any new clip runs.

## Round 3: the one look (2026-12-18): R1 FAILS (one clip), R2 passes, R3 FAILS. V3 stays opt-in through the pilot

Run once (`output/ball_v3_2026_12/eval/round3_one_look.sh`, output `.../eval/round3_one_look/`) on the frozen labels
(`output/ball_v3_2026_12/gt_snapshots/2026-12-18_round3_final/`, SHA256SUMS sha256 33576dd2; identical to the live
files). Before the run the code was checked against the pre-registration's hashes (solver 972cccda, candidates
fe0c0bc8, track 8f4360ae, proposer 6080f836, filter 9d7c954f, post-stack e0726887, eval db45276a, pack 6a6564dc).
Labels: 750 of 750, none skipped (520 boxed, 106 occluded, 124 out of frame). Dead-ball filter over the whole
clip for both trackers, as signed.

| | V3 1.4.0 | V2 | gate | result |
|---|---|---|---|---|
| On-ball (centre within 2 ball widths) | 367 / 520 (70.6%) | 322 (61.9%) | V3 >= V2 + 5 points | +8.7, pass |
| Off-ball (beyond 5 widths) | 12 | 58 | V3 <= V2 | pass |
| Worst clip | jan19_g1_10m_cam0: 16 vs 21, loses 5 | | <= max(2, 10% of 28) = 2.8 | **R1 FAILS** |
| Loose hits | 379 | 382 | >= 98% of V2 (374.4) | 99.2%, pass |
| False sightings | 70 | 96 | <= 48, no clip above V2 + 2 | **R3 FAILS** (no clip above V2 + 2) |

| clip | boxed | on V3 / V2 | off V3 / V2 | loose V3 / V2 | false V3 / V2 |
|---|---|---|---|---|---|
| jan19_g1_10m_cam0 | 28 | 16 / 21 | 6 / 4 | 22 / 25 | 18 / 20 |
| jan19_g1_10m_cam1 | 37 | 32 / 23 | 0 / 11 | 32 / 34 | 14 / 13 |
| jan19_g2_10m_cam0 | 50 | 44 / 40 | 0 / 5 | 44 / 46 | 10 / 16 |
| jan19_g2_10m_cam1 | 60 | 55 / 49 | 0 / 5 | 55 / 54 | 6 / 9 |
| prokick_game1_10m_cam0 | 46 | 41 / 41 | 0 / 0 | 41 / 41 | 2 / 8 |
| prokick_game1_10m_cam1 | 70 | 44 / 42 | 0 / 7 | 44 / 49 | 2 / 4 |
| qf1_0m_cam0 | 70 | 70 / 69 | 0 / 0 | 70 / 69 | 0 / 2 |
| qf1_0m_cam1 | 73 | 10 / 9 | 0 / 3 | 10 / 12 | 0 / 1 |
| night_18m_cam0 | 34 | 23 / 12 | 1 / 9 | 24 / 22 | 13 / 15 |
| night_18m_cam1 | 52 | 32 / 16 | 5 / 14 | 37 / 30 | 5 / 8 |

R4 (12 Colab windows re-solved with 1.4.0, development data): pass, as recorded under "Round 3 development".
R5: pass (same). R6: carries over from round 2 (Stage 1 unchanged). Beside R4, both trackers' top-spot share on
every round-3 clip (`round3_one_look/top_spot_share.json`, the report's `top_spot` over each tracker's sightings
before the post-stack, out of 1350 frames; the method reproduces round 2's table exactly):

| clip | V2 | V3 |
|---|---|---|
| jan19_g1_10m cam0 / cam1 | 9.8% / 4.9% | 4.5% / 2.7% |
| jan19_g2_10m cam0 / cam1 | 35.0% / 36.7% | 36.3% / 37.6% (same spot as V2) |
| prokick_game1_10m cam0 / cam1 | 41.3% / 40.7% | 41.4% / 40.7% (same spot as V2) |
| qf1_0m cam0 / cam1 | 87.1% / 2.3% | 87.1% / 87.0% (the ball waiting on the centre spot) |
| night_18m cam0 / cam1 | 6.2% / 39.6% (cam1: a spot at the top of the frame, y 95) | 2.2% / 2.3% |

**The QF-1 clips are the wait before kick-off (my selection error).** On both cameras the labelled ball sits on the
centre spot from frame 15 to 1335 while the teams stand in position (crops checked after the look). The 5-s
play-on check read players standing in shape, an official walking with papers and a referee as "a restart, then open
play"; the ball never moved. So round 3 had one game type fewer in play than planned. The labels are right (the
match ball, at rest) and stay as they are, and the result stands. It does not decide the verdict: without both QF-1
clips, on-ball is 76.1% vs 64.7%, false sightings 70 vs V2's 93 (limit 46.5, still failing), and jan19_g1_10m_cam0
still fails R1. On cam1 both trackers lose the resting ball to the post-stack (V3's raw output has it on 73 of 73
boxed frames; the dead-ball filter removes a spot held for the whole clip, and V2's own static-spot rule drops it
first). Lesson for any later round: "play on" means the ball is seen moving at the 5-s checks, not that players
stand in shape.

**What failed** (diagnosis only; no change is scored on these labels):
- *R1, jan19_g1_10m_cam0* (28 boxed, so the limit is 2.8 frames): V3 follows another object 26-29 ball widths from
  the ball for frames 1013-1036, then reports nothing while the ball runs along the far side (1065-1095); V2 keeps it.
  One more frame (726) V3 has nothing.
- *R3*: V3 cuts V2's false sightings at night (18 vs 23), on Pro Kick Game1 (4 vs 12) and on Jan-19 Game 2 (16 vs
  25), but not on Jan-19 Game 1 (32 vs 33). Over the two fresh rounds V3 reports 56% (round 2: 79 vs 140) and 73%
  (round 3) of V2's false sightings; the gate asks for 50%.

**Where V3 stands after three looks.** On new footage V3 has the ball more often (+17.3 and +8.7 points) and is far
less often somewhere wrong while the ball is visible (off-ball 17 vs 59, 12 vs 58), and at night it did not pile
its sightings onto one spot as V2 did on cam1 (39.6% of the clip at the top of the frame; not checked what it is). It does not halve V2's sightings when the ball is hidden or out of view, and in each
round one clip lost a few on-ball frames. **By the stop rule V3 stays opt-in (`--ball-tracker v3`) through the
pilot; V2 with the stuck retry stays the default; labelled pilot matches are the material for any later round.**

## Whole-match check on QF-2 (2026-12-18): FAILS M4 (team touches); V3 stays opt-in

After round 3 failed, the owner asked to make V3 the default ("Let's switch to V3 as default!"), then chose to
check first ("Check first"). The pass rule is in WHOLE_MATCH_CHECK.md, signed off before the run ("Signed off").
V3 re-tracked all 15 of QF-2's AWS slices on both cameras, on a Colab T4, through the production slice code. The
match was finished on the Mac and compared with V2 + stuck retry, finished by the same code.

- **Passes:** every slice ran; no stuck camera (3.7% / 3.7% on one spot); coverage 78.3% against 77.8%; kept ball
  frames x0.92 / x0.95; the same team leads possession (56.3% against 58.3%); touch F1 on the labelled window 0.695
  against 0.680.
- **Fails M4:** team A's touches on the labelled window are 98 against 128 labelled (-23.4%; the limit is 20%).
  V2 + retry has 117. V3 had the ball around every touch it missed. It reports fewer touches (147 against 169),
  with fewer false ones (34 against 51) and slightly fewer right ones (113 against 118).
- **Reported:** 3.89 T4-hours on Colab against V2's 2.21 on AWS (not like for like).

Details and evidence: WHOLE_MATCH_CHECK.md, `whole-match-qf2-2026-12-18/`. V3 stays opt-in; the pilot runs V2 +
stuck retry.

## Owner decision (2026-12-18): V3 on the pilot grounds, against its gates

The owner chose V3 for the pilot after the whole-match check ("Switch to V3 anyway"). The pilot grounds' slices run V3;
a stuck camera is still retried with V2's still-lock rule; `run_game` keeps V2 as its default. The failed rules (R1,
R3, M4) and their verdicts are unchanged. Record:
[ADR-0012](../../../wiki/audit/decisions/ADR-0012-ball-tracker-v3-on-the-pilot-grounds.md).
