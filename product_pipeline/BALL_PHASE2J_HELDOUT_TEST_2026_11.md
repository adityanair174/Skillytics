# phase2j vs phase2i on the labelled touch windows (2026-11-01)

**Verdict: phase2j is not promoted.** It finds the ball more often, but it does not find more touches, and its
touches are less often real. phase2i stays the product's ball detector.

## Setup

- Weights:
  - phase2j `checkpoint_best_total.pth`: EMA, epoch 4, trained on a Colab T4 with phase2i's call;
  - phase2i `ball-rfdetr-base-phase2i.pth`.
- Clips: the six labelled windows, with no training data from them.
  - QF-1 03:00-08:00 and 16:00-21:00 (219 labelled touches);
  - QF-2 05:00-10:00 (191 touches), the decision window;
  - both cameras, 10 s pre-roll.
- `research/ball_window_test run` on one Colab T4, both weights, compute profile `gpu`, promoted tracker config.
- Results: `data_output/ball_track_v2_gt/phase2j_test_results`.
- Scoring on the Mac:
  - splice the window frames into the AWS raw tracks, then `annotate_ball_projection_metadata` ->
    `filter_product_ball_tracks` -> `fuse_ball_timelines`;
  - player positions from the AWS runs;
  - `touch_classifier` retrained on QF-1 with each weights' own ball, tested on QF-2.
  - Without a splice, this reproduces both AWS `ball_timeline.json` files exactly. phase2i on the clips reproduces
    the AWS run to within 1% of frames.

## Results

| QF-2 (held out) | phase2i | phase2j |
|---|---|---|
| Frames with the ball (fused) | 68.5% | **77.8%** |
| ... within 0.5 s of a labelled touch | 76.7% | **84.8%** |
| Candidate ceiling (labelled touches with a contact candidate) | 76.4% | 80.1% |
| Classifier: touches found | 71.7% | 70.7% |
| Classifier: its touches that are real | 67.8% | 61.9% |
| Classifier: passes found | 26.0% | 26.0% |
| Contact rules: touches found / real | 59.2% / 72.9% | 63.4% / 69.5% |

| Per camera, raw / kept after the post-filter (window) | phase2i | phase2j |
|---|---|---|
| QF-2 left | 6,297 / 6,265 | 6,922 / 6,802 |
| QF-2 right | 8,858 / **1,745** | 8,224 / **5,648** |
| QF-1 left w1 / w2 | 6,500 / 6,393; 5,965 / 5,926 | 6,868 / 6,805; 6,042 / 6,014 |
| QF-1 right w1 / w2 | 5,291 / 5,206; 6,127 / 5,963 | 5,677 / 5,601; 6,504 / 6,330 |

- On QF-2's right camera, phase2i spent 83% of its ball frames on the spare ball behind the goal line (median score
  0.68). phase2j spent 29% there (median score 0.45), so far fewer frames are thrown away as a still object.
- Position jitter where both see the ball is the same (median second difference 0.035 m/frame² on QF-2 for both).
- phase2j's extra frames are mostly single-camera: the cameras agree on 9-11% of them. Within 2 m of a player:
  56% (QF-1 w1), 75% (w2), 46% (QF-2), against about 70% for frames both weights share. A ball in flight between
  players also counts as "not near".
- More ball means more contact candidates (QF-2: 329 to 356; QF-1: +55 and +42). The extra candidates are mostly
  not touches.
- On QF-1 (training windows for the classifier), phase2j's classifier is also a little worse: w1 F1 0.691 to 0.665,
  passes 41% to 33%.

## Decision rule (fixed before the run)

| Rule | Result |
|---|---|
| Candidate ceiling 77% -> at least 85% | 80.1%: **fail** |
| Touches found up at least 5 points | classifier -1.0, contact rules +4.2: **fail** |
| Real touches down no more than 3 points | classifier -5.9, contact rules -3.4: **fail** |
| Benchmark false positives up no more than 10% | not measured |

## What it means

- The crowded boxes did help the ball: +8 points of ball coverage around touches on the held-out match, and the stuck
  right camera largely freed.
- On QF-2, the ball is now known around 85% of touches, but touches found stay at about 71%. The touch layer
  (contacts from the ball path) has become the limit, not the ball.
- The still-object fix (branch `feature/ball-still-lock`, opt-in, not merged) attacks the stuck camera directly
  with phase2i's weights. Its clip test, not yet run, decides whether the camera fix alone helps touches without
  phase2j's loss of precision.

## Re-scored with the 12-frame merge (touch layer round 6)

The 12-frame merge cut exactly the kind of false touch phase2j added, so the clip results were scored again (Mac,
same timelines, classifier retrained on QF-1, QF-2 05:00-10:00):

| QF-2 05:00-10:00, merge 12 | phase2i | phase2j |
|---|---|---|
| Candidate ceiling | 76.4% | 80.1% |
| Touches found | 68.1% | 68.6% |
| Real | 75.1% | 70.1% |
| F1 | 0.714 | 0.693 |
| Passes found | 24.3% | 24.3% |
| Completion (labels 83.6%) | 58.2% | 60.0% |

The gap narrows (F1 -0.037 becomes -0.021), but phase2j still loses five points of real touches and finds none
more. The verdict stands: not promoted. Its extra candidates do not become found touches.
