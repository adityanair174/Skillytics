# Ball events benchmark v1: touches, passes, possession

Touches, possession and passing are withheld on every report (`analytics_low_confidence`). Nothing has measured
how wrong they are. This benchmark is a person's marks of every touch in a few stretches of a real match, plus a
scorer for any run over the same videos.

QF-1 baseline from the run (`output/aws_pilot/qf1_heldout_validated`, whole match):
- ball found in 73% of frames;
- a player holds the ball 37% of the match;
- 807 pass candidates, of which 461 rejected as implausible;
- 346 passes kept, 26% completed, 107 with no team.

## Pack

`data_output/ball_events_gt/qf1_touches_v1` (local, not in git). Two windows of the QF-1 run:

| Window | Match clock |
|---|---|
| w1 | 03:00-08:00 |
| w2 | 16:00-21:00 (after half-time) |

Both cameras are side by side, the run's right camera first, because it films the left half. Clip frame k is
aligned frame `start + k`: checked against the source videos, the best-matching source frame is the expected one
on both cameras.

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.build_touch_label_pack \
  --run-dir output/aws_pilot/qf1_heldout_validated --out-dir data_output/ball_events_gt/qf1_touches_v1 \
  --window 03:00-08:00 --window 16:00-21:00 --panels right,left --team-a "red bibs" --team-b "black/white kit"
```

## Labelling

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.serve_touch_labeler \
  --pack-dir data_output/ball_events_gt/qf1_touches_v1
```

Open http://127.0.0.1:8791. The desktop app's preview list also has it, as `touch-labeller`.

**A touch is the moment a player starts a spell on the ball.** That means receiving it, passing, shooting,
tackling, intercepting, clearing, heading, a deflection, or the keeper handling it. Every touch counts, a player's
next one too (control, then pass: two presses).

The clip plays at ½ speed. There is no need to pause:

| Key | Action |
|---|---|
| `1` / `2` | a team A / B player plays the ball |
| `x` | the ball goes dead: out, foul, goal |
| `Space` | play / pause |
| `←` / `→` | one second (Shift: five) |
| `,` / `.` | one frame |
| `z` | undo the last mark |
| `Delete` | remove the selected mark (click it in the list first) |

Clicking is optional. Pause and click on the player to record who made a touch: the click goes to the nearest
unclicked touch within half a second, or marks a new touch. Only clicked touches are checked for the right
player. Who-is-who over the whole match is measured by the identity labels.

Tick "window done" when a window is finished. Labels autosave to `labels.json`, with a `.bak` copy and
ten-minute snapshots.

One 5-minute window takes about 10-15 minutes.

### Who touched it

Tapped touches carry the team only. Passes as a player counts them (between two different players) and touches per
player need the player too. The labeller's **Who touched it** mode (header button) walks through a window's
tapped touches one by one: it replays from 1.2 s before each at ½ speed and stops on the touch.

| Key | Action |
|---|---|
| click | the player who touched it, on either camera. The frame you click on is kept (`pick_frame`, at most 45 frames from the touch), so pause where they are clearest |
| `s` | the same player as the previous touch (control, then pass) |
| `n` | cannot tell: hidden, or there was no touch |
| `z` | zoom 3× where the mouse is; again to zoom out |
| `r` | replay |
| `←` / `→` | previous / next touch |
| `Backspace` | clear this answer |
| `1` / `2` | correct this touch's team |

A dashed ring marks the previous touch's player. After each answer it moves to the next unanswered touch; the
header counts the answered ones. About 3-5 s a touch: 45-60 minutes for the four windows (QF-1 w1/w2 on port
8791, QF-2 05:00-10:00 on 8793, QF-2 15:00-20:00 on 8796).

## Scoring

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.evaluate_touch_labels \
  --pack-dir data_output/ball_events_gt/qf1_touches_v1 [--run-dir <later run over the same videos>]
```

It scores the windows marked done, with a tolerance of 15 frames (0.5 s). It takes about 20 s and 4 GB of memory
on QF-1.

- **Touches**: labelled touches are paired one to one with the run's touches (starts of possession segments),
  nearest in time first.
- **Right player**: each click is resolved to the run's person box at that frame and camera; the run's touch must
  name that box's global id.
- **Team**: A/B are paired with the run's `team_a`/`team_b`, whichever way more touches agree.
- **Passes**: consecutive touches with no stoppage between them. Same team means a completed pass, different
  teams mean a turnover. They are matched to the run's pass events at both ends.
- **Possession**: each touch holds the ball for its team until the next touch or stoppage, at most 10 s.

- **Who touched it** (answered touches): a click is resolved to the run's person box at `pick_frame`; `s` takes the
  previous touch's player.
  - **Right player**: the run's touch names that player.
  - **Real passes**: consecutive touches by two different players, with no stoppage between them. A player's own
    next touch is not a pass; pairs with a player unknown are counted apart. Compared with the run's passes, which
    are always between two players.
  - **Player touches**: labelled touches per player against the run's, for players with at least 5 labelled.

The first bar (touches found >= 80%, right player >= 80%, passes found >= 70%, completion within 10 points) counted
a player's own next touch as a pass, which the run never reports: about a third of labelled touch pairs on all four
windows, by a nearest-player estimate. Those numbers stay in the report as diagnostics.

Proposed bar, one check per stat a player sees (2026-11-01; Aditya decides). Each stat is shown as directional or
withheld on its own check:

| Stat | Check | Bar |
|---|---|---|
| Team possession | team A's share, run against labels | within 10 points |
| Touches | run count against labelled count | within 20% |
| Passes | run passes against labelled real passes | within 20% |
| Pass completion | run (passes with both teams known) against labelled real passes | within 10 points |
| Player touches | players within 25% of their labelled count | at least 80% of players |

Pass and player checks are measured only when at least 90% of the answers are known (not tapped-only or "cannot
tell").

## Limits

- One match, ten minutes.
- One person's marks.
- A player who loses the ball and wins it back with no touch in between reads as a pass to himself.

## Results: QF-1 labels (adityanair, 2026-10-31, tap-along)

| Window | Touches | Stoppages | Clicked |
|---|---|---|---|
| w1 | 124 | 13 | 0 |
| w2 | 95 | 13 | 3 |

Two long w2 gaps, 18:42-19:09 and 20:15-20:46, are dead balls. The labeller confirmed them: play before the
whistle, and the ball being set for a restart.

Scored at a 0.5 s tolerance:
- the run is `output/aws_pilot/qf1_heldout_validated`, the pipeline's proximity touches;
- the contact detector is `research/contact_touches.py`, tuned on w1 only;
- **w2 is the unseen check.**

| | w1 run | w1 contact | **w2 run** | **w2 contact** |
|---|---|---|---|---|
| Touches found | 61% | 77% | 56% | **69%** |
| Its touches that are real | 46% | 67% | 32% | **58%** |
| Right team | 59% | 80% | 71% | **82%** |
| Passes found | 31% | 36% | 21% | **28%** |
| Completion (labels: w1 79.5%, w2 71.6%) | 30% | 34% | 19% | **41%** |
| Red-bib possession share (labels: w1 43.6%, w2 35.5%) | 45.8% | 45.8% | 51.5% | **46.0%** |

What the misses show, in w1:
- With the proximity rule, the ball was visible for 40 of the 48 missed touches.
- 50 of the 91 extra touches were 0.2-s flickers within 1 s of a real touch, as the ball passed a player.
- Wrong-team touches were short (6 frames against 15) with the ball clearly detected.
- Dropping short possessions does not fix it: right team rises to about 80%, but touches found falls to 22%.

Contact settings (`ContactSettings` defaults):
- a velocity change of at least 2 m/s over 5-frame lags, after a 3-frame smooth;
- the nearest player within 2 m;
- the same player's next contact counts as a new touch after 0.25 s (receive and pass are two).

Settings around these give w1 F1 0.70-0.72 and w2 F1 about 0.635: the result is flat, not finely tuned.
Every line still misses the proposed bar. Completion compounds every error, because a pass needs two found
touches on the right team.

### Round 2 (2026-11-01): dead balls, keepers, teamless ids

What the round-1 errors were made of:

| | w1 | w2 |
|---|---|---|
| Extra touches during a labelled dead ball | 21 | 30 |
| Extra touches 0.5-1.5 s from a real touch (not timing: widening the tolerance to 1 s adds about 3 points) | 24 | 15 |
| Extra touches in open play with no touch near | 1 | 2 |
| Missed: ball unknown | 14 | 9 |
| Missed: nearest player beyond 2 m | 5 | 9 |
| Missed: merged or suppressed | 8 | 6 |
| Missed: velocity change too small | 2 | 5 |

Dead-ball detection: **tried, did not help; off by default.**
- *Ball over a line, then a kick from rest at the restart's place:* centre spot after a goal, keeper's area after
  the goal line, the touchline after a touchline.
  - The cage keeps the ball near the lines and the pitch filter drops it beyond about 0.75 m.
  - The 19:22 goal sat only 0.15-0.5 m past the goal line before it was picked up.
  - So the trigger misses most stoppages: w1 F1 0.717 -> 0.707, w2 unchanged.
- *Skipping contacts while the players are at walking pace:* this trades recall for precision. Real touches go
  w2 58% -> 75%, but touches found go 70% -> 63% and passes found fall; w1 is flat. Not adopted.

Adopted:
- Each goal's keeper takes the team that most often plays the ball just before and after them. Keepers carried
  the role, not a team, so every keeper touch broke its passes.
- Only players with a team or the keeper role can be credited; referees and unassigned fragments took 10-15
  touches per window.

| | w1 pipeline -> round 1 -> **round 2** | w2 pipeline -> round 1 -> **round 2** |
|---|---|---|
| Touches found | 61% -> 77% -> **74%** | 56% -> 69% -> **65%** |
| Its touches that are real | 46% -> 67% -> **69%** | 32% -> 58% -> **58%** |
| Right team | 59% -> 80% -> **78%** | 71% -> 82% -> **80%** |
| Passes found | 31% -> 36% -> **35%** | 21% -> 28% -> **23%** |
| Completion (labels 79.5% / 71.6%) | 30% -> 34% -> **51%** | 19% -> 41% -> **57%** |
| Red-bib possession share (labels 43.6% / 35.5%) | 45.8% -> 45.8% -> **45.3%** | 51.5% -> 46.0% -> **43.6%** |

The bar is still far for passes found (70%):
- a pass needs both touches found and no extra touch between them;
- at 74% found and 69% real, about a third of passes survive;
- reaching the bar needs touches found and real both near 90%.

Most remaining misses in w1 are the ball not being tracked. That is the ball detector, not the touch rule.

### Round 3 (2026-11-01): where the ball is lost at missed touches

Round-2 misses with the ball unknown around the touch (w1: 14, w2: 9), split by the stage where the ball
disappeared. Each camera's raw and post-filtered tracks were checked against the fused timeline over the second
around each touch.

| Stage | w1 | w2 |
|---|---|---|
| The model and tracker never saw it (raw < 20% of the second) | 4 | 1 |
| A camera saw it, the post-filter removed it | 0 | 0 |
| A camera saw it (70-100%), fusion dropped it | 3 | 3 |
| Seen only 20-40% of the second (at the feet), so the 6-frame gap fill could not bridge it | 7 | 5 |

**Fusion drops real detections.** In the two windows, 1,493 frames have a camera's post-filtered ball while the
fused timeline marks it rejected:
- `rejected_projection_clamp`: about 980, the ball near or just past a line;
- `rejected_velocity`: about 410, frame-to-frame jitter of about 1 m even when the cameras agree within 0.3 m.

Putting the rejected detections back (`use_rejected`, with or without a median smooth) made touches worse: real
touches fell to about 56%, because the jitter makes velocity changes. **Not adopted.** For touches, fusion is
right to drop them, although the minimap loses the ball near the lines.

**Adopted: gap fill 6 -> 15 frames** (the best of 6/10/15/20/30/45 on w1).

| | w1 round 2 -> **round 3** | w2 round 2 -> **round 3** |
|---|---|---|
| Touches found | 74% -> **83%** | 65% -> **68%** |
| Its touches that are real | 69% -> **64%** | 58% -> **54%** |
| Right team | 78% -> **73%** | 80% -> **79%** |
| Passes found | 35% -> **42%** | 23% -> **28%** |
| Completion (labels 79.5% / 71.6%) | 51% -> **49%** | 57% -> **53%** |
| Red-bib possession share (labels 43.6% / 35.5%) | 45.3% -> **50.4%** | 43.6% -> **43.3%** |

Touches found now clears the 80% bar on w1. Passes found, the line furthest from the bar, rises on both windows,
paid for in precision and team. F1 is flat on both windows.

Ball tracking is not the main limit any more: only 5 of 23 tracking-related misses are balls the model never saw.
The remaining gap is precision. Extra contacts within 1.5 s of a real touch (control touches, bounces,
deflections) break passes.

### Round 4 (2026-11-01): a second match, and a learned touch classifier

**QF-2 labels** (adityanair, tap-along) are in `data_output/ball_events_gt/qf2_touches_v1`:
- 05:00-10:00, yellow (A) against white (B);
- 191 touches and 13 stoppages, with every long gap after a stoppage;
- busier than QF-1: 38 touches a minute against about 25.

The clip was checked frame-exact.

The contact rules were never tuned on QF-2. On it:

| | Pipeline | Contact rules (round 3) | **Classifier** |
|---|---|---|---|
| Touches found | 43% | 59% | **72%** |
| Its touches that are real | 61% | 73% | 67% |
| Right team | 69% | 91% | 90% |
| Passes found | 18% | 21% | **27%** |
| Completion (labels 83.6%) | 30% | 59% | 52% |
| Yellow possession share (labels 62.6%) | 70.6% | 68.8% | 66.8% (official scorer, threshold 0.2 run) |

**Classifier** (`research/touch_classifier.py`):
- Generous contact candidates: 1 m/s, a 3-frame peak window, 3 m reach.
- 14 features, an L2 logistic regression in numpy, trained on QF-1 w1 + w2.
- The threshold (0.15) is chosen by swapping QF-1's two windows; QF-2 is never looked at.
- The largest weights: ball speed after the contact (+0.42), distance to the nearest player (-0.30), how much of
  the second the ball was tracked (+0.27), the player's speed (+0.26), the gap to the next candidate (+0.22).
- Velocity change itself carries little weight (+0.12).

**Candidate ceiling.** Of the labelled touches, the share with any generous candidate within 0.5 s is 95% (QF-1
w1), 89% (QF-1 w2) and **77% (QF-2)**. In QF-2's quicker, more crowded play, almost a quarter of touches leave
no contact in the ball track, so no rule or classifier on top of it can find them. That share is the ceiling of
this approach until ball tracking in crowds improves; the recording-format test, at higher resolution, is one
lever.

Every line still misses the proposed bar. Passes found are 27% on the unseen match, against a 70% bar.

### Round 5 (2026-11-01): cross-camera fusion is not the touch bottleneck

**Question.** Does a better way of combining the two cameras' ball sightings (`fuse_ball_timelines`) find more
touches?

**Method.**
- The two cameras' post-filtered tracks from the AWS runs were fused again offline. With the product settings,
  this reproduces `ball_timeline.json` exactly: 0 of 43,968 (QF-1) and 42,480 (QF-2) frames differ.
- Variants were scored on QF-1 only (w1 ↔ w2 swap, classifier threshold 0.15, contact rules at their defaults).
  QF-2 was held out and was not scored, because no variant won on QF-1.

**Where the fused timeline loses the ball** (QF-1, frames within 0.5 s of a labelled touch, w1 / w2):

| Outcome | w1 | w2 |
|---|---|---|
| Kept | 83% | 83% |
| No camera saw it | 8% | 8% |
| Rejected: projected > 0.75 m outside the lines | 6% | 4% |
| Rejected: implied speed > 35 m/s | 3% | 3% |

- The clamp rejections are mostly not the ball in play. The nearest player is a median 6.2 / 8.4 m away, and only
  5% / 11% are within 2 m. Most come from the left camera beyond the far end line.
- The speed rejections come in short bursts (median 2 frames, longest 15 / 22). About half are within 2 m of a
  player, so they are a mix of real kicks and false sightings.
- The cameras disagree by more than 1.5 m in about 5% of frames. Over the whole window, the higher-score pick is
  the one farther from any player 63% / 69% of the time. Near touches it is 49% / 50%.

**Variants** (score = classifier F1 + passes found, summed over the two swapped windows):

| Fusion | Score |
|---|---|
| **Product: confidence-weighted when agreeing, else the higher score** | **2.000** |
| Path fusion: the minimum-cost believable path over both cameras' sightings (best of 36 settings) | 2.011 |
| The existing opt-in `cross_camera_consistency` (causal trajectory) | ~1.97 |
| Disagreements resolved by a two-sided reference (median of other fused frames, ±5 / 10 / 20) | 1.958 / 1.908 / 1.976 |
| Disagreements resolved by the camera whose ball is nearer a player | 1.921 |
| Disagreements resolved in favour of a detection over a tracker prediction | 1.947 |

Every variant is within ±0.05 of the product, which is noise at about 100 touches per window. Path fusion kept
fewer frames near touches (77–82% against 83%) with no gain in touches. The product fusion stays as it is.

**What limits touches instead:**
- QF-2 (candidate ceiling 77%): sightings that never reach fusion. In QF-2 w1, about 80% of the right camera's
  raw "ball" frames are a still object (9,158 raw against 1,763 after the static post-filter, AWS run). While the
  tracker sits on it, it is not looking for the real ball.
- QF-1 (ceiling 89–95%): false touches. The classifier finds 87% of touches, but only 56% / 43% of its touches
  are real.

Scripts (scratch, not committed): `fusion_harness.py` (offline re-fusion, checked to be exact),
`fusion_diag.py`, `clamp_diag.py`, `vel_diag.py`, `path_fusion.py`, `tune_fusion.py`, `tune_disagree.py`.

### Round 6 (2026-11-01): false touches: dead balls and duplicates

**Why classifier touches are false.** QF-1, w1 ↔ w2 swap, classifier from round 4. A false touch is one not within
15 frames of an unmatched labelled touch.

| Kind | w1 | w2 |
|---|---|---|
| Dead ball: between a labelled stoppage and the next labelled touch | 23 | 64 |
| Duplicate: a labelled touch within 15 frames, already matched to another | 33 | 26 |
| Timing: a labelled touch 0.5-1.5 s away | 27 | 15 |
| Camera switch, other | 1 | 5 |

Missed touches are few on QF-1 (16 and 12): 13 have no candidate, 7 are under the threshold, and 8 are suppressed.

**Tried, tuned on QF-1 only** (score = F1 + passes found, both swapped windows; product 1.997):
- Player activity: the median speed of teamed players over ±1 s, and the 80th percentile over ±3 s.
  - At labelled touches the median is 1.5 m/s; at dead-ball candidates 0.8-1.0 m/s.
  - Score 2.103 on its own; spans of ±5 s and ±10 s added nothing.
- Merging candidates within 12 frames instead of 8 (`decide`), with a same-player spell of 0.25 s (0.5 and 0.75 were
  worse): 2.132 on its own, 2.238 with activity.

**Held-out QF-2, run once with both changes:**
- touches found 72.3% to 66.5%, real 67.3% to 73.0%, F1 0.697 to 0.696;
- passes found 26.6% to 24.9%, completion 52.0% to 57.4% (labels 83.6%).

That is a trade, not a gain. Each change alone, on QF-2 (diagnostic, after the held-out run):

| QF-2 | Found | Real | F1 | Passes found | Completion |
|---|---|---|---|---|---|
| Round 4 classifier | 72.3% | 67.3% | 0.697 | 26.6% | 52.0% |
| Activity features only | 70.7% | 65.5% | 0.680 | 27.7% | 49.5% |
| **12-frame merge only (kept)** | 68.6% | **74.9%** | **0.716** | 24.9% | **58.7%** |

- The merge transfers. The activity features do not: QF-2's stoppages are short, 1-14 s of quick restarts, against
  QF-1 w2's 31 and 39 s waits, so players do not slow down. A third of QF-2's false touches are still dead balls.
- Kept: `NMS_FRAMES = 12` in `touch_classifier`. The activity features were removed. On QF-1 (training windows) the
  kept classifier scores F1 0.739 / 0.629, against 0.697 / 0.589.
- Dropping the activity features was decided after seeing QF-2. QF-2 now counts as seen for that choice, so the next
  touch-layer change needs a newly labelled window as its held-out test.

**Still far from the bar:** passes found 25% (bar 70%) and completion 58.7% (labels 83.6%). A pass needs both of its
touches found within 0.5 s, so missed and extra touches compound in passes.

**Next held-out window (built 2026-11-01).**
- `data_output/ball_events_gt/qf2_touches_v2`: QF-2 15:00-20:00, aligned frames 27000-36000.
  - Second half: the half-time break was detected at 12:15. Teams as before (A yellow, B white), ends switched.
  - Checked frame-exact at clip frames 0, 4,500 and 8,999.
- Registered in `touch_classifier.SETS` as `qf2_w2`, a test set; the classifier skips it until its labels exist.
- Never used for tuning. Some of its frames were in the crowded-ball pack, so it is a clean held-out window for the
  touch layer, not for a ball model trained on that pack.
- Labeller: `serve_touch_labeler --pack-dir data_output/ball_events_gt/qf2_touches_v2`
  (`.claude/launch.json`: `touch-labeller-qf2-second-half`, port 8796).

### Round 7 (2026-11-01): the clean held-out window, QF-2 15:00-20:00

**Labels** (adityanair, tap-along, `qf2_touches_v2`):
- 216 touches: 126 yellow (A), 90 white (B). 17 stoppages.
- 43 touches a minute (QF-2 05:00-10:00: 38; QF-1: about 25).
- The same rule as before: every touch is one press, including a player's own next touch. The labeller's hint used
  to say "only the first touch of a dribble"; that contradicted all three packs and was corrected before this
  window was labelled.

**Scored once; nothing was tuned on it.** Classifier trained on QF-1 w1 + w2; threshold 0.15, chosen by the QF-1
swap.

| QF-2 15:00-20:00 | Merge 8 frames (round 4) | **Merge 12 frames (round 6)** | Contact rules |
|---|---|---|---|
| Touches reported (labels 216) | 241 | 191 | 183 |
| Found | 73.1% | 69.0% | 65.3% |
| Real | 65.6% | **78.0%** | 77.0% |
| F1 | 0.691 | **0.732** | 0.707 |
| Right team | 82.9% | 81.9% | 78.7% |
| Passes found | 33.3% | 26.3% | 26.8% |
| Completion (labels 81.8%) | 50.4% | **59.6%** | 56.4% |

- Candidate ceiling 76.9%, the same as QF-2 05:00-10:00 (77.0%).
- The merge holds out of sample for touches: real +12.4 points, found -4.1, F1 +0.041, and completion 9 points closer
  to the labels. It agrees with QF-2 05:00-10:00 (F1 0.697 to 0.716).
- It costs passes found (-7.0 points here; -1.7 on 05:00-10:00; on QF-1 none: 37 to 41 and 33 to 33).
  - Labels carry teams, not players, so `labelled_passes` makes every pair of consecutive touches a pass,
    including a player's control-then-pass.
  - A pass is found only when both its touches are, so passes found is roughly touches found squared.
  - The 70% bar on passes needs about 84% of touches found, above the 77% candidate ceiling. Reaching it needs more
    ball around touches, not a better decision layer.
- Kept: `NMS_FRAMES = 12`.

### Round 8 (2026-11-01): the classifier in the pipeline; team possession directional

The touch classifier moved from research into `run_game` (ADR-0011): `touch_detection.py` with the model in
`configs/touch_classifier.v1.json` (exported by `touch_classifier --export-model`, trained on QF-1 w1 + w2 as in round
7). Frame settings became seconds at the run's frame rate. One change from research: a keeper's team is voted per
keeper over the whole match, not per goal. Teams switch ends at half-time, so a whole match of votes at one goal mixed
both teams (QF-1 16:00-21:00 right team fell from 83% to 81% until this). On the four windows, production makes the
same touches as research, apart from one at a window's edge.

`research/reanalyse_touches.py` redoes a finished run's touch stage (about 7 s, 2 GB on QF-1) and rebuilds its report,
so the official scorer can run on it. Whole matches, each window scored alone:

| Window | Role | Team A share: labels | Proximity (AWS run) | Classifier | Touch count error (classifier) |
|---|---|---|---|---|---|
| QF-1 03:00-08:00 | train | 43.6% | 45.8% (2.2) | 50.5% (6.9) | +39% |
| QF-1 16:00-21:00 | train | 35.5% | 51.5% (16.0) | 41.5% (6.0) | +61% |
| QF-2 05:00-10:00 | test | 62.6% | 70.6% (8.0) | 67.2% (4.6) | -9% |
| QF-2 15:00-20:00 | test (never tuned on) | 55.7% | 65.5% (9.8) | 56.9% (1.2) | -12% |

- Possession share is within the 10-point bar on all four windows; the proximity rule misses it on QF-1's second
  half. The config records this as `validation.possession_share.passes`, and the report shows team possession as
  directional (`post_game_report/0.6.0`, `team_possession` block).
- Touch counts miss the 20% bar on QF-1 (dead balls and duplicates, rounds 6-7), so touches stay withheld; passing is
  not measured on real passes yet. In a match both are withheld (`ball_events_unvalidated`) until the config records
  a passing check. A player's own possession time follows touches.
- QF-1 report: possession directional ("team_a had about 59% of the ball"); touches and passing withheld. QF-2:
  everything withheld by its unvalidated calibration, as before.
- Limits: one ground, one camera era, 1080p30. The frame-rate gate keeps a 15 fps run unvalidated.

### Round 9 (2026-11-01): who touched it

adityanair answered all 626 tapped touches in the four windows, every one by a click (3 team corrections on QF-1). 93-94% of the clicks resolve to a player box of the run; the rest fall too far from any box. Old rule = the AWS runs (proximity); classifier = `reanalyse_touches` of the same runs.

| Old rule / classifier | QF-1 03:00-08:00 | QF-1 16:00-21:00 | QF-2 05:00-10:00 | QF-2 15:00-20:00 |
|---|---|---|---|---|
| Same-player pairs in the labels | 41/112 | 37/81 | 71/177 | 87/198 |
| Right player | 45% / 63% | 52% / 79% | 46% / 82% | 42% / 69% |
| Right team | 60% / 74% | 71% / 83% | 69% / 89% | 63% / 83% |
| Real passes found | 37% / 53% | 27% / 46% | 29% / 40% | 28% / 32% |
| Real pass count error | 46% / 30% | 73% / 40% | -26% / -25% | 4% / -20% |
| Completion (labels: real passes) | 39.4 / 42.9 (71.2) | 25.0 / 51.9 (59.5) | 38.0 / 57.8 (67.1) | 40.6 / 62.2 (76.1) |
| Players within 25% of their touches | 9% / 18% | 22% / 0% | 23% / 46% | 50% / 44% |
| Possession share gap (points) | 0.5 / 4.2 | 16.0 / 6.0 | 8.0 / 4.6 | 9.8 / 1.2 |

- About 40% of labelled touch pairs are one player's own next touch (37-46% by window): the every-pair "passes found" of rounds 1-7 was mostly an artefact. Labelled completion on real passes is 60-76%, not 72-84%.
- Team possession holds: the classifier is within 10 points on all four windows (max 6.0); the old rule is 16 off on QF-1 16:00-21:00.
- Everything per player misses its bar. The classifier credits the right player on 63-82% of matched touches (old rule 42-52%), and only 0-46% of players are within 25% of their touch count.
- Completion is 8-9 points off on two windows and 14-28 on the others; pass counts are 20-41% off. On QF-1 the cause is extra touches (counts +39% / +61%); on QF-2, missed touches and the wrong player.
- Pairs with both players known are 88-91%, so the pass checks are measured on QF-1 16:00-21:00 and QF-2 15:00-20:00 only (the bar wants 90%).
- Next: who touched it. The labels now name the player for every touch, so the choice among the players near a contact can be learned (trained on QF-1, tested on QF-2).

### Round 10 (2026-11-02): passes, interceptions and tackles as football stats count them

adityanair set the definitions (`game_analytics.classify_ball_moves`, used for the labels, the run and the pipeline):

- **pass**: the ball from one player to a teammate; **intercepted**: to the other team after it moved at least 3 m;
- **tackle**: to the other team where it barely moved (under 3 m). Not a pass, so it does not count against the passer: it is a tackle won and a ball lost;
- **out of play**: a pass followed by the other team's restart is unsuccessful (labels only: the run does not mark stoppages, and sees the restart as an interception);
- a player's own next touch is a dribble or a control, not a pass.

Completion = completed / (completed + intercepted + out of play). The labels' ball positions are the clicked players' field positions. On the labels it moves completion to 50-74% (round 9: 60-76%), and tackles are 3, 3, 13 and 10 per window.

| Old rule / classifier | QF-1 03:00-08:00 | QF-1 16:00-21:00 | QF-2 05:00-10:00 | QF-2 15:00-20:00 |
|---|---|---|---|---|
| Labels: completed / intercepted / out / tackles | 42 / 14 / 7 / 3 | 22 / 12 / 10 / 3 | 57 / 15 / 11 / 13 | 70 / 12 / 13 / 10 |
| Run: completed / intercepted / tackles | 47/40/34 ; 49/42/20 | 45/40/34 ; 45/24/16 | 42/28/26 ; 54/29/9 | 48/42/31 ; 62/31/11 |
| Completion: labels; run | 66.7; 54.0 / 53.8 | 50.0; 52.9 / 65.2 | 68.7; 60.0 / 65.1 | 73.7; 53.3 / 66.7 |
| Completion gap (points) | 12.7 / 12.9 | 2.9 / 15.2 | 8.7 / 3.6 | 20.4 / 7.0 |
| Pass count error | +38% / +44% | +93% / +57% | -16% / +0% | -5% / -2% |
| Passes found one by one | 30% / 52% | 18% / 45% | 24% / 46% | 20% / 32% |

- On QF-2, the match it never trained on, the classifier's passes and completion pass the bar: counts 0% and -2%, completion 3.6 and 7.0 points off. QF-2 05:00-10:00 is reported as not measured only because 88.9% of its pairs have both players known (the bar wants 90%).
- QF-1 still fails: its extra touches (+39% / +61%) become extra passes (+44% / +57%) and tackles (20 and 16 against 3 and 3).
- Tried and left off: the same player for touches close in time and place (1-3 m, 0.5-1 s, same team or any). The classifier already merges candidates within 0.4 s and a player's repeat within 0.25 s, so it changed little, and the right player fell with the wider settings (QF-1 63% to 51-59%).
- The pipeline now counts the classifier's passes this way: no plausibility filter, so no `implausible_pass_candidates_rejected`; `tackle_events`, and tackles won and lost per player. Whole matches: QF-1 392 passes (59% completed) and 89 tackles; QF-2 392 (60%) and 73.
- Next: QF-1's extra touches (dead balls, duplicates), then who touched it.

### Round 11 (2026-11-02): QF-1's extra touches: dead balls and duplicates (nothing adopted)

Classifier extras with the who-touched-it labels (round 10 definitions):

| Extra touches | QF-1 03:00-08:00 | QF-1 16:00-21:00 | QF-2 05:00-10:00 | QF-2 15:00-20:00 |
|---|---|---|---|---|
| In a labelled dead ball | 23 | 53 | 18 | 17 |
| Duplicate (within 1 s of a matched touch) | 32 | 19 | 21 | 24 |
| Other | 8 | 3 | 5 | 1 |
| Dead-ball share of the window | 48% | 59% | 31% | 30% |

- Two stoppages in QF-1 16:00-21:00 (39.4 s and 31.6 s, ball seen 90-93%) hold 35 of its 53 dead-ball extras. The
  players knock the ball about at walking pace (team median speed p10 0.24 m/s, median 0.70).
- Duplicates are about 0.6 s from the real touch. They are the same player counted twice (8-15 a window), an
  opponent near the ball (6-12), or a teammate (2-7).

Tuned on QF-1 only, with a cached-candidate harness and the official scorer (scratch `deadball/harness.py`):

- **Slow-play gate** (no touch where the team median speed over ±3 s is under 0.8 m/s):
  - QF-1 16:00-21:00: touches +61% -> +17%, passes +57% -> +18%, completion +15.2 -> +9.6 points, tackles 16 -> 9
    (labels 3), possession gap 6.0 -> 1.2.
  - QF-1 03:00-08:00: flat (its extras are duplicates).
- **Wider merge** (0.6 s): touches +39% -> +10% on QF-1 03:00-08:00, but touches found 88% -> 75%. Not taken, because
  QF-2 already under-counts.
- **Duplicate rules** (drop a lone opponent touch between two of the other team, or the same player's repeat within
  0.5-1 s): cut real touches as fast as extras (found 88% -> 66-72%). Passes did not improve: two non-passes become
  one pass.

**The one QF-2 check, with the decision rule set first** (found down at most 2 points; counts at most 3 points worse;
completion at most 2 points worse; possession within 10):
- QF-2 15:00-20:00: identical (the gate never fires).
- QF-2 05:00-10:00: found 68.1% -> 65.4%, pass count 0% -> -3.6%, touches -8.9% -> -12.0%, possession 4.6 -> 2.7.
- **Fails the rule: not adopted.** It removed 5 real touches and 1 extra. Team B was building slowly from the back
  (team speed 0.53-0.78 m/s over ±3 s), which a ±3 s speed rule cannot tell from a stoppage.

QF-2 has now been seen for this choice, so a revised gate (a longer span, about ±8 s, only near-standing play) needs
a newly labelled window as its test. Unlabelled stretches with runs: QF-2 00:00-05:00, QF-1 08:00-12:00, the last
3-4 minutes of each.

### Round 12 (2026-11-02): stoppages and who touched it, from all four windows

**Stoppages, learned (nothing adopted).** The 14 features plus a stoppage signal: team median speed over ±3 s and
±8 s, and the share of ±8 s under 0.6 m/s.
- Leave one match out: the matches want different thresholds. Tuned on QF-1 (0.3-0.35), QF-2 under-counts by 19-47%.
  Tuned on QF-2 (0.1), QF-1 over-counts by 58-79%.
- Leave one window out: the stoppage signal lowers the mean error (touch count 50% -> 32%, pass count 34% -> 26%).
  It still trails the current model on QF-2.
- QF-1 16:00-21:00 stays at +72%: the only window with long stoppages, so a model without it never sees one.

**Stoppages, as a rule: candidate, waiting for the fresh window.** No touch where the team median speed over ±8 s is
under 0.7 m/s (players nearly standing). On all four windows (a diagnosis; QF-2 was seen for the ±3 s version):
- QF-1 16:00-21:00: 25 extras removed, 2 real touches lost. Touches +61% -> +33%, passes +57% -> +39%, possession gap
  6.0 -> 2.5.
- The other three windows: unchanged (it never fires, including QF-2's slow build-up from the back).
- Decision rule, set before labelling QF-2 00:00-05:00: adopt if, there, found falls at most 2 points, counts get at
  most 3 points worse and completion at most 2 points worse.

**Who touched it (nothing adopted).** Right player as the scorer counts it, over the touches with a known player:

| | QF-1 03:00-08:00 | QF-1 16:00-21:00 | QF-2 05:00-10:00 | QF-2 15:00-20:00 |
|---|---|---|---|---|
| The clicked player within 3 m of the ball at the run's touch | 78% | 92% | 87% | 79% |
| Nearest player (now) | 63% | 79% | 82% | 69% |
| Learned choice among the players within 3 m, trained on the other match | 63% | 79% | 83% | 68% |
| Learned choice, trained on the other three windows | 64% | 80% | 84% | 69% |
| In the image: the player whose feet the ball is at, in the camera that saw it | 67% | 76% | 82% | 68% |

The 123 wrong-player touches:
- 30% a duel, with the clicked player also within 3 m;
- 25% the clicked player 3 m or more from where the run puts the ball (ball position or timing);
- 19% a teammate;
- 17% two ids at one spot (less than 1 m apart): one person split in two by identity;
- 10% the clicked player not tracked at that frame.

The choice rule is not the limit; ball position, timing and identity are.

**Fresh test window.** `data_output/ball_events_gt/qf2_touches_v3`: QF-2 00:00-05:00 (aligned frames 0-9000), first
half, A yellow, B white.
- Clip check: right panel exact at frames 0, 4,500 and 8,999. Left panel exact at 4,500, one frame behind at 8,999
  (sequential decode). Harmless at a 15-frame tolerance.
- Labeller: port 8797 (`touch-labeller-qf2-start`). Registered as test set `qf2_w0`.
- Label it the same way: tap every touch and stoppage, then "Who touched it".

### Round 13 (2026-11-02): the fresh window, QF-2 00:00-05:00

**Labels** (adityanair, `qf2_touches_v3`): 178 touches (yellow A 128, white B 50), 10 stoppages, all answered (98 clicks,
80 "same as the previous touch"). Every long gap between marks (10-29 s) follows a marked stoppage.

| QF-2 00:00-05:00 | Old rule (AWS run) | Classifier |
|---|---|---|
| Touches found / real | 46% / 55% | 68% / 70% |
| Touch count error | -17% | -2% |
| Right team | 64% | 85% |
| Passes: count error, completion (labels 63.2%) | +7%, 58.0% | +7%, 69.1% |
| Tackles (labels 8) | 28 | 21 |
| **Team A possession (labels 72.9%)** | 72.5% (0.4 off) | **56.6% (16.3 off)** |

- **Stoppage rule (±8 s, team median speed under 0.7 m/s): passes its rule set in advance** (found unchanged, touch count
  -2.2% -> -3.4%, passes and completion unchanged). It barely fires here. Adopted, not yet in the pipeline.
- **Passes and completion pass the bar on all three QF-2 windows**; QF-1 still fails on extra touches.
- **Team possession fails here**, 16.3 points off: the first window over 10.
  - In a lopsided window (73/27), wrong-team touches (15%) pull the split toward 50/50.
  - Dead time is also held as possession: the run holds the ball for 93% of the window, the labels for 64%.
  - The old rule's 0.4 is luck: it finds 46% of touches and has 64% of their teams right.
- Possession variants on all five windows (gap to the labels, points; QF-1 w1, QF-1 w2, QF-2 w1, QF-2 w2, QF-2 w0):
  - hold to the next touch, 10 s cap (now): +4.1 / +6.0 / +4.5 / +1.2 / -16.3;
  - caps of 5 s / 3 s: worst -12.9 / -10.3;
  - stopping at a ball unseen for 1 s, or skipping stoppage-rule time, or both: worst -12.8 to -15.7;
  - each team's share of touches: +3.1 / +5.0 / +5.2 / +5.6 / -9.1 (within 10 on all five, but chosen after seeing this
    window).
- By the ADR-0011 rule (every labelled window within 10 points), **team possession is withheld again**: the model
  config's `validation.possession_share.passes` is false, and the reports show `ball_events_unvalidated`.
- A coarser claim, "who had more of the ball" (even when 45-55%), is right on all five windows. That too was chosen
  after seeing them.

### Round 14 (2026-11-02): possession as "who had more of the ball"

adityanair's call: show possession as who had more of the ball: even, or the team with more. The test is the next
labelled window.
- **Rule** (`game_analytics.possession_call`): even when team A's share is within 5 points of 50%, else the team with
  more. The report, the scorer and the model evidence share it.
- **All five windows, official scorer (labels / run):**
  - QF-1 03:00-08:00: even / even (46.3% / 50.5%);
  - QF-1 16:00-21:00: B / B (35.5% / 41.5%);
  - QF-2 05:00-10:00: A / A (62.6% / 67.2%);
  - QF-2 15:00-20:00: A / A (55.7% / 56.9%, near the band's edge);
  - QF-2 00:00-05:00: A / A (72.9% / 56.6%).
- Chosen after seeing all five; `validation.possession_edge` records that, and the next labelled window is its first
  clean test. The scorer reports `possession_edge` in `proposed_bar.checks` for every window.
- **Report `post_game_report/0.7.0`:** with only the call validated, possession is directional with
  `possession_edge_only`. `team_possession.edge` holds the call and its band, `teams` (the percentages) is null, and the
  insight card reads "<team> had more of the ball." or "Possession was about even." with no number.
- QF-1 reanalysis: "team_a had more of the ball." QF-2 stays withheld by its unvalidated calibration.

### Round 15 (2026-11-02): the stoppage rule in the pipeline

`touch_detection` now drops candidates while play is stopped. The config's `decisions.stoppage` is `span_s 8.0` and
`max_team_speed_mps 0.7`: the team median speed over ±8 s (speed over ±1/6 s, at least four team players). Team speed
is computed as the position frames stream past, so memory is flat. `candidates_in_stoppages` is reported per run.

It reproduces the harness numbers on all five windows:
- QF-1 16:00-21:00: touches +33%, passes +39%, completion +13.9 points, tackles 12 (labels 3), possession gap 2.5;
- QF-2 00:00-05:00: touches -3%;
- the other windows: unchanged.

The "who had more of the ball" call is still right on all five. Whole matches lose about a tenth of their touches,
mostly in unlabelled stoppages such as half-time: QF-1 794 -> 690 (217 candidates in stoppages), QF-2 836 -> 749 (177).

QF-1 still fails passes: +44% / +39%, completion 12.9 / 13.9. What is left is mostly duplicates (round 11).

### Round 16 (2026-11-03): duplicates and pass counts across matches (nothing adopted)

Base: the pipeline's touches with the stoppage rule (rounds 13 and 15), on all five labelled windows.

**A learned duplicate check.**
- The question: for a touch within 1.5 s of the previous kept touch, is it a new touch or the same one twice?
- Training pairs per window: 17-28 extras next to a real touch, 53-113 real.
- Nine features: the gap, same player, same team, ball moved, both probabilities, velocity change, ball speed after, and
  distance to the player. Logistic regression, leave one window out, threshold by an inner leave-one-out.

| Window | Touches | Passes | Completion gap |
|---|---|---|---|
| QF-1 03:00-08:00 | +39% -> +37% | +44% -> +41% | -12.9 -> -13.9 |
| QF-1 16:00-21:00 | +33% -> +22% | +39% -> +29% | +13.9 -> +23.7 |
| QF-2 windows | 2-5 points more under-count | about flat | about flat |

The features barely separate duplicates from quick real touches. The strongest weights are the touch's own probability
(-0.56) and the ball speed after it (+0.41). Not adopted.

**Why one threshold cannot serve both matches.** Real touches per candidate: QF-1 0.31-0.36, QF-2 0.58-0.60. QF-2 is
faster, at 38-43 touches a minute against about 25.
- The classifier's summed probability estimates the count at -12% / -17% on QF-1 and -44% to -47% on QF-2. It is
  calibrated to QF-1, its training match, and so not usable as a count.

**Team pass share** (completed passes, team A's share, labels vs run):

| | QF-1 03:00-08:00 | QF-1 16:00-21:00 | QF-2 05:00-10:00 | QF-2 15:00-20:00 | QF-2 00:00-05:00 |
|---|---|---|---|---|---|
| Labels / run | 48% / 55% | 32% / 31% | 63% / 72% | 53% / 66% | 77% / 70% |

"Who made more passes" (even within 5 points) is right on 3 of 5, so it is not shown.

**Where this leaves passing.** Counts and completion pass on QF-2 and fail on QF-1. The remaining errors come from tempo
differences between matches and from who-touched-it (round 12), not from a missing rule. The next evidence has to be
more varied labelled matches (the first Pro Kick pilot matches) and better ball positions (the 12 MP recording test).
Scratch: `deadball/dupes_learn.py`, `expected_count.py`, `pass_share.py`.

### Round 17 (2026-11-28): one cause per error, and touches per person

Two research tools, no pipeline change; the plan that follows from them is `docs/product/BALL_STATS_PLAN_2026_12.md`.

- `research/diagnose_ball_events` redoes the touch stage with its internals kept (749 QF-2 touches, identical to the
  pipeline) and gives every missed touch, extra touch and wrong player one cause.
- `research/person_touch_counts` counts touches per person through the QF-1 identity labels, as a player would see
  their own number, on the 27 Nov re-runs with no tags, 9 tapping and all 18 tapping.

Five windows pooled (main's classifier, the round 15 numbers unchanged):

| Errors | Causes |
|---|---|
| 250 extra touches | dead ball 44%; duplicate within 1 s 48% (same player 23, opponent 16, teammate 9); ball-track jump 1% |
| 219 missed touches | ball lost while a camera sat on a spare ball 37% (QF-2 only, 79 of its 185); two touches within ~0.9 s, one kept 29%; toucher without a team 6%; real ball rejected by fusion 6%; no contact signal 6%; ball far from the player 5% |
| 149 wrong players | duel 36%; ball position 3 m or more off 26%; one person split into two ids 16%; fusion picked the other camera 1% |

Per person on QF-1's ten minutes: within 25% of their labelled touches 14% (no tags), 8% (9 tapping), 42% (all 18);
touches credited to the right person's row 40% / 49% / 56%. A "busier than most of your team" band has a rank
correlation of 0.0-0.43. The row-level "players within 25%" above (18-46%) flatters what a player sees.

### Round 18 (2026-11-28): each team's totals, dead balls across matches, and pictures of the errors

**Each team's totals.** A team stat shows each team's own count, so the scorer now reports `team_totals` per team
and three checks (`team_touch_counts`, `team_pass_counts`, `team_completion`). Main's touches, five windows:

| Window | Team touches A / B | Team passes A / B | Completion gap A / B (points) |
|---|---|---|---|
| QF-1 03:00-08:00 | +39% / +38% | +70% / +21% | 13.8 / 11.7 |
| QF-1 16:00-21:00 | +32% / +33% | +47% / +33% | 6.8 / 19.4 |
| QF-2 05:00-10:00 | -1% / -22% | +11% / -14% | 1.6 / 9.9 |
| QF-2 15:00-20:00 | -7% / -18% | +16% / -22% | 3.6 / 13.4 |
| QF-2 00:00-05:00 | -13% / +22% | 0% / +20% | 4.0 / 12.7 |

Team touches pass on one window, team passes on none. QF-2's pooled counts passed because one team's misses
cancelled the other's extras: QF-2 has as many extra touches as QF-1 (137 against 113), offset by misses while its
right camera sat on a spare ball. The report's team gates (0.10.0 on main; built as 0.9.0) stay closed; the evidence is in the model config.

**A dead-ball state does not transfer between the two matches (nothing adopted).** Logistic regression on per-second
signals (ball speed, team speed relative to the match, ball seen, ball off the pitch, distance to a line), smoothed
over time, trained on one match and tested on the other:
- trained on QF-1, it calls 25-29% of QF-2's live play dead (ball found 0.68 -> 0.57) because it leans on "ball not
  seen", and QF-2's ball goes unseen while its camera is stuck;
- trained on QF-2, it barely touches QF-1 (counts +39 / +33% -> +39 / +26% at best);
- without the coverage signals it no longer hurts QF-2 but leaves QF-1 at +39 / +21-30%.
Re-test once QF-2's camera is fixed (the still-lock Colab test), when the coverage confound is gone.

**Times on the ball (consecutive touches by one player counted once) is not a clean fix either.** Contact sheets show
most same-player "duplicates" are dribble contacts the tap-along counts as one spell. Counting spells on both sides:
QF-1 +39 / +33% -> +33 / +17%, but QF-2 -9 / -12 / -3% -> -22 / -25 / +6%, because QF-2's misses weigh more.

**Tools.** `research/refuse_ball` redoes post-filter, fusion and touches from raw tracks with clip results spliced in
(reproduces both runs' ball timelines exactly, 3 s). `research/ball_events_evidence` draws, per window, a timeline
(labelled against run touches, dead balls shaded, ball found, camera on a still object) and contact sheets of extra,
missed and wrong-player touches (three crops around each, with the ball, the credited and the labelled player).

### Round 19 (2026-11-28): dead balls judged touch by touch (candidate, waiting for the still-lock test)

How the 66 labelled stoppages start and end, from what the run saw:
- they start with the ball seen leaving the pitch: in 62 of 66 its raw projection is over 0.3 m outside within 2 s of
  the stoppage mark. But the ball is also "seen out" about 3 times per minute of live play (balls in the air project
  outside, the cage), and real touches often follow those;
- they do not end with a placed ball: only 1 of 66 restarts has the ball still for a second before it. 5-a-side
  restarts are quick;
- 85 of the 113 dead-ball extras are in stoppages of 5-20 s.

So no per-second state; instead `research/dead_ball_touches` judges each kept touch, real or dead-ball extra, from
positive evidence: time since the ball was last seen out and how far, ball speed before and after, the player's speed,
team speed over +-3 s and +-8 s relative to the match, distance to a line, contacts within +-3 s, the two cameras'
disagreement on the ball (in the air or in hands), and the previous touch.

- Trained on one match, tested on the other: AUC 0.85 (QF-1 -> QF-2) and 0.87 (QF-2 -> QF-1). The ranking transfers;
  the probability scale does not (a QF-1 threshold drops 27 of QF-2's 400 real touches, a QF-2 one only 7 of QF-1's
  54 dead extras).
- Trained on the other four windows (both matches), threshold losing 2% of their real touches:

| Window | Dead extras dropped | Real touches lost | Touches | Real (precision) |
|---|---|---|---|---|
| QF-1 03:00-08:00 | 10 / 23 | 1 / 109 | +39% -> +30% | 0.63 -> 0.67 |
| QF-1 16:00-21:00 | 5 / 31 | 0 / 76 | +33% -> +27% | 0.60 -> 0.63 |
| QF-2 05:00-10:00 | 13 / 18 | 8 / 130 | -9% -> -20% | 0.75 -> 0.80 |
| QF-2 15:00-20:00 | 5 / 17 | 8 / 149 | -12% -> -18% | 0.78 -> 0.79 |
| QF-2 00:00-05:00 | 11 / 22 | 2 / 121 | -3% -> -11% | 0.70 -> 0.75 |

Precision rises on every window; the counts move toward the labels on QF-1 and away from them on QF-2, whose counts
were right only because its misses (the stuck camera) cancelled its extras. Not adopted: it is to be tested together
with the still-lock setting, which should give QF-2 its missed touches back. `research/still_lock_decision` scores
the Colab results by the rule fixed in the notebook (smoke-tested end to end, 80 s).

### Round 20 (2026-11-28): the still-lock Colab test fails its rule (two spare balls), and dead balls on top

Colab T4, phase2i, the 10 window clips (60 s warm-up, none for QF-2 00:00) tracked twice in one session: `base` (the
AWS runs' config) and `still` (`...field_of_play.still_lock.json`: still share 0.9, off the pitch by over 0.5 m). Each
label's results were spliced into the AWS runs' raw tracks, re-fused (`refuse_ball`) and the touches redone and scored
(`still_lock_decision`, 83 s). Evidence: `evidence/benchmarks/still-lock-window-test-2026-11-28/summary.json`.

**Verdict by the rule fixed before the run: fail** (1 lock gone: no; 2 QF-2 found +3 / real -3: +1.9 / -2.1, no; 3 no
window 3 points worse: no; 4 QF-1 within 2 points: yes). The ball default is unchanged.

- The lock stayed on two of QF-2's three windows: on 05:00-10:00 and 15:00-20:00 the still-lock output is identical to
  base, with the right camera on the spare balls for 83% and 74% of its ball frames. On 00:00-05:00 it let go (77% to
  11%), and the right camera kept 2.45 times the ball frames after the post-filter (2,231 to 5,467).
- Why it stayed: the "spare ball" is two balls side by side by the parked bikes, about 10 px apart in the right camera
  and about 0.65 m behind the goal line (`output/ball_events_evidence_2026_11_28/still_lock/two_spare_balls_*.png`).
  The rule pools every sighting within `static_spot_cell_px` (12 px) into one place and needs 90% of them within 6 px
  of their median. The local search returned the second ball as well in 22 of 120 sampled frames on 05:00-10:00
  (never learned) and 6 of 90 on 00:00-05:00 (learned), measured with the phase2i detector on the Mac. The balls are
  also only about 0.15 m beyond the 0.5 m guard, which is read from 8 px mask cells.
- Where the lock went (00:00-05:00), QF-2 errs like QF-1: touches found 0.68 to 0.74 but real 0.70 to 0.65; the touch
  count -3% to +15%, passes +7% to +30%; team A touches -13% to +8%, team B +22% to +32%. Its near-right counts were
  the stuck camera hiding extras.

With the dead-ball filter of round 19 on top (trained on the other four windows of the same label, 2% real loss):

| Window | Base | Still-lock | Still-lock + dead-ball filter |
|---|---|---|---|
| QF-1 03:00-08:00 | touches +41%, passes +46% | +40%, +48% | +31%, +35% (dead 10/27 dropped, real 2/108 lost) |
| QF-1 16:00-21:00 | +35%, +39% | +36%, +39% | +28%, +32% (5/33, 2/77) |
| QF-2 05:00-10:00 (lock stayed) | -9%, 0% | -9%, 0% | -17%, -8% (11/18, 5/130) |
| QF-2 15:00-20:00 (lock stayed) | -12%, -1% | -12%, -3% | -18%, -8% (5/15, 9/150) |
| QF-2 00:00-05:00 (lock went) | -3%, +7% | +15%, +30% | +6%, +18% (14/35, 2/132) |

(The Colab base differs from the AWS runs by a point or two: each clip starts its tracker fresh 60 s before the
window.) Where both cameras see the ball, both matches over-count; the dead-ball filter takes 8 or 9 points off each
such window, and what is left is mostly duplicates and the dead balls it misses (round 17's causes).

The real tracker on the Mac (phase2i on MPS, the 15:00-20:00 clip's first 90 s) confirms the cause there too: the
place started over 50 times, each time with 14-48% of its sightings on the second ball. Fix, opt-in:
`static_spot_split_neighbours` (`...field_of_play.still_lock_split.json`) hands a still neighbour's sightings to a place
of its own, off the pitch only (`product_pipeline/BALL_TRACKER_STILL_LOCK_2026_11.md`). On the same 90 s with the
fix, the real tracker learned the spare ball after 900 frames and the right camera's share of ball frames on the
spare balls fell from 76% to 0.7%; on the 05:00-10:00 clip's first 90 s, from 94% (the Colab base) to 2%. Re-test:
`product_pipeline/colab/ball_still_lock_split_window_test.ipynb` (this config only, base reused, about 4 T4-hours),
scored with `still_lock_decision --candidate split`. Its rule judges what the tracker controls (lock gone, QF-2 found
+3, no window losing 3 points of found, QF-1 within 2); the first rule's count checks cannot pass while the touch stage
over-counts, because a camera that sees more of the ball shows more of its extras.

### Round 21 (2026-11-28): duplicate touches, and count rules for team touches

On the still-lock runs (QF-2 00:00 sees the ball; QF-2 05:00 and 15:00 are still stuck), duplicates are as many extra
touches as dead balls: 125 against 128 over the five windows (same player 60, opponent 40, teammate 25).

**They cannot be told from real touches one by one** (rounds 11 and 16 found the same):
- in a player's run of touches (gaps up to 3 s), middle contacts match a tapped touch as often as first ones (69% and
  68%; lone touches 63%): the labels do count a player's repeat touches;
- real second touches are as common as extras even 0.4-0.6 s apart (same player 30 real, 20 extra; opponent 13, 14),
  and in 22 same-player pairs the extra comes first;
- merging two different players' touches when close in time and space (0.6-0.8 s, within 1.5-2.5 m) changes almost
  nothing;
- fake passes move the ball as far as real ones (median 7.1-7.5 m against 6.1-7.8 m).

**Where the extra passes come from** (run passes with no labelled pass, QF-1 03:00 / 16:00 / QF-2 00:00): a touch in a
dead ball 21 / 19 / 30; another player's duplicate, often the ball passing a player, 17 / 12 / 15; the rest are timing
shifts, a wrong player, or a labelled touch the run missed.

**A count can be right when single touches are not.** `research/count_rules` scores each team's counts under the
dead-ball filter (round 19, leave-one-window-out at a set loss of real touches) and `same_player_merge` (a player's
touches within a set time count once, the likelier kept; it never changes passes):

| Each team's counts, A / B | QF-1 03:00 | QF-1 16:00 | QF-2 00:00 | QF-2 05:00 (stuck) | QF-2 15:00 (stuck) |
|---|---|---|---|---|---|
| Today: touches | +38% / +43% | +32% / +38% | +8% / +32% | -1% / -22% | -8% / -18% |
| Today: passes | +73% / +24% | +47% / +33% | +28% / +36% | +11% / -14% | +14% / -22% |
| Dead-ball 2% + same player 0.8 s: touches | +10% / +8% | +9% / +2% | -15% / 0% | -30% / -38% | -35% / -37% |
| passes | +53% / +18% | +65% / +26% | +22% / +16% | 0% / -17% | +10% / -28% |
| Dead-ball 10%: touches | +7% / +11% | +15% / 0% | -7% / -2% | -24% / -35% | -14% / -34% |
| passes | +33% / 0% | +24% / -4% | +12% / +4% | -21% / -19% | +8% / -37% |

Touches found fall from 0.87 / 0.81 / 0.74 to about 0.63-0.77 on the three windows where the ball is seen. Both rules
put every team's touch count within ±20% there; neither brings QF-1's team A passes within 20%, and the 10% filter
leaves a 19-point completion gap on QF-1 03:00.

**Fixed before the split Colab results are scored:** each rule passes if every team's touch count is within ±20% on
all five windows once QF-2's camera is unstuck (the `still_lock_decision --candidate split` bundles); a rule that
passes goes to the pilot-rig windows, which decide. Team passes and completion stay withheld.

### Round 22 (2026-11-28): passes, a fairer yardstick, and what limits them

**A fairer yardstick.** 6-7% of tapped touches have no player box (the click falls too far from any box), and every
labelled pair that touches one is "unknown": never a pass or a tackle. All of the run's moves were counted, so its pass
count was set against a labelled count missing about a tenth of its passes (estimated +9-12% on four windows, +2% on
QF-2 00:00). The scorer now also reports passes like for like (`passes_and_tackles.known_players`,
`team_totals.<team>.pass_count_error_known_players` and `completion_gap_points_known_players`): the run's moves within
the tolerance of a labelled touch with no player are left out. It moves each team's pass error by 0-9 points; the
existing fields are unchanged.

**What limits passes.** Dead-ball 10% touches on the still-lock runs; each team's pass count error (known players),
A / B, with the run given one thing from the labels at a time:

| | QF-1 03:00 | QF-1 16:00 | QF-2 00:00 |
|---|---|---|---|
| The run as it is | +30% / -12% | +24% / -4% | +12% / 0% |
| The labels' team on each touch | +33% / -3% | +18% / +7% | +37% / -12% |
| The labels' player and team | 0% / -3% | +18% / -7% | +24% / -20% |
| No extra touches | +3% / -39% | -18% / -26% | -14% / -20% |
| No extra touches and the labels' player | -30% / -27% | -24% / -26% | -16% / -40% |

With the right player and team on every touch, passes are still up to 24% off; with every extra touch removed they
fall 14-40% under. A pass needs two touches in a row, both found and both credited to the right player, so the run's
misses (it finds 68-87% of touches) and its extras compound instead of cancelling. Requiring a completed pass to move
the ball 2-3 m only moves error between the teams (QF-1 03:00: A +30% -> +13%, B -12% -> -21%, completion gap
20.5 -> 28.5 points).

**So team passes and completion wait for better touches, not a counting rule:** touches found and real both near 90%,
and the right player near 90% (today 68-87%, 60-79% and 63-82%). Directions after the pilot: quick touches lost to the
0.4 s merge in fast play (29% of misses), ball positions (the 12-MP recording test), and identity (players' tags; a
team constraint on merges, which have none).

### Round 23 (2026-11-28): quick touches are not recoverable on this ball track (nothing adopted)

The touch stage keeps the likeliest candidate within 0.4 s (`decide`). On the still-lock runs, merged quick touches are
the largest cause of missed touches after the stuck camera: 69 of 207 missed, against 64 for the camera on the spare
balls, and no other cause above 13.

**What the merge drops** (`research/quick_touches`, five windows): 507 candidates, of which 48 (9%) are a missed
labelled touch. By who took the candidate's place: same player 9% real, opponent 15% (12% on the three windows where
the ball is seen), teammate 4%. A wider chain is rare (25 drops more than 0.4 s from the touch that kept them).

**The real and the junk ones look the same:** probability 0.24 against 0.26, the other candidate's 0.43 against 0.41,
ball travel between them 1.4 m against 1.5 m, players apart 1.3 m against 1.1 m, velocity change 3.5 against 4.0 m/s,
distance to the player 1.0 m against 1.2 m (medians). The junk is not the fused track switching cameras: within 0.1 s of
a switch sit 20% of junk candidates, 19% of real touches.

**The contact signal is not the limit:** quick touches (another labelled touch within 0.4 s; 40 of 397 on the three
windows) have a contact peak within 0.2 s as often as the rest (75% against 83%), at 3.4 peaks per labelled touch. A
least-squares contact signal (a line fitted on each side instead of three points) gives the same recall at the same
number of peaks; fitting over 8 frames thins the peaks to 2.9 per touch but loses quick touches (66%).

So the merge is right for this ball track: every real contact comes with about two junk peaks that look like it.
Round 6 measured the trade the other way (a 0.27 s merge on QF-2 15:00: found +4 points, real -12). Quick touches are
10% of touches; recovering them needs a ball track with less wobble around a contact (the 12-MP recording test), then
re-running `research/quick_touches`.

### Round 24 (2026-11-28): dead balls judged with their neighbours

**Where the per-touch filter misses** (still-lock runs, five windows, 66 labelled stoppages, 128 dead-ball extras):

| Stoppage length | Stoppages | Dead-ball extras | Caught at 2% / 10% real loss |
|---|---|---|---|
| under 5 s | 20 | 9 | 0 / 3 |
| 5-15 s | 36 | 70 | 23 / 44 |
| 15-30 s | 8 | 34 | 22 / 27 |
| 30 s or more | 2 | 15 | 0 / 7 |

Misses come in whole stoppages: on QF-2 00:00 a 10 s stoppage holds 7 extras and none is caught at 2%; QF-1
16:00's 39 s and 32 s stoppages hold 15, none at 2%. Where a stoppage is partly caught, its neighbours are often not.

**A touch's dead-ball log-odds averaged with its window's touches within 5 s**
(`dead_ball_touches.leave_one_window_out_smoothed`; the model that never saw the held-out window scores every touch,
and the threshold loses a share of the other windows' real touches), pooled over the five windows:

| | 2% setting: dead caught / real lost | 5% | 10% |
|---|---|---|---|
| Each touch alone (round 19) | 45 of 128 / 3.4% | 60 / 6.5% | 81 / 11.9% |
| With neighbours within 5 s | 56 / 2.8% | 69 / 5.9% | 88 / 10.7% |
| With neighbours, own score weighted 3 | 53 / 3.0% | 70 / 6.2% | 94 / 11.1% |

Within 3 s helps less, within 8 s is worse (it reaches into live play).

**Each team's counts, A / B** (`count_rules --neighbours-s 5 --own-weight 3 --real-loss 0.10 --same-player-s 0`;
passes and completion like for like with the labels' known players):

| | QF-1 03:00 | QF-1 16:00 | QF-2 00:00 | QF-2 05:00 (stuck) | QF-2 15:00 (stuck) |
|---|---|---|---|---|---|
| Touches | +7% / -2% | -6% / -2% | -9% / -4% | -24% / -33% | -14% / -24% |
| Passes | +23% / -30% | 0% / -7% | +8% / -8% | -26% / -25% | +2% / -39% |
| Completion gap (points) | 18.1 / 18.9 | 0.0 / 8.4 | 3.9 / 4.9 | 2.3 / 10.2 | 5.5 / 11.0 |

On the three windows where the ball is seen, every team's touch count is within 10%, and passes within 10% on QF-1
16:00 and QF-2 00:00: dead-ball knock-abouts were most of their extra passes. QF-1 03:00's passes go wrong in opposite
directions per team, the mark of team errors (rows the run gives the other team, round 22), not dead balls. Touches
found fall to 0.65-0.74. The span, the weight and the 10% were chosen on these five windows.

**Added to the check fixed before the split Colab results are scored:** rule C (this filter, no same-player merge)
alongside rules A and B of round 21; each passes if every team's touch count is within ±20% on all five windows once
QF-2's camera is unstuck. Team passes are reported for each rule against the same ±20% per team (known players); QF-1
03:00 already fails it. The pilot-rig windows decide.

### Round 25 (2026-11-28): team errors are duels; four fixes tried (nothing adopted)

**What they are** (`research/team_errors`, still-lock runs). Matched touches with the wrong team: QF-1 03:00 27 of 108
(25%), 16:00 13 of 77, QF-2 00:00 25 of 132, 05:00 14 of 130, 15:00 25 of 150. By cause over the five windows: given
to an opponent's row (a duel or a crowd) about 80%; the labelled player's row has no team, 20 of 104 (split-off pieces
of a player's track, under 15% presence, are left out of the team step, so the run cannot credit them); rows that the
labels put on both teams, 2-4 a window; a whole row on the wrong team, once. When the run gives a touch to an opponent,
the labelled player is the second nearest in 49 of 71, a median 0.85 m further away, within 1 m in 54%; on the touches
it gets right, the runner-up is a median 2.2 m away.

**Fixes tried for who touched it** (the right player on the 579 matched touches with a labelled player; today 73.1%):
- the team of the touches around it (Viterbi over the window's touches; distance spread 0.5-1 m, 0.8 to stay with the
  team): team accuracy falls (QF-1 03:00 80% -> 78-79%, 16:00 86% -> 82-83%) and team touch counts skew, because the
  run's own extras and misses break the sequence it leans on;
- the ball's motion (away from the kicker after the contact, towards the receiver before): 73.9% at best (20 fixed, 15
  broken);
- image space (the teamed player box holding the ball, within 2 frames, in either camera): 71.6% (31 fixed, 40
  broken); used only when clear, 73.7%;
- the split-off rows given the labels' team (an upper bound, in sample): team accuracy up 2-3 points (QF-1 03:00
  80% -> 83%); QF-1 03:00 passes +23% / -30% -> +20% / -18%, completion gap for B 18.9 -> 7.4 points.

Who touched it in a duel is at the limit of these positions (players about 80 px tall). The one concrete lever is
giving split-off rows a team from their colour profile, with the kit gate that keeps referees out: a change to the
team step (`team_detection`), validated against the labels' teams for those rows.

### Round 26 (2026-11-28): touch teams for teamless rows (built, off by default)

`team_detection`'s `touch_team_min_observations` (0 = off; run here at 8, set before any result): a row the report
leaves teamless gets a team for the touch stage only (`touch_team_map`; `run_game` fills it in on the positions it
hands `detect_touches`, `touch_detection.with_touch_teams`; `touch_internals` and `reanalyse_touches` read it from
`team_identification.json`). Player rows, team maps, renders, metrics and the report are unchanged, and with the option
off the team step writes exactly what it did. `research/touch_teams` re-runs the team step on a bundle (colours
sampled again, about 3 minutes a match): the core players' teams came out identical on both matches.

**Which rows, and the rule.** First version: split-off pieces (under 15% presence) with at least 8 colour samples, the
display's 0.15 margin floor and the kit gate. On QF-2 it teamed 1 of the 8 teamless rows the labels clicked: those
were core players (present 16-92% of the match) left uncoloured because QF-2's kits are close (margins 0.07-0.14),
two of them just over the kit gate. Their nearer kit matched the labels on all five. So the touch team is now the
nearer kit inside the auto-seed kit gate, unless the call is a coin flip (`low_confidence_margin`), for split-off
pieces and for players left unassigned for a low margin; without a kit gate (seeds from a file) the display floor
stays, so a referee cannot pass. This rule was chosen after looking at those five rows (in sample).

**Against the labels' team** (teamless rows clicked as the toucher): QF-1 4 of 7 rows teamed, 3 right (9 touches
right, 2 wrong); QF-2 5 of 8 teamed, 5 right (13 touches right, 0 wrong; in sample).

**Rule C with and without touch teams** (each team A / B; passes and completion like for like):

| | QF-1 03:00 | QF-1 16:00 | QF-2 00:00 | QF-2 15:00 (stuck) |
|---|---|---|---|---|
| Right player | 70% -> 73% | 80% -> 83% | 73% -> 74% | 67% -> 71% |
| Right team | 80% -> 84% | 86% -> 88% | 80% -> 81% | 85% -> 89% |
| Touches found | 0.74 -> 0.79 | 0.68 -> 0.68 | 0.65 -> 0.69 | 0.67 -> 0.65 |
| Touches | +7/-2% -> +8/+16% | -6/-2% -> -12/0% | -9/-4% -> -10/+16% | -14/-24% -> -18/-16% |
| Passes | +23/-30% -> +30/-15% | 0/-7% -> -6/-7% | +8/-8% -> +6/+12% | +2/-39% -> -2/-13% |

QF-2 05:00 (stuck): right team 91% -> 90%, passes -26/-25% -> -32/-19%. Wrong-team touches on QF-1 03:00 fall from 27
to 21 of 108 (production touches; the teamless cause 6 -> 2).

Real but modest, as the upper bound of round 25 said: attribution up 1-4 points on four windows and more labelled
touches found where teamless players touch the ball; team touch counts stay within 20% but less tight; QF-1 03:00's
passes still fail. Off by default; carried as a variant (rule C with touch teams) for the split Colab results and
the pilot-rig windows. Evidence: `evidence/benchmarks/touch-teams-2026-11-28/summary.json`.

### Round 27 (2026-11-28): tackles are swamped by team errors (nothing adopted)

`research/tackles` (rule C touches on the still-lock runs; the scorer's own sequences, labels and run alike). A tackle
is a change of team between two consecutive touches under 3 m apart.

| | QF-1 03:00 | QF-1 16:00 | QF-2 00:00 | QF-2 05:00 (stuck) | QF-2 15:00 (stuck) |
|---|---|---|---|---|---|
| Tackles, labels / run | 3 / 15 | 3 / 8 | 8 / 19 | 13 / 8 | 10 / 8 |

8 of the run's 58 tackles match one of the labels' 37. The other 50: a touch the labels give to the same team as the
one before (a duel credited to the opponent) 11; an opponent's duplicate as the winning or losing touch 17; a dead
ball 5; a labelled touch missed in between 4; a change of team of 3 m or more in the labels (an interception) 4; other
duplicates and unknowns 9.

**Two steadier counts tried, the same rule on labels and run:**
- balls won that stick (the winner also has the next touch): tackles alone are too few to judge (QF-1 03:00 A 1 / 5,
  B 2 / 2); tackles and interceptions together are still about twice the labels' (QF-1 03:00 13 / 27, 16:00 6 / 13,
  QF-2 00:00 16 / 25);
- possession changes between spells of at least 1 s: within 30% on every window (QF-1 03:00 26 / 31, 16:00 21 / 15,
  QF-2 00:00 28 / 28), but its two teams' counts differ by at most one by construction, so it says how often the ball
  changes hands, not who won it.

Every touch on the wrong team makes up to two changes of team, and 14-20% of touches are on the wrong team (round 25),
so fake changes outnumber the real ones. Tackles need touch-level team accuracy near 97%, against 80-86% today: duel
attribution, not a counting rule. Withheld for the pilot; re-run `research/tackles` on better footage.

### Round 28 (2026-11-28): the still-lock fix passes its rule; rule C passes the touch-count check

Colab T4 re-run of `...field_of_play.still_lock_split.json` (code c41a835) on the ten window clips; the first test's
base reused. `still_lock_decision --candidate split`; evidence
`evidence/benchmarks/still-lock-split-window-test-2026-11-28/summary.json`; picture
`output/ball_events_evidence_2026_11_28/still_lock/qf2_right_ball_x_base_vs_split.png`.

**The fix passes the rule written in the notebook** (the tracker-only rule): the lock is gone on all three QF-2
windows (right camera's ball frames on the spare balls 83% -> 0%, 74% -> 0%, 77% -> 1%; kept after the post-filter
1,745 -> 6,481, 2,312 -> 5,910, 2,231 -> 5,592); QF-2's touches found +7.0 points (QF-2 15:00 0.69 -> 0.79); no window
loses touches found; QF-1 unchanged. The first rule fails on counts, as round 20 said it would: real touches -5.9
points, and QF-2 now over-counts like QF-1 (touches +7% / +7% / +17%, passes +18% / +27% / +37%).

**The touch-count check fixed before this run** (every team within 20% on all five windows, the QF-2 windows now
unstuck):

| Each team's touches, A / B | QF-1 03:00 | QF-1 16:00 | QF-2 05:00 | QF-2 15:00 | QF-2 00:00 | Passes |
|---|---|---|---|---|---|---|
| Rule A (dead-ball 2% + same player 0.8 s) | +12 / +3% | 0 / -2% | -18 / -28% | -18 / -20% | -15 / +2% | fails |
| Rule B (dead-ball 10%) | +12 / +13% | +6 / 0% | -15 / -21% | -6 / -17% | -7 / +2% | fails |
| **Rule C (dead-ball with neighbours)** | +15 / +5% | 0 / 0% | -18 / -18% | -6 / -11% | -12 / -2% | **passes** |
| Rule C with touch teams | +12 / +25% | -9 / 0% | -20 / -8% | -16 / -4% | -11 / +18% | fails |

Rule C's worst team is QF-2 05:00 A at -18.5%. Team passes (known players) within 20%: rule C 6 of 10, with touch
teams 7 of 10, A and B 5 of 10. Team touches are the candidate stat for the pilot, under rule C; the pilot-rig windows
decide. No default changed: the still-lock fix becomes the ball default only with Aditya's OK and the ADR-0004
per-camera benchmark.

### Round 29 (2026-11-28): rule C in the pipeline, team touches still gated

Built on Aditya's "Yes, build it" (rule C and the team touches gate). Evidence
`evidence/benchmarks/dead-ball-filter-pipeline-2026-11-28/summary.json`; bundles, diagnoses, scores and pictures in
`output/ball_events_evidence_2026_11_28/dead_ball_filter/`.

**What runs.** `dead_ball_filter` (product module) is rounds 19 and 24's dead-ball model inside `detect_touches`:
after the decision and the keepers' teams, each touch gets its 12 features, the model's log-odds averaged with the
touches within 5 s (own weight 3), and `dead_ball: true` over the threshold (-1.0246: loses 10% of real touches after
the average). The model is `configs/dead_ball_filter.v1.json`, trained on all five windows (627 real, 159 dead, 160
other) by `research/train_dead_ball_filter`, which reproduces the file exactly; `touch_classifier.v1.json` names it
under `decisions.dead_ball`, so it is on by default. A marked touch is kept: it holds the ball for possession (removing
them turned one who-had-more call wrong, round 24) but is not counted as a touch, pass or tackle (`game_analytics`
totals, `team_ball_stats`, per-player touches, the scorer). Research that judges the filter itself loads the model
with `load_touch_model(with_dead_ball=False)`.

**Same as the harness.** `reanalyse_touches` on the split bundles marks the same touches as `touch_harness` (QF-1
190 of 190, QF-2 218 of 218). Possession, its five-minute stretches and who had more are identical with and without
the filter. Totals: QF-1 touches 695 -> 505, passes 359 -> 260, tackles 78 -> 56; QF-2 829 -> 611, 412 -> 299,
66 -> 44.

| Each team's touches, A / B | QF-1 03:00 | QF-1 16:00 | QF-2 05:00 | QF-2 15:00 | QF-2 00:00 |
|---|---|---|---|---|---|
| Leave one window out (the evidence, round 28) | +15 / +5% | 0 / 0% | -18 / -18% | -6 / -11% | -12 / -2% |
| Shipped model (in-sample: it saw every window) | +15 / +8% | -3 / -3% | -15 / -18% | -7 / -10% | -9 / -2% |

In-sample the filter costs 70 of 804 labelled touches (8.7%; `diagnose_ball_events` now names this cause
`dead_ball_filter`) and leaves 38 extras inside labelled dead balls. Team passes (known players) within 20% on 5 of
10 team-windows.

**The gate.** The dead-ball model holds the team touches verdict, because the check was made with it on:
`validation.team_touches` records the five windows (pass, worst 18.5%) and the ground (`this_ground.passes: null`:
two labelled windows of a pilot-rig match needed), and `passes: false`. So `touch_model_summary` gives
`team_touches_validated: false` and the report withholds team touches (`ball_events_unvalidated`) on QF-1 and QF-2;
the match checks pass (ball found 73.6% / 77.1%, still objects at most 1.3%). On a scratch copy with `passes: true`,
QF-1's team touches become directional (`team_ball_estimate`, about 284 and 221) and passing and tackles stay
withheld.

**Pictures.** `ball_events_evidence --timelines-only` draws the marked touches as grey ticks under the run's touches
(`pictures/*_timeline.png`); most sit in the shaded labelled dead balls, and where they fall on live play the red
crosses show the real touches lost.

Renders: the touch-sequence image draws marked touches grey and counts only the rest; the passing network places
players by counted touches. `touch_events.csv` gains `dead_ball` and `dead_ball_score`. Next: two labelled windows
of a pilot-rig match decide whether team touches open (`count_rules` rule C, then set `passes: true`).

### Round 30 (2026-11-28): team touches opened on the labelled windows

Aditya opened team touches on round 29's evidence rather than waiting for the pilot rig ("Open it now"). The dead-ball
config's `validation.team_touches` now has `passes: true` and records the approval (`opened`);
`train_dead_ball_filter --open-team-touches "<who, date: words>"` writes it (the model is unchanged) and refuses when
the labelled windows fail. Evidence `evidence/benchmarks/team-touches-opened-2026-11-28/summary.json`; bundles
`output/ball_events_evidence_2026_11_28/team_touches_open/`.

Rebuilt with `reanalyse_touches`, the report changes in one block only: on QF-1 `team_ball_stats.touches` is
directional (`team_ball_estimate`), team A 284 and team B 221 for the whole 24.4 minutes; on QF-2 it is withheld for
calibration alone. Team passes and tackles stay withheld (`ball_events_unvalidated`).

The whole-match counts lean on the labelled windows: 10 of QF-1's 24.4 minutes and 15 of QF-2's 23.6 minutes were
labelled. QF-2's split bundle carries the fixed ball track only inside its three windows. Outside them the old tracker
still follows the spare balls, and the still-object post-filter (`ball_static_object_filter`, which does not depend on
the tracker's settings) no longer removes those frames: it needs one 12-px square of sightings that stays within 8 px
for at least half the match, and the only such square around the two spare balls now spans 21,028 frames against
21,239 needed, because the splice cut its early sightings (base: 37,256). So 77% of the right camera's kept ball
frames outside the windows sit in one 24-px spot (base: 12%; still-object removals 237 against 31,484), the run finds
10 counted touches a minute there against 35 inside (QF-1, never stuck: 19 against 23), and QF-2's whole-match totals
from this bundle mean little outside the windows. The filter's before/after comparison is like for like (same ball
track). On the real QF-2 run the report's still-object check reads 75.6% for the right camera and withholds team
stats; the spliced bundle reads 0.7%.

The check has a real gap: a camera counts as stuck only when that rule fires. On QF-2 one of the four 12-px squares
around the two spare balls stayed within 8 px (2.6 px; the other three were 8.6-11.4 px wide, holding 28,500 of the
sightings). A camera stuck for under half a match, or on two balls a little further apart, would not be flagged, and
its team touch counts would come out low without a warning.

Re-check: two labelled windows of a pilot-rig match; if either team is outside 20% on either window, set `passes`
back to false (re-run the trainer without `--open-team-touches`).

### Round 31 (2026-11-28): the stuck-camera check measures the spot directly

Round 30 found the report's stuck-camera check blind to a camera stuck for less than half a match. The post-filter's
report now also gives, per camera and before any filter, the spot holding most of the tracker's ball sightings
(`ball_static_object_filter.top_spot`: of the 5 most crowded 12-px cells, the most sightings within 16 px of a cell's
median, so QF-2's two spare balls 10 px apart count as one) and the camera's frame count. `camera_stuck_on_still_object`
also fires when that spot holds over 25% of the camera's frames and at least 2 minutes. Evidence
`evidence/benchmarks/stuck-camera-check-2026-11-28/summary.json`; bundles
`output/ball_events_evidence_2026_11_28/stuck_check/` (`refuse_ball` with the new code).

| Run | Old measure (removed as a still object) | Top spot, share of frames | Team touches |
|---|---|---|---|
| QF-1 (AWS run) | 0.6 / 1.3% | 5.9 / 3.5% | shown (282 / 223) |
| QF-2 (AWS run) | 0.6 / 75.6% | 3.8 / 76.0% | withheld: stuck (and calibration) |
| QF-2, fix spliced into its three windows | 0.6 / 0.7% | 3.8 / 27.7% | withheld: stuck (was missed) |

On every other run under `output/` with raw tracks: full QF matches as above; Pro Kick game 2 (90 s) 5.1 / 6.4%. Test
clips of 1-10 s read 18-99% and a 90-s QF-2 clip's left camera 30.7% (one spot near the frame's bottom edge for 28 s):
a resting ball is a large share of a short clip, hence the 2-minute floor, which only matters for recordings under 8
minutes. The left camera's most crowded spot on QF-1 and QF-2 is the same point, 4-6% of the match: most likely the
centre spot at kick-offs.


### Round 32 (2026-11-29): the still-lock fix fails the benchmark of record

The ADR-0004 per-camera benchmark (paired_benchmark_v2 on the Mac, rule fixed before the run) fails on one clip:
`prokick_game1_cam0` gains 6 false-sighting frames (bound 5), on players while the ball is out of that camera's view;
the other nine clips are unchanged. The fix stays opt-in, so QF-2's stuck camera is caught by the round 31 check (ball
stats withheld) rather than fixed. Team touches are unaffected on matches whose cameras are not stuck; a stuck match is
withheld. Details and the proposed next step: `product_pipeline/BALL_TRACKER_STILL_LOCK_2026_11.md`; evidence
`evidence/benchmarks/still-lock-benchmark-of-record-2026-11-29/summary.json`.

### Round 33 (2026-11-29): what the benchmark failure means; a retry for stuck slices is proposed

Research on files of earlier runs after round 32, no GPU (`evidence/benchmarks/stuck-camera-research-2026-11-29/`; the
full account is the last section of `product_pipeline/BALL_TRACKER_STILL_LOCK_2026_11.md`).
- The Colab window results re-scored with the dead-ball filter in the pipeline (five windows, 804 labelled touches):
  touches found 65.5% -> 70.2% with the still-lock fix, real touches 77.5% -> 74.9%. Team touch counts are within
  20% on 6 of the 10 team-windows with today's settings (QF-2's windows fail, worst -34.7%) and on 10 of 10 with the
  fix (worst -18.1%).
- A camera stuck like QF-2's shows on every production slice: 46% to 91% of each 148-s slice on one spot, against at
  most 27% on the 30 other slice-cameras of QF-1 and QF-2.
- Dropping short chains of ball sightings (under 5, 10 or 15 frames) loses touches found (65.5% -> 63.2 / 62.4 /
  63.7% with today's settings) for one to two points of real touches. Rejected for the touch stats: do not retry.
- Proposed, not built: re-track only a camera's stuck slices with the fix; the default tracker stays as it is.
