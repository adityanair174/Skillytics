# Ball tracker: a still object that the live memory never learned (QF-2, 2026-11-01)

Status: **opt-in, not promoted.** The product config keeps the strict rule (`static_spot_still_fraction: 0.0`).
The candidate configs are `configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.still_lock.json`
(the promoted config plus two keys; failed its Colab window test) and `...field_of_play.still_lock_split.json` (plus
neighbour splits; passed its Colab window test on 28 Nov, then failed the ADR-0004 benchmark of record on 29 Nov, see
the last section). A stuck camera is caught by the report's stuck-camera check, which withholds that match's ball
stats; it is not fixed.

## What happened

On QF-2 (AWS run `output/aws_pilot/qf2_auto_teams`), the right camera's tracker reported one object at pixel
(270, 618) as the ball in **31,376 of 42,211 frames, 74% of the match**.
- The object projects 0.68 m behind the end line, about 3 m beyond a goal post, and the model scores it 0.74.
- It is in every QF-2 run and in no QF-1 run, although both matches were played at the same ground on the same day
  with the cameras in the same place. So it was most likely a spare ball left there for that match.
- The product's post-filter removed those frames afterwards (`static_object`: 9,158 raw to 1,763 kept in QF-2's
  labelled window). But while the tracker sat on the object, it was not looking for the real ball. In that window,
  the right camera gave the ball in 19% of frames, against 58% on QF-1.
- The labelled-touch ceiling (labelled touches with any contact candidate) is 77% on QF-2, against 89-95% on QF-1.

A per-ground map of still objects from past matches would not have held this object. The fix has to be live.

## Why the live memory missed it

The live memory (`static_spot_memory_enabled`, ADR-0010) promotes a place to a static spot once its sightings stay
within `static_spot_max_wander_px` (6 px) for `static_spot_min_frames` (900). Any sighting outside that span starts
the place over.

A locked object is sighted every frame. Here, 90% of 32,192 sightings lie within 1.8 px of one point, but 1% are
10 px or more away. Replayed through the strict rule, the place started over after a median of 0 frames. The run
created 3 spots on the right camera all match, none of them this object.

## The change

`static_spot_still_fraction` (default 0.0, the strict rule) is the opt-in rule. With it above 0:
- A place keeps its sightings since it was first seen and is judged every `static_spot_survey_interval` frames.
- It starts over when fewer than this share of those sightings lie within `static_spot_max_wander_px` of their
  median. One stray sighting no longer does that; a ball that moves through or around the place still does.
- It becomes a spot once it has lasted `static_spot_min_frames`, as before.

`static_spot_still_off_pitch_m` (default None) limits the tolerant rule to places whose ground point lies more than
this far outside the pitch. On the pitch, every sighting must stay put, as under the strict rule. A ball resting on
the pitch, before a kick-off or in a stoppage, is then never learned by the looser rule; that case cost the benchmark
before (`BALL_WARMUP_SPOTS_2026_10.md`).
- The tracker gets a `still_guard` mask built from the camera calibration with that margin: `ball_tracking`
  builds it, and `research/run_ball_track_v2` takes `--still-guard-mask`.
- Asking for the guard without a mask raises an error.

Candidate: fraction 0.9, off-pitch 0.5 m.

## Replay of recorded sightings (Mac, no detector)

Each camera's recorded ball (AWS runs) was fed to the live memory over the clip-test windows, starting fresh as the
clip test does. It shows how soon a place would be learned, not what the tracker does after letting go.

| Window | Strict rule | Candidate (0.9, off-pitch 0.5 m) |
|---|---|---|
| QF-2 right, spare ball behind the goal | learned 8,790 frames in | **learned 900 frames in** (the minimum) |
| QF-1 right w1, an object behind the far touchline (fence) | not learned | learned 9,064 frames in |
| QF-1 right w2, the real ball resting 3.5 m in front of a goal (58 s) | not learned | not learned |
| QF-1 left w1 (junk) | 7,857 frames in | 8,111 frames in |
| QF-2 left; QF-1 left w2 | none | none |

An earlier version judged only the last 900 frames of sightings, without starting over. It learned the QF-1 w2
resting ball, and a rolling test ball's turnaround point. Counting from first sight fixed both.

## GPU clip test (superseded by the window test below)

- Package: `data_output/ball_track_v2_gt/still_lock_colab`
  - `still_lock_code.tar.gz`, this branch's `product_pipeline/src` and `configs`;
  - `Ball_Test_still_lock.ipynb`.
- Run: phase2i weights with the candidate config, on the same six clips as the phase2j test, on a Colab T4.
- Baseline: that test's phase2i results. They used the same clips and the same code path; the flag is off by
  default.
- Scoring on the Mac: splice each result into the AWS raw tracks, then `annotate_ball_projection_metadata` ->
  `filter_product_ball_tracks` -> `fuse_ball_timelines`, then `touch_classifier`.
  - Unspliced, this reproduces both AWS `ball_timeline.json` files exactly (0 differing frames).

**Decision rule** (fixed before the run):
1. QF-2 right camera, labelled window: more ball frames kept after the post-filter, and fewer frames removed as
   static objects.
2. QF-2 touches: the candidate ceiling up at least 3 points, and touches found up, with the share of real touches
   down no more than 3 points.
3. QF-1, which has no stuck camera: the ceiling and touches found within 2 points, and per-camera kept ball frames
   within 2%.

QF-2's touch labels were not used to design the rule. QF-2's right-camera track was, so QF-2 tests whether fixing
the lock finds touches, not whether the rule generalises; QF-1 is the regression check. The per-camera benchmark of
record (ADR-0004) also runs before any promotion.

## Window test on Colab, 28 Nov 2026: fails its rule

`product_pipeline/colab/ball_still_lock_window_test.ipynb`: the five labelled touch windows (QF-1 03:00-08:00 and
16:00-21:00, QF-2 05:00-10:00, 15:00-20:00 and 00:00-05:00), both cameras, 60 s of warm-up, phase2i, tracked with the
AWS runs' config (`base`) and this config (`still`) in one T4 session. Scored on the Mac with
`research/still_lock_decision` (splice, post-filter, fusion and touches redone). Evidence:
`evidence/benchmarks/still-lock-window-test-2026-11-28/summary.json`; playbook round 20 of
`docs/agent-playbooks/ball-events-benchmark-v1.md`.

**Verdict by the rule fixed in the notebook: fail.** The lock went on one QF-2 window of three.

| QF-2 window, right camera | Base: ball frames on the spare balls | Still | Kept after the post-filter (base -> still) |
|---|---|---|---|
| 05:00-10:00 | 83% | 83% (output identical) | 1,745 -> 1,743 |
| 15:00-20:00 | 74% | 74% (output identical) | 2,312 -> 2,297 |
| 00:00-05:00 | 77% | 11% | 2,231 -> 5,467 |

Why: the "spare ball" is two balls side by side by the parked bikes, about 10 px apart in the right camera and about
0.65 m behind the goal line (pictures in `output/ball_events_evidence_2026_11_28/still_lock/`). The rule judges every
sighting within `static_spot_cell_px` (12 px) of a place as that place's, so the second ball's sightings count as the
first ball moving. Measured on the Mac with the phase2i detector:
- local search around the balls, every 10th frame: both balls in 22 of 120 frames on 05:00-10:00 (never learned), 6
  of 90 on 00:00-05:00 (learned at frame 888);
- the real tracker on the 15:00-20:00 clip's first 90 s (the warm-up and 30 s of the window): the place started over
  50 times, each time with 14% to 48% of its sightings on the second ball, at about (279, 611); only one start-over
  came from the 0.5 m guard.

Where the lock went, QF-2's touches found rose from 0.68 to 0.74, and its touch count went from -3% to +15% of the
labels: the touch stage over-counts as soon as the camera sees the ball (QF-1 runs +35% to +41%). That is a touch-stage
problem, so the rule's count checks (2's real touches and 3) cannot pass for any tracker fix until the touch stage is
fixed.

## Fix: a still neighbour gets a place of its own (opt-in, off by default)

`static_spot_split_neighbours` (config `...field_of_play.still_lock_split.json`, the still-lock config plus this
flag). Off the pitch, when a place is not still enough and the sightings that are not still sit still around a second
point (at least `static_spot_min_hits` of them and most of the others), they move to a place of their own, dated from
their first sighting, and the place is judged without them. Scattered sightings (the object moved) start the place
over as before. On the pitch nothing changes. Sightings still go to the first place within 12 px: assigning them to
the nearest place instead was tried and rejected, because it carves a rolling ball's sightings into small places that
each look still (the tests' rolling ball was learned at its turnaround point, on the pitch).

Checked: scripted two-ball scene (second ball 10.3 px away, seen in one frame of four) learns both balls and follows
the rolling ball, where the still-lock config learns neither and stays locked; single-disc scenes and the on-pitch
guard behave exactly as before (`tests/test_ball_track_manager_v2.py`). Replaying the rule's own code on a QF-2-like
stream (ball one every frame while locked, ball two at its measured spot in 15% to 45% of frames, a survey every 30
frames, QF-2's guard mask; 12 runs at each rate): with the split both balls are learned in 48 of 48 runs, after 900 to
945 frames (900 is the earliest the rule allows); without it in 3 of 48.
The real tracker on the Mac (phase2i on MPS) on the stuck 15:00-20:00 clip's first 90 s, the same stretch as above:
the first spare ball was learned at frame 26,100, 900 frames after its first sighting (8 hand-overs on the way); the
right camera's ball frames on the spare balls fell from 2,029 of 2,667 (76%) to 11 of 1,604 (0.7%), and its ball
frames elsewhere rose from 638 to 1,593 as it searched the pitch (665 broad searches instead of 101). The second ball
was not learned within the 90 s, but the tracker never locked onto it: the broad searches rarely find it.
On the 05:00-10:00 clip's first 90 s (frames 7,200-9,900) the spare ball was learned at frame 8,100, again 900 frames
after its first sighting, and 29 of 1,426 ball frames (2%) stayed on the spare balls, against 2,524 of 2,681 (94%) in
the first Colab run's base over the same frames (T4, not the Mac). The fix also learned a red object 1.6 m beyond the
far touchline, at the seated spectators' feet (pixel 1414, 293), while the match ball was on the pitch; the first
Colab run's still-lock learned the same spot on the 00:00 window.

Next test: `product_pipeline/colab/ball_still_lock_split_window_test.ipynb` runs only this config on the same clips
(base reused), about 4 T4-hours. Its rule, fixed before it runs, judges what the tracker controls: the lock gone on all
three QF-2 windows, QF-2 touches found up at least 3 points, no window losing more than 3 points of touches found, QF-1
within 2 points; counts are judged with the touch-stage fixes. The first rule is reported too
(`still_lock_decision --candidate split`). Not a default until Aditya agrees and the ADR-0004 benchmark is run.

## Window test 2 on Colab, 28 Nov 2026: the fix passes its rule

`ball_still_lock_split_window_test.ipynb`, the ten clips with `...field_of_play.still_lock_split.json` (code c41a835),
the first test's base reused; scored with `research/still_lock_decision --candidate split`. Evidence:
`evidence/benchmarks/still-lock-split-window-test-2026-11-28/summary.json`.

By the rule fixed in the notebook (what the tracker controls), all four checks pass: the lock is gone on all three
QF-2 windows (right camera on the spare balls 83% -> 0%, 74% -> 0%, 77% -> 1%; kept ball frames 2.5 to 3.7 times
base); QF-2's touches found +7.0 points; no window loses touches found; QF-1 within 2 points. The first rule's count
checks fail as expected: with the camera free, QF-2 over-counts like QF-1 (the touch stage's extras), which the touch
count rules handle (playbook round 28).

Not yet the default: that needs Aditya's OK and the per-camera benchmark of record (ADR-0004).


## Benchmark of record (ADR-0004), started 28 Nov 2026: rule fixed before the run

`ab_ball_track_v2_paired_benchmark` on paired_benchmark_v2 (10 camera clips of 45 s, Mac), production config
(baseline) against `...field_of_play.still_lock_split.json` (candidate), the production post stack, the field-of-play
masks of the run of record, and still-guard masks at 0.5 m (`still_guard_masks_0p5m_2026_11_28`, the run of record's
calibrations; night clips have none and run the candidate with the strict rule). Each clip is one camera, scored on
its own. Output `data_output/ball_track_v2_runs/ab_still_lock_split_2026_11_28/` (baseline: the run of record copied
for 9 clips, `anchor_jan19_cam0` re-run first as the reproduction check; `BASELINE_PROVENANCE.md`).

A 45-s clip gives the rule 15 s after its 30-s learning time, so this run mainly checks that the fix does no harm.
Written before any result came in, the fix passes if:
1. the re-run `anchor_jan19_cam0` baseline gives the run of record's boxes (otherwise every baseline is re-run);
2. in total over the 10 clips, visible hits and IoU >= 0.25 hits fall by at most 2 each, and false-sighting frames
   rise by at most 5;
3. no clip loses more than 3 visible hits or 2 IoU >= 0.25 hits, or gains more than 5 false-sighting frames.

The rule is code in `research/still_lock_benchmark_decision` (written and tested before the results):

```bash
R=data_output/ball_track_v2_runs/ab_still_lock_split_2026_11_28
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.still_lock_benchmark_decision \
  --summary $R/ab_summary.json --rerun $R/baseline/anchor_jan19_cam0/detections_coco_baseline.json \
  --record data_output/ball_track_v2_runs/ab_static_spots_30s_2026_10_11/combined/anchor_jan19_cam0/detections_coco_combined.json \
  --out-json $R/decision.json
```

## Benchmark of record: the fix fails its rule (29 Nov 2026)

The run finished at 00:42 on 29 Nov (`decision.json` in the run folder; evidence
`evidence/benchmarks/still-lock-benchmark-of-record-2026-11-29/summary.json`). The Mac hibernated on a flat battery
from 22:58 to 00:25 during the last clip (`qf1_cam1`); the run picked up where it stopped, and that clip's scores equal
the baseline's.

| Check | Result |
|---|---|
| 1. The re-run baseline reproduces the run of record | passes: 1,074 of 1,074 boxes identical |
| 2. Totals within bounds | fails: false-sighting frames +6 (bound +5); visible hits +2, IoU >= 0.25 hits +1 |
| 3. No clip worse | fails: `prokick_game1_cam0` false-sighting frames +6 (bound +5) |

Nine clips are unchanged in every scored number. On `prokick_game1_cam0`, the pilot ground:

| | Baseline | Fix |
|---|---|---|
| Visible hits (of 41 visible frames) | 35 | 37 |
| IoU >= 0.25 hits (of 7 boxed frames) | 2 | 3 |
| False-sighting frames (of 29 frames labelled not visible) | 0 | 6 |

What happened there (looked at by eye: `prokick_game1_cam0_new_false_sightings.jpg` in the run folder):
- The clip has a still object on the far side, at about pixel (880, 205), for its whole length. The fix did its job:
  it split that place into two neighbouring places and refused candidates there 147 times, against 20. The runs first
  differ at frame 15, where the baseline takes the object for 9 frames (15-23) and the fix does not.
- With the object refused, the tracker searched more: 83 full-frame sweeps against 61, 409 broad searches against
  354, 36 track resets against 30, 29 re-acquisitions against 52.
- The six new false sightings are all in the clip's last 2 s (frames 1,283-1,330), on frames the focus-window review
  labelled out of this camera's view (the other camera has the ball visible at frame 1,290). They are low-score boxes
  (0.24-0.39) on players' heads, hands and shoes; three were reported during full-frame sweeps and three by the local
  follow-up of a track. Most likely the extra searches found them; that is not proven.
- Of the two extra visible hits, frame 1,080 is the ball (2 px from the labelled centre, IoU 0.55). Frame 1,050 is a
  player's head 278 px from the ball: the scorer counts any sighting on a visible frame as found
  (`evaluate_ball_track_v2_gt`: "found" alone does not check the position). The real gain is one frame.

Decision: the fix stays opt-in and the product config is unchanged. QF-2's stuck camera is not fixed; the report's
stuck-camera check (playbook round 31) withholds that match's ball stats.

Proposed next step (29 Nov, not started; needs Aditya's go-ahead): make the broad searches that follow a refused still
object stricter about weak, short sightings, then run this benchmark again by the same rule (about 3 h on the Mac, on
the charger) and, if it passes, QF-2's windows on Colab (about 4 T4-hours). The change would be tuned on the clip that
failed, so a pass would show it no longer harms these 10 clips, not that it never will.
