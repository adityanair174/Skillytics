# Ball tracker: a still object that the live memory never learned (QF-2, 2026-11-01)

Status: **opt-in, not promoted.** The product config keeps the strict rule (`static_spot_still_fraction: 0.0`).
The candidate config is `configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.still_lock.json`,
which is the promoted config plus two keys. The GPU clip test is pending.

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

## GPU clip test (pending)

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
