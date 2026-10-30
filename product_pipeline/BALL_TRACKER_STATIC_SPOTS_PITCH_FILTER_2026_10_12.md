# Ball tracker promotion: learned static spots + pitch filter (2026-10-12)

Decision: **make `ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json`
the production ball-tracker config** (ADR-0010). Weights unchanged (phase2i). Approved by
adityanair174 on 2026-10-12 after the practice-video checks and the paired benchmark below.

## Why

On the 2026-10-10 Pro Kick practice the tracker followed marker discs, a spare ball and a
grey mark on the turf while the real ball went untracked. While a track is held the manager
only searches a small box around it, so a confident static object holds it for good (the
`static_invalid` gate spares anything scoring over 0.36). Once that was fixed, the freed
tracker found the ball of the game on the next ground beyond the fence (18% of the right
camera's ball frames). Colour is not a usable cue: the match ball's red and yellow panels
show near the cameras.

## What changed (all in `BallTrackConfig`, defaults off; the promoted config turns them on)

| Setting | Value | Effect |
|---|---|---|
| `static_spot_memory_enabled` | true | full-frame survey every 30 frames while a track is held |
| `static_spot_min_frames` / `min_hits` | 900 / 8 | a candidate that stays within 6 px for 30 s (8+ sightings) becomes a static spot |
| `static_spot_require_competitor` | false | static spots are dropped from every candidate list unconditionally |
| `static_spot_retroactive_drop` | true | after the run, positions reported on a learned spot during its lifetime are dropped too |
| `field_of_play_filter_enabled` / `margin_m` | true / 3.0 | broad searches skip tiles wholly off the pitch and drop candidates more than 3 m outside it |

- The 3-second rule tried first cut `anchor_jan19_cam0` visible hits 74 -> 54 (the real ball
  rested ~3 s); the 30-second rule left that clip identical to the baseline.
- The retroactive drop exists because releasing a lock early shortens the object's presence
  below the product static filter's half-clip span, so its earlier frames survived it
  (`night_cam0` false sightings 5 -> 21 without it, 7 with it).
- The competitor rule (drop a spot only while something else moves) is off because the pitch
  filter removes the off-pitch activity that counted as competition, which brought the
  turf mark back whenever nothing else moved on the pitch.
- The local search is not pitch-filtered: a ball in the air near the far touchline projects
  metres beyond it, and an existing track must survive that.
- `run_game` builds the per-camera mask from the game's calibration
  (`field_of_play.build_field_of_play_mask`); pixels above the horizon are excluded by the sign
  of the homogeneous scale. On the Pro Kick cameras the pitch + 3 m covers 69% of the frame and
  the top row of the 4x8 global tiles (8-9 of 32 tiles) is wholly off the pitch.

## Practice video (2026-10-10 Pro Kick, last 4.9 min, two cameras)

32 evenly spaced moments (16 per camera), judged by eye on crops:

| Ball marker | Old | 30-s rule only | Promoted |
|---|---|---|---|
| on the white match ball | 8 | 18 | 17 |
| on a cone, spare ball or turf mark | 9 | 3 | 0 |
| on the next-door game | 0 | 4 | 0 |
| no ball drawn | 11 | 3 | 11 |
| spare ball after it was kicked into play | 4 | 4 | 4 |

One white-ball moment was lost (right camera 29:29: ~3 s on the turf mark before it was
learned; those frames were then dropped; the left camera had the ball). Frames where the video
draws a ball (8,806 per camera), old -> promoted: still objects 2,934 -> 0 (left); off pitch
206 -> 54 (left), 298 -> 41 (right); cones 2,064 -> 797 (right; the remainder is mostly the
spare ball resting by the far-corner cone 30:59-31:09 while a player fetched it, seen by both
cameras). Both cameras agree on the ball's position (<= 1.5 m) in 83% of the frames where both
see one (old: 36%). Touches 62 -> 86. Ball tracking time 5,863 s -> 9,808 s (1.67x).

## Paired benchmark (paired_benchmark_v2, production post stack)

Baseline = production exit-gate config (the July phase2i runs; identical annotation-for-annotation
to a 2026-10-11 re-run of both anchor clips). Night clips ran without the pitch filter: no
calibration exists for that pose (the Game-4 calibration cuts through the left of the pitch).

| Clip | Found (loose) | IoU >= 0.25 | False sightings |
|---|---|---|---|
| anchor_jan19_cam0 | 74 -> 72 / 80 | 17 -> 16 / 25 | 23 -> 21 / 47 |
| anchor_jan19_cam1 | 57 -> 56 / 58 | 12 -> 12 / 17 | 15 -> 17 / 54 |
| jan19_g2_cam0 | 31 -> 30 / 34 | 4 -> 4 / 7 | 7 -> 6 / 56 |
| jan19_g2_cam1 | 55 -> 54 / 63 | 11 -> 12 / 18 | 2 -> 2 / 18 |
| night_cam0 | 33 -> 36 / 48 | 11 -> 13 / 24 | 5 -> 7 / 30 |
| night_cam1 | 6 -> 13 / 26 | 0 -> 9 / 21 | 25 -> 32 / 132 |
| prokick_game1_cam0 | 38 -> 35 / 41 | 3 -> 2 / 7 | 0 -> 0 / 29 |
| prokick_game1_cam1 | 16 -> 17 / 18 | 0 -> 0 / 3 | 20 -> 17 / 80 |
| qf1_cam0 | 59 -> 51 / 61 | 0 -> 0 / 2 | 13 -> 1 / 13 |
| qf1_cam1 | 32 -> 39 / 45 | 1 -> 3 / 9 | 5 -> 4 / 53 |
| **Total** | **401 -> 403 / 474** | **59 -> 71 / 133** | **115 -> 107 / 512** |

The 30-s rule alone (no pitch filter, no retroactive drop): found 422, IoU hits 71, false
sightings 143. Of the 28 "found" frames the promoted config no longer counts, 7 had the marker
off the hand-marked ball box, 10 sat on a learned static spot, 4 were off the pitch, 5 have no
box to check and 2 were the real ball. The loose metric credits any marker on a frame where the
ball is visible; on `qf1_cam0` the baseline sat on a static object at (1011, 217) for the whole
clip.

## Limitations

- A ball resting untouched for 30 s or more is not shown while it rests.
- The first 30 s of a recording cannot know its static objects; locks there are only removed
  afterwards by the retroactive drop, and the tracker may miss the real ball meanwhile.
- The pitch filter trusts the game's calibration. A camera that moved without the pose check
  catching it could make the tracker ignore part of the pitch.
- Ball tracking runs ~1.7x longer than the exit-gate config: when the tracker can no longer sit
  on a static object it searches the frame for the real ball.
- Night clips have no calibration for their pose, so the pitch filter is unmeasured at night.

## Reproduce

```bash
# masks for benchmark clips (check every preview by eye)
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.build_field_of_play_mask \
  --calibration-points product_pipeline/calibration/calibration_game4_pose_recovered.yaml --camera left_camera \
  --camera-intrinsics product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json \
  --video data/test_videos/paired_benchmark_v2/anchor_jan19_cam0.mp4 --frame 300 \
  --out <masks>/anchor_jan19_cam0.npz --preview <masks>/anchor_jan19_cam0.jpg
# A/B on the benchmark of record (caffeinate; keep the Mac on power)
PYTHONPATH=product_pipeline/src caffeinate -i .vision/bin/python -m product_pipeline.research.ab_ball_track_v2_paired_benchmark \
  --baseline-config product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json \
  --candidate-config product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json \
  --candidate-field-of-play-masks <masks> --output-root <out>
```

Artifacts (local, not in git): runs and summaries in
`data_output/ball_track_v2_runs/ab_static_spots_30s_2026_10_11/` (`ab_summary.json` for the 30-s
rule, `ab_summary_combined.json` for the promoted config, `BASELINE_PROVENANCE.md`); masks and
previews in `data_output/ball_track_v2_runs/field_of_play_masks_2026_10_12/` (README lists the
calibration per clip); practice runs `output/prokick_practice_1710_end_ball_fop[_final]`.
