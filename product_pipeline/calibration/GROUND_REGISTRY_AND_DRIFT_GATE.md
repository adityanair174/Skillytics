# Ground registry and per-game camera pose check (drift gate)

Status: built and validated on Pro Kick, 2026-10-10. Not yet wired into the launcher.

## Why

Cameras are fixed per ground, so a ground is calibrated once from a marker visit.
But the calibration belongs to a camera *pose*, and the mount moves: during the
2026-10-10 practice the Pro Kick cameras turned 0.1-0.2 degrees within an hour,
which shifts positions by ~0.4 m at the far touchline (a one-pixel tilt there is
~0.1 m). Reusing a calibration blindly is therefore not safe, and re-laying cones
for every game is not practical.

## Pieces

| Piece | Path |
|---|---|
| Ground entry (one per ground) | `grounds/prokick.yaml` |
| Validated reference calibration | `calibration_prokick_marking3.yaml` |
| Empty-pitch reference frames of that pose | `reference_frames/prokick_marking3_cam{0,1}_reference.png` |
| Gate | `product_pipeline.calibration_drift_gate` |

## What the gate does

For each camera, in windows across the whole game (default every 120 s; a
median of 9 frames per window removes moving players):

1. Match the window against the reference frame (SIFT, mutual ratio test).
2. Fit a pure camera rotation (3 parameters, RANSAC). A camera on a pole turns;
   a free 8-parameter warp needs matches across the whole image and
   extrapolates badly when they cluster on the fence and buildings.
3. Carry the reference cones into the game image and measure, in metres, how
   wrong the unchanged reference calibration would be there
   ("covered-area shift", p90).
4. Classify: `unchanged` (p90 <= 0.25 m), `corrected` (camera turned; the
   calibration is re-derived from the measured rotation), or `not_verified`
   (fewer than 150 inliers, under half the matches agree, median fit over
   1.0 px, or matches cover under 10% of the image).

It writes `game_calibration.yaml` (the calibration this game should use, with a
`pose_check` block), `pose_check_report.json`, and an overlay per camera
(red = reference grid, green = corrected grid).

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.calibration_drift_gate \
  --ground product_pipeline/calibration/grounds/prokick.yaml \
  --left-video <cam0.mp4> --right-video <cam1.mp4> --output-dir output/<game>_pose_check
```

Then run the pipeline with `--calibration-points output/<game>_pose_check/game_calibration.yaml`.

## Evidence

- **Real creep, independent truth:** cones left on the pitch during the
  2026-10-10 practice crept 1-2.3 px over 25 minutes. The rotation fit
  predicted every cone's shift to 0.32 px (cam0) / 0.35 px (cam1) mean error.
  A free homography fit was about 1 px.
- **Known tilts:** `tests/test_calibration_drift_gate.py` warps the real
  reference frame by 0.1 and 0.4 degrees; the gate recovers the angle to 0.01
  degrees and the covered-area shift to 0.03 m, rejects an unrelated view, and
  only lets a corrected pose inherit validation when it qualifies (below).
- **Practice, last five minutes:** both cameras verified in every 60 s window
  (633-922 inliers, 0.37-0.42 px), turned 0.10-0.20 degrees since the marker
  clip, stable within the five minutes to 0.03 m.

## Inheritance policy (approved by adityanair174, 2026-10-10)

An `unchanged` game keeps the reference's held-out validation (same pose, within
0.25 m). A `corrected` game keeps it too (`corrected_pose_inheritance/1.0.0`,
recorded under `held_out_validation.pose_inheritance`) when every window passes
the rotation fit, the pose is steady within the game (spread p90 <= 0.25 m) and
the correction is under 2 m (p90). The correction itself was measured to
~0.3 px against cones. Anything else is written with `held_out_validation`
unavailable; re-validate with independent check points (cones, or the painted
box corners, penalty spots and goal-post bases taped once).

## Limits

- Daylight reference. Night games need an empty-pitch floodlit frame first.
- A camera moved to a different mount position fails the rotation fit
  (`not_verified`) and needs re-marking.
- One pose per game: the gate picks the window pose closest to all others and
  reports the within-game spread; it does not yet switch calibration mid-game.
