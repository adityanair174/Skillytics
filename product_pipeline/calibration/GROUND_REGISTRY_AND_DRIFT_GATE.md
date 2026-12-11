# Ground registry and per-game camera pose check (drift gate)

Status: built and validated on Pro Kick, 2026-10-10. Since 2026-10-31 every run checks itself
(`calibration_pose_check`, below) before it counts a calibration's held-out evidence, and projects
with the corrected pose when a moved camera qualifies. Since 2026-12-12 a ground can also hold a
floodlit reference for night games (gate 1.1.0, below); Pro Kick's is not recorded yet. Per-window
pose (a moved camera projected with the pose measured around each frame, `run_pose_check/1.2.0`,
below) is built but off: it needs the policy approved and switched on per ground.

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
| Other-lighting references (night), optional | ground entry `extra_references` (below) |
| Dusk bridge: records the clips (Pi) / builds the night reference (Mac) | `deploy/ground/skillytics_ground/bridge.py` / `product_pipeline.calibration_night_reference` |
| Per-window pose, optional | ground entry `per_window_pose: true` (or `run_game --per-window-pose on`); `product_pipeline.pose_schedule` |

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

## Every run checks its own pose (2026-10-31)

`run_game` (so every cloud job and live finish too) runs the gate on its own two
videos whenever its calibration claims held-out evidence
(`product_pipeline.calibration_pose_check`), before the calibration is solved:

1. **Which ground.** The entry in `grounds/` whose `reference_calibration` is
   this calibration: the same content, apart from a `pose_check` block. A cloud
   job's `calibration_points.yaml` is a byte copy of the tracked file, and the
   gate's own `game_calibration.yaml` for an unchanged game is the reference
   plus its `pose_check` block, so both bind. A corrected game calibration binds
   too, with its re-aimed points and `pose_inheritance` record masked (see 4). No
   entry, or two, fails closed.
2. **Both cameras `unchanged`.** The evidence counts and the run projects with
   the calibration it was given.
3. **A camera `corrected` (since 2026-10-31, `run_pose_check/1.1.0`).** When every
   camera is `unchanged` or `corrected` and qualifies under the inheritance
   policy below, the run projects with the gate's game calibration (the
   reference re-aimed by the measured rotation, with `pose_inheritance`
   recorded) and the evidence counts. The re-aimed points live in the ground's
   undistorted image space, so the run's own lens model (fisheye K, D and P,
   resolved from the given calibration before anything is swapped) must be the
   ground's for every corrected camera; a run without it, or with another,
   fails closed. Players, the ball (its pitch mask too) and the projection-support
   region all use the corrected calibration. With per-window pose switched on
   (below, `run_pose_check/1.2.0`), a corrected camera qualifies by the step
   between consecutive windows instead of the spread over the game, and its
   players and ball are projected with the pose measured around each frame.
4. **A corrected game calibration given as input** (e.g. the gate's
   `game_calibration.yaml` for this match). The run re-gates its own videos; the
   file counts only when this run's cameras qualify as in 3 and, per camera, the
   given pose is within 0.25 m (p90 at the reference support points, the gate's
   own reuse tolerance) of the pose this run measures. The run projects with the
   file it was given.
5. **Otherwise** (moved and not qualifying, not verified, lens mismatch, gate
   error) the run projects with the calibration it was given, and its
   `held_out_validation` becomes `status: unavailable` with the reason and the
   reference block kept, so it reads `in_sample_only` and metres-based metrics
   stay withheld. A trust check never stops the run.

**Live matches.** Slices project the ball before the match ends, with the given
calibration, because the game pose is the medoid over the whole match. The finish
needs nothing from them for the projection: its `run_game` re-projects every
ball detection from the saved pixel point (`projection_input_px`) with its own
homography, and projects players from detections. The only slice-time residue is
the 3 m pitch mask, built from the given pose: on QF-2's `cam1` (corrected 0.57 m,
the largest real shift) the two masks differ on 0.21% of the frame and 181 of
41,666 right-camera ball frames (0.43%) lie in that strip, all at least 2.71 m
off the pitch and already dropped by fusion's 0.75 m clamp limit. A finish's
`job_status.json` shows which calibration it projected with
(`calibration_projection`: `given` or `corrected`).

The run writes `pose_check/` (report, game calibration, overlays) next to its
outputs and the record to `run_manifest.json` (`distance_quality.calibration_pose_check`,
timing in `timings_s.calibration_pose_check`). The record says which calibration
the run projected with (`projection`: `given`, or `corrected` with
`projection_calibration_sha256` of `pose_check/game_calibration.yaml`) and, per
camera, `projected_pose`; `inputs.calibration_points` stays the file it was
given. A live finish's `job_status.json` shows its status and time. A
team-identification rerun keeps the run's record and re-solves the file the run
projected with, only if its checksum matches.

Checked 2026-10-31 (`run_game` from the AWS finish bundles, `qf1-fisheye` tuple with
`calibration_qf_era_heldout.yaml`, production finish settings; outputs in
`output/run_pose_check_2026_10_31/`, not in git):

| Run | Pose check | Calibration | Check time / run |
|---|---|---|---|
| QF-1 (24.4 min) | passed: both unchanged, shift p90 0.09 / 0.21 m | `held_out_validated` | 35.3 s / 363 s |
| QF-2 (23.6 min) | failed: `cam1` corrected, 0.57 m, spread p90 0.35 m > 0.25 m | `in_sample_only` | 33.6 s / 331 s |
| Marking-3 clip, `calibration_prokick_marking3.yaml` | passed: both unchanged, 0.0002 / 0.0004 m | `held_out_validated` | 5.6 s |

Checked again with the corrected pose applied (`run_pose_check/1.1.0`, outputs in
`output/corrected_pose_apply_2026_10_31/`, not in git): QF-1 and QF-2 give the same
verdicts, both project with the given calibration, and every projected output is
byte-identical to the runs above. The 10 Oct practice (33 min, 17 windows) against
Marking-3 is the real corrected-and-qualifying case: both cameras `corrected` (`cam0`
creeps 0.03 -> 0.44 m p90, spread 0.24 m; `cam1` up to 0.28 m, spread 0.19 m), so the
run now projects with the corrected pose and reads `held_out_validated` (before:
`in_sample_only`). Against each window's own measured pose (p90 at the support
points) the worst window drops from 0.44 to 0.23 m (`cam0`) and 0.28 to 0.19 m
(`cam1`); one pose per game is worse than the reference in the early windows
(5/17 and 9/17).

Cost: about 10% of a finish's `run_game` on the Mac (88.5 CPU-s, 0.96 GB on QF-1),
growing with match length; on the 4-vCPU finish machine an estimated 1-2 min per
24-min match (not measured on AWS).

In the worker image the code sits at `/app/src` (deploy/gpu/Dockerfile copies
product_pipeline/ to /app), so the repo root is `/` there. Paths cited as
`product_pipeline/calibration/...` (evidence images, ground entries, reference
frames) fall back to the image's `/app/calibration/...`; before this the
evidence images did not resolve in the cloud and no cloud run could read
`held_out_validated`.

## Night games: a floodlit reference tied on by a dusk bridge (2026-12-12)

Some January 2027 pilot games are under floodlights. Measured on a Pro Kick
day/night pair from the same day (2 Jan 2026 practice in daylight, the floodlit
game that evening, same camera aim; `evidence/benchmarks/night-reference-2026-12-12/`):

- **The daylight reference cannot check a night game.** 0 of 50 night windows
  matched it (`too_few_matches`), with or without CLAHE. With only a daylight
  reference, every floodlit game is `not_verified` and all metres-based metrics
  are withheld.
- **A floodlit reference can,** with CLAHE: 25/25 windows on both cameras
  (468-766 inliers). Without CLAHE the weaker camera scraped by at 150-190
  inliers and failed 5 of 25 windows, which fails the camera.
- **The floodlit frame cannot be matched to the daylight frame either**, so its
  pose relative to the validated calibration comes from a **dusk bridge**: a 25 s
  clip every 5 minutes from daylight to full floodlight, cameras untouched,
  linked clip to clip. On footage where a direct match also exists, chaining
  17-25 clips landed within 0.05-0.07 m (p90) of it (10 Oct 2026 practice with
  the Marking-3 calibration; the 2 Jan night game: 0.01-0.04 m).

How it works:

- A ground entry may list `extra_references`, each with its own frames, a
  `preprocess` (`clahe`) and `primary_to_reference_rotation` per camera (the
  camera turn from the primary reference to that frame, measured by the bridge).
- Each window is tried against the primary (daylight) reference first. Only a
  window it cannot verify is tried against the extra references; a match there
  is multiplied by the stored rotation, so every number (rotation, covered-area
  shift, spread, the corrected pose) stays relative to the primary reference and
  the inheritance policy applies unchanged. Windows record which `reference`
  decided them; the run's pose-check record shows `windows_by_reference` when a
  night reference was used.
- A ground without `extra_references` is decided exactly as before: old and new
  gate on the 10 Oct practice give identical reports apart from the new fields,
  and the game calibration differs only in `gate_version` (1.0.0 -> 1.1.0).

To add a night reference: record the bridge (`deploy/ground/README.md`
section 9), run `python -m product_pipeline.calibration_night_reference`, check
the grid overlays sit on the painted lines, then add the printed block to the
ground entry. Pro Kick has none yet: until the bridge is recorded, night games
there stay withheld.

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

## Per-window pose (built 2026-12-12; proposed policy, off until approved)

One pose per game cannot follow a mount that creeps. On the 10 Oct practice
`cam0` crept 0.03 -> 0.44 m (p90) in 33 minutes: a spread of 0.24 m against the
0.25 m steady limit, so a 60-minute game at that rate would fail and lose its
held-out evidence. QF-2's `cam1` (settling from 0.57 to ~0.1 m) already fails it
(spread 0.35 m).

The gate already measures a pose in every 2-minute window. Per-window pose uses
them all:

- **When each pose was measured.** A window's background is the median of 9
  frames over its first 24 s, so its pose is placed at their middle
  (`pose_time_s`, window start + 12 s). The gate records it, the video's fps and,
  per window, how far the pose moved since the previous window
  (`step_from_previous_p90_m`; the largest is `max_window_step_p90_m`), in the
  same p90 metres at the reference support points as the spread.
- **How a frame is projected** (`product_pipeline.pose_schedule`). The game
  calibration is the same file as before (the reference re-aimed to the medoid
  window, solved as usual). Each frame then gets `H(t) = H_game . M_game .
  M(t)^-1`: the medoid pose taken out, the pose at the frame's time put in. `M(t)`
  is the measured rotation interpolated on the rotation group between the
  windows either side of `t`, held at the first and last window. Frame time is
  `frame_index / fps`, with the fps the gate read from the same video. Players
  and the ball (fresh or re-projected in a finish) use it; the ball tracker's
  pitch mask and the projection-support region keep the game pose (a few pixels
  at most, against margins of metres).
- **Which cameras.** Only cameras the gate decided `corrected`; an `unchanged`
  camera projects with the given calibration as before. A given corrected game
  calibration is never scheduled (it is judged by the one-pose policy, because
  one pose is what the run projects with).
- **Policy** (`per_window_pose_inheritance/1.0.0`). A corrected camera keeps the
  reference's held-out evidence when every window passes the rotation fit, the
  step between consecutive windows is within 0.25 m (p90, the same steady
  limit, now applied where it matters: a frame between two windows is projected
  with a pose between theirs) and the correction is under 2 m. Written under
  `held_out_validation.pose_inheritance` with this policy's name.
- **Switch.** Off by default. `per_window_pose: true` in a ground entry turns it
  on for every run of that ground, the cloud finish included (it runs `run_game`
  with the ground's setting); `run_game --per-window-pose on|off` overrides it
  for one run. The record says which (`per_window_pose`: `switched_on`, `by`,
  `inheritance_policy`), carries the schedule (`pose_schedule`, also
  `pose_check/pose_schedule.json`), and marks scheduled cameras `projected_pose:
  per_window`. A live finish's `job_status.json` lists them
  (`calibration_pose_schedule`).

Checked 2026-12-12 (`evidence/benchmarks/per-window-pose-2026-12-12/`):

- **Static cones, 10 Oct practice** (Marking-3 cones still on the pitch; independent of
  the gate's SIFT). Each cone was found by template matching every 60 s (each window's
  sample time and half-way between, which the gate never measured); only cones agreeing
  with the cones' own consensus motion count, the same cones for every method, because
  players kicked some and collected them at the end. Error is p90 over the cones
  against where the same calibration puts each cone in the reference frame (median /
  worst over the practice):

  | | as given | one pose per game | per window |
  |---|---|---|---|
  | `cam0` at windows | 0.27 / 0.49 m | 0.15 / 0.26 m | 0.03 / 0.08 m |
  | `cam0` between windows | 0.30 / 0.58 m | 0.15 / 0.33 m | 0.04 / 0.10 m |
  | `cam1` at windows | 0.06 / 0.32 m | 0.09 / 0.22 m | 0.02 / 0.10 m |
  | `cam1` between windows | 0.09 / 0.34 m | 0.11 / 0.25 m | 0.04 / 0.09 m |

  This practice passes today's one-pose rule (spread 0.24 m), yet one pose leaves
  static cones 0.26-0.33 m off at its start and end; per window stays within 0.10 m.
- **Leave one window out** (each interior window's pose predicted from its two
  neighbours alone, a 4-minute gap where the schedule's is 2): 10 Oct 0.02 / 0.03 m
  median, 0.07 / 0.06 m worst (one pose: 0.12 / 0.08, 0.23 / 0.16); QF-2 `cam1`
  0.07 m median, 0.13 m worst (one pose 0.18, 0.35).
- **Steps between windows**: 10 Oct 0.10 / 0.08 m at most; QF-2 `cam1` 0.17 m (its
  spread is 0.35 m); QF-1 0.09 / 0.14 m (both `unchanged`, so never scheduled: that
  much is window-to-window measurement noise on the QF-era footage).
- **QF-2 whole match** (`run_game` from the AWS finish bundle, held-out QF-era
  calibration, finish settings): off, the run fails as before (`in_sample_only`,
  metres-based metrics withheld); on, it passes (`held_out_validated`) with `cam1`
  projected per window, and distance, heatmap and work rate become `directional`
  (held back by player continuity, as on QF-1). Left-camera positions are identical;
  right-camera positions move 0.07 m median, 0.20 m p90, most in the first 8 minutes
  (when `cam1` was 0.4-0.57 m off the reference). Same run time (569 s; pose check
  36 s). Switched off, every output file is byte-identical to the same rerun with the
  PR #74 code (the report differs only in its run name and time).
- **Tests**: `tests/test_pose_schedule.py` (a camera creeping 0.06 degrees a window:
  one pose fails, per window passes and puts every frame, also half-way between
  windows, within 0.05 m; a knock between windows fails; rotation interpolation;
  projection per frame; `run_game --per-window-pose`).

## Limits

- Night games need a floodlit reference tied on by a dusk bridge (above); Pro
  Kick has none yet. A game that starts in daylight and ends under lights is
  also covered window by window, but the recorder locks exposure at kick-off,
  so its later windows may be too dark to match: not yet tested.
- The bridge's own accuracy under real dusk light (clips 5 minutes apart while
  the light changes) is not yet measured; the chain check above used steady
  light. Its report lists every link's fit and their root-sum-square.
- A camera moved to a different mount position fails the rotation fit
  (`not_verified`) and needs re-marking.
- One pose per game by default: the gate picks the window pose closest to all
  others. Per-window pose (above) follows the creep but is off until approved;
  it follows a gradual creep, not a knock between two windows (that fails its
  step rule), and the ball's pitch mask during tracking keeps the game pose.
- Live slices keep the given pose for their 3 m pitch mask (see above); the
  finish projects with the corrected one.
