# QF-era calibration: held-out check, and QF-1 / QF-2 against it (2026-10-31)

Every metres-based metric on QF-1 and QF-2 was withheld for one reason, `calibration_accuracy_unvalidated`:
the QF-era calibration (`calibration_qf_era_camera_model.yaml`, `QF_ERA_CAMERA_MODEL_2026_10_13.md`) fits
every QF-1 click, so it has no held-out evidence. This record adds a calibration that does, and checks
both matches against its pose.

| File | What |
|---|---|
| `calibration_qf_era_heldout.yaml` | the calibration, 4 full points per camera held out of the fit |
| `evidence/qf_era_heldout/` | one image per camera, `heldout_report.json` (every fold) |
| `grounds/prokick_qf_era.yaml` | ground entry for the drift gate: this calibration + QF-1 reference frames |
| `reference_frames/prokick_qf_era_cam{0,1}_reference.png` | median of QF-1 frames around 3600 (the click frame) |
| `scripts/validate_qf_era_calibration_heldout.py` | regenerates all of the above |
| `configs/profiles/qf1-heldout.yaml` | runs QF-1 with this calibration (QF-1 only; below) |

## Held-out check

Same lens-fixed camera model as before (6 unknowns per camera), fitted to the QF-1 line clicks (far
touchline, near touchline, halfway) and **one** full point: the goal-post base at the camera's own goal
nearer the cameras (W = 15.625 m). The other four full points are removed from the fit and measured
through it. Fits start from the Marking-3 camera pose and give the same answer from the January one, so no
withheld point gets in through the starting values.

| Camera (QF-era file) | Held-out points | Mean | Max | Shift vs the all-clicks fit (median / p90 at the clicks) |
|---|---|---|---|---|
| `cam0`, right half | far corner 0.17, near corner 0.60, halfway x far touchline 0.48, far post 0.18 m | **0.36 m** | 0.60 m | 0.15 / 0.37 m |
| `cam1`, left half | far corner 0.28, far post 0.26, halfway x far touchline 0.32, other end's far corner 0.37 m | **0.31 m** | 0.37 m | 0.07 / 0.10 m |

Policy: at least 4 per camera and a mean of at most 1.0 m (`calibration_evidence.py`). Both pass.
adityanair reviewed the two images and signed the evidence off as a pass on 2026-10-31
(`--decision pass --decided-by adityanair`); the contract accepts it with no rejections.

**Which fold, and why it matters.** No line was clicked along a goal line, so the goal line is known
only from full points. With one full point left in the fit, the fold is solvable only if that point pins
the goal line from off the three clicked lines:

| Kept point | `cam0` held-out mean | `cam1` held-out mean |
|---|---|---|
| near goal-post base (shipped) | 0.36 m | 0.31 m |
| far goal-post base | 0.53 m | 0.29 m |
| near corner / other end's far corner | 0.29 m | 0.42 m |
| own far corner | 27.9 m (camera below the ground) | 2.2 m (camera 8.3 m up) |
| halfway x far touchline | 172 m | 8.0 m |

The two failing folds leave camera height and tilt free; they are an identifiability limit of this click
set, not an accuracy result. The shipped fold was chosen after this table was seen; the far-post fold
passes too.

## QF-1 and QF-2 against this pose (drift gate)

`calibration_drift_gate --ground grounds/prokick_qf_era.yaml`, 2-minute windows over each whole match:

| Match | `cam0` (right half) | `cam1` (left half) | Inherits the validation? |
|---|---|---|---|
| QF-1 (13 windows) | unchanged, shift p90 <= 0.09 m | unchanged, <= 0.21 m | **yes** (both unchanged) |
| QF-2 (12 windows) | unchanged, <= 0.12 m | corrected: 0.57 m at kick-off, easing to 0.13 m by the end (turn 0.26 -> 0.09 deg) | **no**: within-game spread p90 0.35 m > 0.25 m |

QF-1's reference frames come from QF-1 itself, so its window at 120 s is nearly a self-match (shift
0.01 m); the other twelve are not. QF-2's left camera registers strongly in every window (inlier ratio
0.92-0.95, 0.32-0.40 px) and turns back smoothly over the match, so the motion is real, not a matching
artefact. Under the approved inheritance policy (`corrected_pose_inheritance/1.0.0`) one pose per game
cannot describe it, and QF-2's game calibration is written with `held_out_validation` unavailable.

**Which runs use it.** `--profile qf1-heldout` (PR #42) runs QF-1 with this calibration; QF-2 and Game 2
(never checked) stay on `qf1-fisheye`, whose metres-based metrics stay withheld. Since the per-run pose
check (`calibration_pose_check`, GROUND_REGISTRY_AND_DRIFT_GATE.md) a run also makes this decision itself:
given `calibration_qf_era_heldout.yaml`, `run_game` finds `grounds/prokick_qf_era.yaml`, checks the run's
own videos and keeps the evidence only when both cameras are unchanged, or a moved camera's corrected
pose qualifies (then it projects with that pose). QF-1 reads `held_out_validated`, QF-2 `in_sample_only`
(its corrected pose does not qualify), whichever profile names the file.

## Limits

- One frame of one session: this is interpolation within the pose, not drift across days.
- Only one full point stays in each fit; the click set has no goal-line line clicks.
- `cam1`'s near corner sits at the frame edge (u = 0) and is not used, so the near band of the left half
  is checked by line clicks only. `cam0`'s near corner is one of its held-out points (0.60 m, its worst).
- The calibration that ships is the held-out fit, not the all-clicks fit; at the clicks they differ by
  0.15 / 0.37 m (median / p90) on `cam0` and 0.07 / 0.10 m on `cam1`.

## Reproduce

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python scripts/validate_qf_era_calibration_heldout.py \
  --qf1-dir "$HOME/Desktop/Footy-videos-Adi/Game Data/Pro Kick - Tournament/QF-1"
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.calibration_drift_gate \
  --ground product_pipeline/calibration/grounds/prokick_qf_era.yaml \
  --left-video <cam0.mp4> --right-video <cam1.mp4> --output-dir output/qf_era_pose_check/<match>
```
