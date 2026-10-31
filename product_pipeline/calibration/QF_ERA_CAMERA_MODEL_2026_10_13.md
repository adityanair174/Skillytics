# QF-era Pro Kick calibration from a camera model (2026-10-13)

Calibration for the 2025-07-05 afternoon at Pro Kick: Game 2, QF-1 and QF-2 share one camera pose
(`CALIBRATION_POSE_RECOVERY_EXPERIMENT.md`, same-day check), about 66 minutes of real matches.

| File | What |
|---|---|
| `calibration_qf_era_camera_model.yaml` | the calibration (supersedes `calibration_qf1_fisheye.yaml`, kept for history) |
| `camera_intrinsics_qf_era.json` | the lenses of the QF-era files (the label swap, below) |
| `evidence/qf_era_camera_model/` | solve report and images |
| `scripts/solve_qf_era_calibration.py` | regenerates all of the above |

Run with `--profile qf1-fisheye`, which pairs the two files; as before, `left_video` is the `cam0`
file and `right_video` the `cam1` file. Since 2026-10-31 QF-1 alone runs with `--profile qf1-heldout`
(`QF_ERA_HELDOUT_VALIDATION_2026_10_31.md`).

## Why not reuse Marking-3

The question was whether the validated Marking-3 calibration (2026-10-10) carries over to QF-1 by
measuring how far each camera has turned since. It does not:

- **Image matching finds too few features.** The drift gate (Marking-3 reference frames vs QF-1, with
  the label swap) returned `too_few_matches` on both cameras: the visits are 15 months apart, and the
  turf and light have changed.
- **The cameras also moved.** With the checkerboard lens known, every calibration implies where its
  camera was (the Marking-3 and January homographies agree with the lens: their columns are 88-92
  degrees apart, 90 for a perfect match):

  | Visit | Left half (L, W, height, m) | Right half (L, W, height, m) |
  |---|---|---|
  | 2026-10-10 Marking-3 | 18.19, 28.01, 6.61 | 18.44, 27.85, 6.37 |
  | 2026-01-12 January marker | 18.73, 27.68, 6.89 | 18.14, 27.93, 6.77 |
  | 2025-07-05 QF-1 (this solve) | 18.43, 28.06, 5.79 | 18.40, 27.75, 5.59 |

  Same pole, at the halfway line on the near touchline, but the mount height changes between visits:
  in July 2025 the cameras were about 0.8 m lower than at Marking-3.
- **So a turn alone misses.** Fitting only a camera turn to the QF-1 clicks (Marking-3 position
  kept) leaves the full points 0.73-1.33 m out on average (up to 2.4 m); turns of 8.9 and 6.2 degrees.
  `qf1_marking3_turned_vs_camera_model.jpg` shows the turned goal lines off the painted ones.

## The camera model

The lens is known, so each camera has six unknowns: where it is and which way it points. They are
fitted to the QF-1 clicks (`qf1_clicks.json`, frame 3600) in the runtime's fisheye-undistorted pixels:
point-to-point for full points (corners, goal-post bases, halfway x far touchline), point-to-line
for points along the touchlines and the halfway line, soft-L1 loss. A free 8-parameter homography,
the earlier QF-1 method, can bend to fit a misplaced click; six physical parameters cannot. Clicks
within 50 px of the frame border are dropped, because the lens model is least reliable there
(`cam1`'s near corner was clicked at u=0): 1 of 39 on `cam0`, 4 of 36 on `cam1`.

**QF-era label swap** (user-confirmed 2026-09-18, `qf_era_session_mapping.json`): file `cam0` was
recorded by the body that is `cam1` today (right lens; it sees the right half), and file `cam1` by
today's `cam0`. The calibration keeps the file labels like every earlier QF-1 run (`left_camera` =
file `cam0`); `camera_intrinsics_qf_era.json` gives each label its body's lens. The earlier QF-1
file was solved with the lenses by label, i.e. the wrong ones.

## Accuracy

Leave-one-out over the full points (each point refitted without itself), same clicks for every
method:

| | Earlier QF-1 file (free, lens by label) | Free, swapped lens | Camera model |
|---|---|---|---|
| Right half (file `cam0`) | 0.54 m (max 0.75) | 0.29 m (max 0.43) | 0.37 m (max 0.67) |
| Left half (file `cam1`) | 0.62 m (max 1.05) | 0.56 m (max 0.97) | 0.31 m (max 0.51) |

In-sample, the camera model fits the full points to 0.23 m mean on both cameras (median 1.3-2.0 px).

Cross-check against Marking-3's measured paint (`qf1_marking3_painted_marks.jpg`): the D-box
corners and penalty spots measured on 2026-10-10 appear 0.26-0.67 m from where this calibration
puts them (offsets read off the crops by eye), and the two cameras agree on the shared right D-box
corner to about 0.1 m. The left box sits consistently about 0.6 m toward the far side, which is
either a paint change between the visits or the Marking-3 measurement; it is not used as evidence.

## Limits

- **No held-out evidence.** Every click constrains the fit, so `held_out_validation` is
  `unavailable` and metres-based metrics stay withheld on these games, as before. Leave-one-out is
  cross-validation, not independent truth. Independent check points clicked on a QF-era frame
  (with positions measured on the pitch) would be needed. **Update 2026-10-31:** a fit that holds four
  full points per camera out has that evidence; see `QF_ERA_HELDOUT_VALIDATION_2026_10_31.md`.
- One frame's clicks; the near band has only the near-touchline clicks.
- Game 2 and QF-2 use this calibration on the strength of the September same-day pose check
  (field displacement 0.02-0.32 m), not their own clicks.

## Reproduce

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python scripts/solve_qf_era_calibration.py \
  --qf1-dir "$HOME/Desktop/Footy-videos-Adi/Game Data/Pro Kick - Tournament/QF-1"
```
