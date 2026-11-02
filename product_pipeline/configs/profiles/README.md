# Launch profile overlays

These YAML files are additive overlays for `product_pipeline.launch_local`.
They do not replace `product_pipeline/configs/local/launch.local.yaml`; they are merged on top only when selected explicitly.

Usage
- `./scripts/run_skillytics.sh --profile calibration-b`
- `./scripts/run_skillytics.sh --profile qf1-fisheye`
- `./scripts/run_skillytics.sh --profile qf1-heldout` (QF-1 only)
- `./scripts/run_skillytics.sh --config path/to/other.launch.yaml --profile calibration-b`

Coordinate-space contract

- The no-profile launcher default is
  [default A](../../calibration/calibration_undistorted_8pt.yaml) +
  [pinhole intrinsics](../../calibration/camera_intrinsics.json) +
  `undistort_mode: pinhole`.
- `qf1-fisheye.yaml` pairs the QF-era calibration (QF-1, QF-2, Game 2) with the
  QF-era lens file, `undistort_mode: fisheye`, and `fisheye_balance: 0.0`. Those
  recordings label the cameras the other way round from the bodies; keep
  `left_video` = the `cam0` file.
- `qf1-heldout.yaml` is the same tuple with the held-out QF-era calibration
  (`calibration_qf_era_heldout.yaml`). Use it for QF-1 only: the drift gate keeps
  its evidence for QF-1, not for QF-2 (its left camera creeps within the match)
  or Game 2 (never checked).
- `calibration-b.yaml` pairs candidate B with its own fisheye intrinsics and
  the same fisheye transform settings.

Never mix a calibration YAML from one row with the intrinsics or transform
mode from another. A profile proving runtime compatibility does not prove
calibration accuracy.

The launcher enforces this tuple atomically. Any local config or profile that
changes one of `calibration_points`, `camera_intrinsics`, `undistort_mode`, or
`fisheye_balance` must explicitly set all four. Use `undistort_mode: none` and
YAML null values for intrinsics/balance when a raw-space calibration needs no
camera transform.

Current tracked profiles

- [qf1-fisheye.yaml](qf1-fisheye.yaml): QF-era runtime wiring (QF-1, QF-2,
  Game 2). Its declared evidence is `in_sample_only`; `validated` is false.
- [qf1-heldout.yaml](qf1-heldout.yaml): QF-1 only. Its calibration is
  `held_out_validated` (four full points per camera held out, signed off
  2026-10-31; [record](../../calibration/QF_ERA_HELDOUT_VALIDATION_2026_10_31.md)).
  Every run also checks its own camera pose against the ground before it counts
  that evidence, so a QF-2 run with this profile reads `in_sample_only`.
- [calibration-b.yaml](calibration-b.yaml): opt-in runtime wiring for manual
  candidate B. Its earlier solve/audit evidence is candidate-screening
  evidence, not accepted held-out truth.

The default A, `qf1-fisheye`, historical 10-point, and calibration-B artifacts do not
currently claim `held_out_validated`. See the
[calibration evidence contract](../../calibration/README.md#calibration-quality-evidence-contract).
