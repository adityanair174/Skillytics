# Calibration pose-recovery experiment

Status: isolated research prototype; not integrated into the shipped pipeline.

Date: 2026-09-22

## Question

Can a trusted cone/marking frame still be used when the camera is remounted for
a later match?

The prototype treats the trusted frame as a reference map. It undistorts the
reference and the new frame into the same fisheye coordinate space, matches
static visual features, estimates `current_image -> reference_image`, and then
composes:

```text
current image -> reference image -> field coordinates
```

The QF1 and Game4 click packs were used only after recovery as blind evaluation
labels. They were not given to the feature matcher.

## Acceptance gate

The default gate requires all of the following:

- at least 12 mutual Lowe-ratio feature matches;
- at least 8 RANSAC inliers and a 0.35 inlier ratio;
- inliers spanning at least 4 cells of a 4x4 image grid;
- at least 2% image bounding-box coverage and 1% convex-hull coverage; and
- median registration residual no greater than 5 pixels.

The gate rejects a mathematically solvable but spatially narrow match. This is
important because a few points along one touchline can produce a convincing
looking homography with a bad field projection elsewhere.

## Results

Field errors below are metres. `reuse` means applying the trusted reference
homography directly to the new frame. `recovered` means the composed
homography. `manual` is the existing target-frame manual calibration, included
only as a comparison point.

| Dataset | Camera | Registration | Full-point mean: reuse / recovered / manual | Line mean: reuse / recovered / manual |
| --- | --- | --- | ---: | ---: |
| QF1 frame 3600 | cam0 | rejected: 8 matches, 4 inliers | 88.89 / n/a / 0.28 | 67.04 / n/a / 0.12 |
| QF1 frame 3600 | cam1 | rejected: 6 matches, 4 inliers | 209.09 / n/a / 0.36 | 14.27 / n/a / 0.15 |
| Game4 frame 236 | cam0 | accepted: 107 matches, 80 inliers | 8.39 / 0.30 / 0.22 | 5.48 / 0.16 / 0.07 |
| Game4 frame 236 | cam1 | accepted: 126 matches, 114 inliers | 7.39 / 0.42 / 0.17 | 5.22 / 0.35 / 0.10 |
| Game4 sampled video, median background | cam0 | accepted: 124 matches, 108 inliers | 8.39 / 0.31 / 0.22 | 5.48 / 0.21 / 0.07 |
| Game4 sampled video, median background | cam1 | accepted: 139 matches, 129 inliers | 7.39 / 0.42 / 0.17 | 5.22 / 0.34 / 0.10 |

The recovered Game4 projections are much closer than blindly reusing the cone
frame for both cameras. The target manual solve is still better, so this is
evidence that the approach is useful, not evidence that it is ready to replace
manual calibration.

For QF1, temporal sampling and a median background did not create enough
reliable, well-distributed correspondences for either camera. The correct result
is rejection, not lowering the thresholds.

## Reproduction

The tool is research-only and can be invoked without changing `run_game`:

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.research.calibration_pose_recovery \
  --camera cam0 \
  --reference-image product_pipeline/calibration/cam0_marking_frame.png \
  --target-image /path/to/new_frame.png \
  --camera-intrinsics product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json \
  --reference-calibration product_pipeline/calibration/calibration_oldpose_rebuilt_fisheye_checkerboard.yaml \
  --evaluation-clicks product_pipeline/calibration/game4_frame236_clicks.json \
  --target-manual-calibration product_pipeline/calibration/calibration_game4_cam0.json \
  --ground-y-min 220 \
  --output-dir /tmp/skillytics-pose-recovery
```

The output directory contains the JSON report, undistorted frames, feature
match overlay, and field-grid overlays for visual review.

## Decision

Do not integrate this prototype into production yet. The next experiment should
either use a short pre-match/empty-pitch clip or add explicit pitch-line/field
marking features so QF1-like frames have enough distributed static evidence.
Integration should wait until both cameras pass on several remounted matches,
the recovered homography is stable across nearby frames, and the existing
calibration readiness gate can consume the result fail-closed.

## QF1 identity benchmark

The field-position hypothesis was tested separately from the physical-sensor
identity hypothesis.  The benchmark re-solves the QF1 point+line calibration
under both intrinsic assignments and reports leave-one-out (LOO) errors rather
than relying only on in-sample residuals.

```text
H1: cam0 -> cam0 intrinsics, cam1 -> cam1 intrinsics
H2: cam0 -> cam1 intrinsics, cam1 -> cam0 intrinsics
```

QF1 LOO full-point results were:

| Camera | H1 mean / median / p90 / max (m) | H2 mean / median / p90 / max (m) |
| --- | ---: | ---: |
| cam0 | 0.530 / 0.408 / 0.744 / 0.750 | **0.280 / 0.268 / 0.362 / 0.399** |
| cam1 | 0.701 / 0.695 / 1.070 / 1.389 | **0.635 / 0.474 / 1.100 / 1.561** |

The line residuals were mixed but generally improved for cam1 under H2:

| Camera | H1 mean / median / p90 / max (m) | H2 mean / median / p90 / max (m) |
| --- | ---: | ---: |
| cam0 | 0.126 / 0.095 / 0.279 / 0.479 | 0.126 / 0.087 / 0.333 / 0.485 |
| cam1 | 0.167 / 0.145 / 0.355 / 0.650 | **0.146 / 0.116 / 0.268 / 0.557** |

Four-point holdout remains a hard geometry test: cam0 has no solvable
four-point folds under either hypothesis, while cam1's best fold improves from
0.464 m (H1) to 0.368 m (H2) but both have very unstable worst folds.  This is
evidence in favour of H2, not a promotion decision; the QF1 points are too
thinly distributed to identify the sensor model with complete confidence.

At QF1 frame 3600, the strict pose-recovery gate still rejected both intrinsic
choices.  H1/H2 produced respectively 12/6 and 13/7 matches/inliers for cam0,
and 16/4 and 15/6 for cam1.  No sampled QF1 frame passed the gate, so there is
no recovered-homography stability set to report yet.  The rejection is the
intended fail-closed result.

Run the research benchmark with:

```bash
PYTHONPATH=product_pipeline/src python3 -m \
  product_pipeline.research.calibration_identity_benchmark \
  --clicks product_pipeline/calibration/qf1_clicks.json \
  --intrinsics product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json \
  --output /tmp/qf1_identity_benchmark.json
```

## Explicit session mapping

The research model keeps these roles separate:

```json
{
  "capture_channel": "cam0",
  "physical_sensor": "sensor_A",
  "intrinsics_profile": "IMX708_A",
  "mount_position": "field_right",
  "reference_calibration": "ground01_right",
  "session_pose": "2026-09-18-session-01"
}
```

`select_reference_assignment` evaluates all one-to-one channel/reference
assignments globally and rejects low-score or low-margin decisions.  The pose
recovery CLI also accepts independent `--reference-camera` and
`--target-intrinsics-camera` values, so H1 and H2 can be tested without
overloading `cam0`/`cam1`.

## Methodological correction

The earlier registration matrix mixed three different questions:

1. intrinsic/sensor identity;
2. pose recovery within one camera position; and
3. a valid planar homography between two different cameras.

Because both cameras observe approximately the same turf plane, a cross-camera
registration can legitimately produce hundreds of inliers.  Inliers and the
registration gate therefore cannot prove that two camera identities are
interchangeable.  The decisive checks are field-space error against the target
camera's known clicks and, for a same-mount control, displacement from the
identity transform.

The older cone/marking-reference rows above should be read only as a feasibility
experiment.  They were not a same-day no-drift control.  Game4 within-session
and cross-camera results are reported separately below.

## QF-era provenance correction

H2 is recorded as a bounded historical correction for the QF-era recordings,
not as a global reinterpretation of `cam0` and `cam1`:

```text
QF-era recording cam0 -> intrinsics profile cam1
QF-era recording cam1 -> intrinsics profile cam0
```

The explicit mapping is [qf_era_session_mapping.json](qf_era_session_mapping.json).
It is marked `historical_correction_candidate`, scoped to Game2/QF1/QF2, and
does not overwrite the existing calibration files.  The new H1 and H2 candidate
calibrations are under
[qf_era_hypothesis_candidates](qf_era_hypothesis_candidates/).

The candidates were re-solved from the original raw QF1 clicks.  H2 improves
the in-sample and LOO mean for both cameras, but the full distribution remains
part of the contract:

| Camera | Candidate | In-sample mean m | LOO mean / p90 / max m | 4-point holdout |
| --- | --- | ---: | ---: | ---: |
| cam0 | H1 | 0.284 | 0.530 / 0.744 / 0.750 | no solvable folds |
| cam0 | H2 | **0.179** | **0.280 / 0.362 / 0.399** | no solvable folds |
| cam1 | H1 | 0.362 | 0.701 / 1.070 / 1.389 | best 0.464 m; worst 464.831 m |
| cam1 | H2 | **0.360** | **0.635 / 1.100 / 1.561** | **best 0.368 m; worst 446.143 m** |

This is strong provenance evidence, not production validation: cam0 still has
no solvable four-point folds and cam1 H2 has a worse maximum LOO error.

## Same-day no-drift control

The reference was QF1 frame 3600 with the candidate calibration for each
hypothesis.  Targets were Game2, later QF1 frames, and QF2.  Each hypothesis
kept the reference channel explicit; only the intrinsic profile and candidate
calibration changed.  The field-space metric projects a fixed 5x5 field grid
through the reference image domain and compares both image-to-field maps in
metres.  A frame is labelled `no_drift` only when registration passes and its
mean field displacement is below that reference calibration's own LOO mean.

The table reports accepted/no-drift frames and the mean of the frame-level mean
field displacements:

| Dataset | Camera | H1 accepted / no drift | H2 accepted / no drift | H1 field mean m | H2 field mean m |
| --- | --- | ---: | ---: | ---: | ---: |
| Game2 | cam0 | 3/3 / 3/3 | 3/3 / 3/3 | 0.110 | 0.116 |
| Game2 | cam1 | 3/3 / 3/3 | 3/3 / 3/3 | 0.310 | 0.317 |
| QF1 | cam0 | 3/3 / 3/3 | 3/3 / 3/3 | 0.037 | 0.038 |
| QF1 | cam1 | 3/3 / 3/3 | 3/3 / 3/3 | 0.044 | 0.045 |
| QF2 | cam0 | 3/3 / 3/3 | 3/3 / 3/3 | 0.023 | **0.021** |
| QF2 | cam1 | 3/3 / 3/3 | 3/3 / 3/3 | 0.112 | **0.105** |

The same-day control passes for both assignments.  That validates that the
pose-recovery procedure can report a stable same-mount result, but it does not
by itself select H1 or H2.  The exact run also records transform translation,
rotation, projective coefficients, 5x5 pixel-grid displacement, field-grid
mean/p90/max displacement, registration metrics, and candidate thresholds in
the JSON output.

## Game4 within-session versus cross-camera

For Game4, H1 means same-camera reference/calibration.  H2 deliberately maps
cam0 to the cam1 reference and cam1 to the cam0 reference.  Both directions
pass the feature gate, which demonstrates why that gate cannot be the identity
decision:

| Target | Mapping | Gate | Frame-236 full mean m | Frame-236 line mean m | Field-grid mean displacement m |
| --- | --- | ---: | ---: | ---: | ---: |
| cam0 | H1 within-session | 4/4 | **0.219** | **0.067** | 0.017 |
| cam0 | H2 cross-camera | 4/4 | 0.485 | 0.407 | n/a: different image domain |
| cam1 | H1 within-session | 4/4 | **0.165** | 0.099 | 0.006 |
| cam1 | H2 cross-camera | 4/4 | 0.311 | 0.112 | n/a: different image domain |

The H2 cross-camera transforms are valid plane-induced mappings and achieve
usable field coordinates against the target clicks, but they are not identity
transforms and are materially worse than the within-session maps.  They must
not be interpreted as evidence that camera identities can be swapped freely.
The field-grid/no-drift metric is intentionally omitted for H2: its reference
and target pixels belong to different camera/image domains, so a common-pixel
comparison would be meaningless. The target-click errors are the diagnostic
for those two cross-camera directions.

For H1 within-session frames 675/1350/2025, identity-grid mean/max
displacements were 0.735/2.562 px for cam0 and 0.236/0.890 px for cam1.
Those are the appropriate pose-stability measurements. Cross-camera mappings
are marked `identity_comparable: false` in the JSON output and are excluded
from no-drift counts.

## Reproduction

The full run used the research-only manifest and wrote its large JSON artifact
outside the repository:

```bash
PYTHONPATH=product_pipeline/src python3 -m \
  product_pipeline.research.calibration_same_day_benchmark \
  --manifest /private/tmp/qf1_camera_swap_probe/qf_era_same_day_manifest.json \
  --output /private/tmp/qf1_camera_swap_probe/qf_era_same_day_benchmark_v3.json
```

No production entrypoint, calibration threshold, or shipped calibration file
was changed.  The final conclusion remains date-bounded H2 provenance for the
QF-era candidates, with explicit mappings and fail-closed validation.
