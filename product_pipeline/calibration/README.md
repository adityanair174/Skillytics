# Calibration Guide

The canonical pipeline requires manual field-plane calibration for both cameras.

## Current Operational Baseline and Accuracy Status

The canonical launcher currently uses
[calibration_undistorted_8pt.yaml](calibration_undistorted_8pt.yaml), paired
with [camera_intrinsics.json](camera_intrinsics.json) and
`undistort_mode: pinhole`. Treat this as the **operational default A**, not as
an accuracy-validated calibration.

Use [qf1-fisheye.yaml](../configs/profiles/qf1-fisheye.yaml) for QF-1, QF-2 and
Game 2 (one camera pose on 2025-07-05). It keeps
[calibration_qf_era_camera_model.yaml](calibration_qf_era_camera_model.yaml),
[camera_intrinsics_qf_era.json](camera_intrinsics_qf_era.json),
`undistort_mode: fisheye`, and `fisheye_balance: 0.0` together. These recordings
label the cameras the other way round from the bodies: keep `left_video` = the
`cam0` file, and the QF-era lens file gives each label its body's lens. The
calibration is a lens-fixed camera model fitted to the QF-1 clicks
([record](QF_ERA_CAMERA_MODEL_2026_10_13.md); it supersedes
[calibration_qf1_fisheye.yaml](calibration_qf1_fisheye.yaml), which used the
wrong lenses). Its clicks constrained the solve, so its accuracy state is
`in_sample_only` and `validated: false`.

For QF-1 alone, [qf1-heldout.yaml](../configs/profiles/qf1-heldout.yaml) swaps
in [calibration_qf_era_heldout.yaml](calibration_qf_era_heldout.yaml), the same
camera model with four full points per camera held out of the fit; it is
`held_out_validated` ([record](QF_ERA_HELDOUT_VALIDATION_2026_10_31.md)). The
drift gate keeps that evidence for QF-1 only (QF-2's left camera creeps within
the match; Game 2 was never checked), so QF-2 and Game 2 stay on `qf1-fisheye`.

[calibration_points.yaml](calibration_points.yaml) is the historical 10-point
comparison/reference set. The opt-in
[calibration-b profile](../configs/profiles/calibration-b.yaml) remains useful
for candidate diagnostics. Neither is held-out validated. A file can be
runtime-launchable and still be unfit for publishing metre-denominated claims.

Historical solve-fit observations from April 6, 2026 (in-sample consistency,
not predictive accuracy):
- then-current 10-point reference: left/right RMSE `0.249m / 0.342m`, inlier ratio `1.0 / 1.0`
- old 5-point seed: left/right RMSE `0.345m / 0.476m`, inlier ratio `1.0 / 1.0`
- [calibration_points_16pt.yaml](calibration_points_16pt.yaml): left/right RMSE `30.49m / 28.91m`, inlier ratio `0.31 / 0.31`

Important:
- the 16-point set is a known degraded reference, not a fallback
- more points are not automatically better
- prefer `8-10` clean, guidance-consistent cones over a noisy wide set
- the current `limited_width_coverage` warning is not about the visible top far sideline; the historical 10-point reference already uses `C01-C05`
- the missing width coverage is the other field-width band, mainly the lower-row anchors `C10-C14` and `C16`

## Inputs

Provide a calibration YAML with:
- image points per camera (`image_points`)
- corresponding field points in meters (`field_points_m`)
- field dimensions in meters (`field.length_m`, `field.width_m`)

Minimum: 4 point pairs per camera.

Point-and-line solvers may also emit `support_image_points` per camera. These
are manually observed field-line pixels in the same coordinate space as
`image_points`; a non-empty set completely defines the projection trust hull
and does not add synthetic point correspondences to the homography solve. It
must contain at least three finite, non-collinear `[x, y]` points. Preserve this
field when a calibration is bridged through synthetic correspondences,
otherwise the runtime quality gate will discard real line-constraint coverage.

For production with fixed cameras, target clean correspondences spread across near/mid/far field, but do not add a cone unless both cameras can place it confidently and the solve remains improved.

## Canonical Venue Templates

- `calibration/field_37_25x27_75.yaml`
- `calibration/cone_layout.template.yaml`

## Recommended Workflow (Cam0 Left, Cam1 Right)

1. Extract one representative frame from each camera:

```bash
./scripts/extract_calibration_frames.sh \
  --left-video /abs/path/cam0.mp4 \
  --right-video /abs/path/cam1.mp4 \
  --frame-index 300 \
  --out-dir /tmp/skillytics_calibration_frames
```

2. Open the browser calibration tool:

```bash
python3 -m http.server 5174 --directory /Users/adityanair/Dev/skillytics/product_pipeline/web/calibration_tool
```

Then open `http://localhost:5174` and:
- load left/right extracted images
- load cone layout YAML with measured `x_m`, `y_m`
- click cone IDs on both camera views
- export `calibration_points.yaml`

### Guided Minimal-Click Workflow

When the raw images make cone identity ambiguous, start from a trusted seed click payload and generate guidance first.

Prepare guidance JSON and optional annotated guide images:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.calibration_guidance prepare \
  --left-image /Users/adityanair/Dev/skillytics/product_pipeline/calibration/cam0_marking_frame.png \
  --right-image /Users/adityanair/Dev/skillytics/product_pipeline/calibration/cam1_marking_frame.png \
  --out-json /tmp/calibration_guidance.json \
  --left-guide-image /tmp/cam0_guide.png \
  --right-guide-image /tmp/cam1_guide.png
```

Defaults for this helper:
- cone layout: `calibration/cone_layout.template.yaml`
- field spec: `calibration/field_37_25x27_75.yaml`
- trusted seed clicks: `calibration/existing_clicks.json`

Then in the browser tool:
- load the cone layout YAML
- load the seed click payload
- load the guidance JSON
- load the left/right images
- use `Next Target` to jump only through recommended missing cones

The tool now:
- keeps the same cone selected until both cameras are clicked
- overlays predicted positions from the seed calibration
- warns when a click is far from the predicted position
- blocks export on suspicious clicks unless you explicitly enable the override checkbox

Validate a candidate click payload before trusting it:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.calibration_guidance validate \
  --guidance-json /tmp/calibration_guidance.json \
  --candidate-click-points /abs/path/calibration_click_points.json
```

This reports:
- matched cone IDs
- suspicious cones
- outlier distances from the seed prediction
- whether the expanded set improves, keeps, or degrades the provisional solve

Practical recommendation:
- start from the trusted 5-point seed
- add only recommended visible cones
- prefer 8-10 high-confidence points over a noisy 16-point set
- treat far-sideline cones as non-targets unless guidance explicitly marks them usable

Current recommended additions from the checked-in guidance are:
- `C05`
- `C07`
- `C09`
- `C15`

3. Optional CLI conversion from click payload to canonical YAML:

```bash
python -m product_pipeline.calibration_builder \
  --cone-layout /abs/path/cone_layout.yaml \
  --click-points /abs/path/calibration_click_points.json \
  --out /abs/path/calibration_points.yaml
```

## Solve Calibration

```bash
./scripts/calibrate_from_points.sh \
  --calibration-points /abs/path/calibration_points.yaml \
  --field-spec /abs/path/field_template.yaml \
  --out /abs/path/output/calibration_solution.json
```

## Projection Debug Workflow

Use the calibration QA workflow when the field-map projection looks biased or one-sided:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.calibration_debug \
  --left-video /abs/path/cam0.mp4 \
  --right-video /abs/path/cam1.mp4 \
  --frame-index 300 \
  --calibration-points /Users/adityanair/Dev/skillytics/product_pipeline/calibration/calibration_points.yaml \
  --field-spec /Users/adityanair/Dev/skillytics/product_pipeline/calibration/field_37_25x27_75.yaml \
  --out-dir /tmp/skillytics_calibration_debug \
  --detection-mode mock
```

Outputs:
- `left_reprojection_debug.png`
- `right_reprojection_debug.png`
- `field_map_probe.png`
- `projection_probe_report.json`

This report is the fastest way to answer:
- are the clicked calibration anchors themselves drifting?
- is the homography solve geometrically narrow or degraded?
- do player bottom-center projections land plausibly on the field map?

If you run this on still images with `--detection-mode none`, the field map probe is expected to contain no player points. Use that output only for anchor proof, not for player projection proof.

## 16-Point Forensics

Use the forensics report to prove why the old 16-point artifact is rejected:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.calibration_forensics \
  --baseline-calibration-points /Users/adityanair/Dev/skillytics/product_pipeline/calibration/calibration_points.yaml \
  --suspect-calibration-points /Users/adityanair/Dev/skillytics/product_pipeline/calibration/calibration_points_16pt.yaml \
  --field-spec /Users/adityanair/Dev/skillytics/product_pipeline/calibration/field_37_25x27_75.yaml \
  --out-json /Users/adityanair/Dev/skillytics/product_pipeline/calibration/calibration_points_16pt.audit.json
```

This report records:
- overlapping cone IDs shared with the good 10-point baseline
- per-camera pixel deltas for those shared IDs
- aligned shared IDs vs corrupted shared IDs
- inlier and outlier cone IDs in the suspect solve

## Projection Truth Audit

Use the projection audit when the goal is not just a good homography fit, but proving that left-camera player mapping is metrically believable against known field markers.

Template payload:
- [projection_audit_markers.template.yaml](/Users/adityanair/Dev/skillytics/product_pipeline/calibration/projection_audit_markers.template.yaml)
- [markings_audit_subset_layout.yaml](/Users/adityanair/Dev/skillytics/product_pipeline/calibration/markings_audit_subset_layout.yaml) for the browser-UI marking-video workflow
- [lower_band_truth_pack.template.yaml](/Users/adityanair/Dev/skillytics/product_pipeline/calibration/lower_band_truth_pack.template.yaml) for the canonical full-field lower-band truth pack
- [lower_band_truth_pack_layout.yaml](/Users/adityanair/Dev/skillytics/product_pipeline/calibration/lower_band_truth_pack_layout.yaml) for repeatable browser-tool clicking of that truth pack

Recommended capture setup:
- same runtime camera position, resolution, and lens mode
- empty pitch
- one sharp still frame from each camera is enough
- use large temporary markers for the lower-band anchors `C10-C14` and `C16`

Run the audit:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.projection_audit \
  --left-image /abs/path/cam0_calibration_frame.png \
  --right-image /abs/path/cam1_calibration_frame.png \
  --calibration-points /Users/adityanair/Dev/skillytics/product_pipeline/calibration/calibration_points.yaml \
  --field-spec /Users/adityanair/Dev/skillytics/product_pipeline/calibration/field_37_25x27_75.yaml \
  --marker-payload /abs/path/projection_audit_markers.yaml \
  --out-dir /tmp/skillytics_projection_audit
```

If the calibration path is an undistorted runtime path, audit it in the same coordinate space:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.projection_audit \
  --left-image /abs/path/cam0_calibration_frame.png \
  --right-image /abs/path/cam1_calibration_frame.png \
  --calibration-points /Users/adityanair/Dev/skillytics/product_pipeline/calibration/calibration_undistorted_8pt.yaml \
  --field-spec /Users/adityanair/Dev/skillytics/product_pipeline/calibration/field_37_25x27_75.yaml \
  --marker-payload /Users/adityanair/Dev/skillytics/product_pipeline/calibration/lower_band_truth_pack.template.yaml \
  --camera-intrinsics /Users/adityanair/Dev/skillytics/product_pipeline/calibration/camera_intrinsics.json \
  --projection-mode undistorted_runtime_space \
  --out-dir /tmp/skillytics_projection_audit_undistorted
```

Important:
- `raw_image_space` and `undistorted_runtime_space` results are not comparable to each other
- the live `calibration_undistorted_8pt.yaml` path must be audited in `undistorted_runtime_space`
- the audit JSON now records `inputs.projection_mode` and `audit_geometry.support_reference_coordinate_space`

Outputs:
- `left_clicked_markers.png`
- `right_clicked_markers.png`
- `projection_audit.json`
- `left_projection_audit.png`
- `right_projection_audit.png`
- `field_projection_audit.png`

When the marker clicks are strong enough, the audit also exports a conservative RANSAC-based candidate calibration built from marker IDs that are inliers in **both** cameras:
- `projection_audit_inlier_calibration_points.yaml`
- `projection_audit_inlier_calibration_solution.json`

Use this candidate as a triage artifact, not an automatic promotion:
- it is useful when the audit proves that a subset of clicked markers is self-consistent
- it is especially helpful for dense marking-grid videos where a few ambiguous markers can otherwise poison the whole solve

Candidate-screening audit criteria (not the publication gate):
- keep the operational default until a candidate passes these geometric and
  runtime screens
- the audit only recommends a candidate for further validation when:
  - left supported-region median error is `<= 0.75m`
  - left supported-region p90 error is `<= 1.5m`
  - absolute signed x-bias is `<= 0.5m`
  - exact edge-saturated audit markers are `<= 2%`
  - lower-band markers are present and do not show one-sided drift
  - runtime image sizes match the calibration image sizes exactly

These median/p90/bias criteria rank and reject calibration candidates. They do
not earn `held_out_validated` and cannot unlock projection-derived product
metrics. Publication still requires the independent held-out evidence contract
below.

### Canonical Lower-Band Truth Workflow

Use the canonical lower-band pack when the question is full-field minimap trust, not just solve RMSE.

Workflow:
1. Capture one empty-pitch frame from both cameras at the exact runtime resolution and lens mode.
2. Place independent audit markers using the canonical lower row:
   - `C10`
   - `C11`
   - `C12`
   - `C13`
   - `C14`
3. Keep the upper and mid checks too:
   - `C01`
   - `C03`
   - `C05`
   - `C06`
   - `C08`
   - `C09`
   - `C15`
   - `C16`
4. Click those markers in the browser tool using [lower_band_truth_pack_layout.yaml](/Users/adityanair/Dev/skillytics/product_pipeline/calibration/lower_band_truth_pack_layout.yaml).
5. Export the click payload and either:
   - convert it to a marker payload, or
   - transcribe it into [lower_band_truth_pack.template.yaml](/Users/adityanair/Dev/skillytics/product_pipeline/calibration/lower_band_truth_pack.template.yaml)
6. Run `projection_audit` on each calibration candidate in the correct projection mode.

Promotion expectation:
- at least `2` far-lower-band markers are mandatory
- `4+` lower-band markers are strongly preferred so signed bias and median lower-band error are meaningful
- a candidate that wins on RMSE but still loses on lower-band truth is not promotable

### Markings.zip Audit via the Same Browser UI

If you already have the fixed-camera marking videos with known field coordinates, you can use the same browser click tool instead of hand-writing a marker payload.

Known-good first pass:
- videos:
  - `/Users/adityanair/Desktop/Footy-videos-Adi/Markings/cam0_2026-01-12_03-11-10.mp4`
  - `/Users/adityanair/Desktop/Footy-videos-Adi/Markings/cam1_2026-01-12_03-11-10.mp4`
- recommended first frame index: `480`
- layout to load in the UI:
  - [markings_audit_subset_layout.yaml](/Users/adityanair/Dev/skillytics/product_pipeline/calibration/markings_audit_subset_layout.yaml)

Why this layout:
- it uses 12 markers with broad coverage, including 4 lower-band markers
- marker IDs encode the original grid as `M_y??_x??`
- the YAML already stores them in repo axis order `(x_m, y_m)`, so you do not need to swap coordinates manually

First-pass marker set:
- far/top row: `M_y00_x00`, `M_y00_x15`, `M_y00_x30`, `M_y00_x37_25`
- middle row: `M_y10_x05`, `M_y10_x15`, `M_y10_x25`, `M_y10_x35`
- lower band: `M_y20_x05`, `M_y20_x15`, `M_y20_x25`, `M_y20_x35`

Workflow:
1. Extract the frame pair from the marking videos:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

./scripts/extract_calibration_frames.sh \
  --left-video /Users/adityanair/Desktop/Footy-videos-Adi/Markings/cam0_2026-01-12_03-11-10.mp4 \
  --right-video /Users/adityanair/Desktop/Footy-videos-Adi/Markings/cam1_2026-01-12_03-11-10.mp4 \
  --frame-index 480 \
  --out-dir /tmp/skillytics_markings_audit_frames
```

2. Open the browser UI and load:
- cone layout YAML:
  - [markings_audit_subset_layout.yaml](/Users/adityanair/Dev/skillytics/product_pipeline/calibration/markings_audit_subset_layout.yaml)
- left image:
  - `/tmp/skillytics_markings_audit_frames/left_frame_000480.png`
- right image:
  - `/tmp/skillytics_markings_audit_frames/right_frame_000480.png`

3. Click the 12 markers in both cameras and export the click payload JSON.

4. Feed that exported click payload directly into `projection_audit`:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.projection_audit \
  --left-image /tmp/skillytics_markings_audit_frames/left_frame_000480.png \
  --right-image /tmp/skillytics_markings_audit_frames/right_frame_000480.png \
  --calibration-points /Users/adityanair/Dev/skillytics/product_pipeline/calibration/calibration_points.yaml \
  --field-spec /Users/adityanair/Dev/skillytics/product_pipeline/calibration/field_37_25x27_75.yaml \
  --cone-layout /Users/adityanair/Dev/skillytics/product_pipeline/calibration/markings_audit_subset_layout.yaml \
  --click-points /abs/path/exported_click_points.json \
  --out-dir /tmp/skillytics_markings_projection_audit
```

This keeps the workflow simple:
- use the same browser tool for clicking
- let `projection_audit` convert the exported click payload into audit markers automatically
- inspect the lower-band error before deciding whether a rebuild is worth it

## Controlled Width-Coverage Rebuild

Do not reuse coordinates from the old 16-point file.

Rebuild from the accepted 10-point baseline only, one cone at a time, using repeated clicks and median selection.

Template payload:
- [repeatability_payload.template.yaml](/Users/adityanair/Dev/skillytics/product_pipeline/calibration/repeatability_payload.template.yaml)

Recommended candidate order:
1. `C16`
2. `C12`
3. `C11`
4. `C13`
5. `C10`
6. `C14`

Evaluate one candidate cone:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.calibration_rebuild \
  --baseline-calibration-points /Users/adityanair/Dev/skillytics/product_pipeline/calibration/calibration_points.yaml \
  --cone-layout /Users/adityanair/Dev/skillytics/product_pipeline/calibration/cone_layout.template.yaml \
  --field-spec /Users/adityanair/Dev/skillytics/product_pipeline/calibration/field_37_25x27_75.yaml \
  --repeatability-payload /abs/path/repeatability_payload.yaml \
  --left-video /abs/path/cam0.mp4 \
  --right-video /abs/path/cam1.mp4 \
  --out-report-json /tmp/calibration_candidate_report.json \
  --out-calibration-points /tmp/calibration_candidate.yaml
```

This evaluation enforces:
- click repeatability (`<= 6 px` max deviation per camera)
- RMSE and RMSE-delta gates
- full inlier support
- better width coverage
- per-cone reprojection error checks
- leave-one-out stability checks
- runtime image-size consistency against the actual videos

## Coordinate Convention

Field coordinates use meters:
- `x`: along field length (`0` to `length_m`)
- `y`: along field width (`0` to `width_m`)
- origin `(0,0)` is top-left of field

## Calibration Quality Evidence Contract

A homography scored against the same correspondences that produced it reports
its own fit, not its accuracy. Three claims are kept separate and must never be
substituted for one another.

| Claim | What it measures | Can it support a readiness decision? |
| --- | --- | --- |
| `bridge_consistency` | Residual against synthetic points generated by projecting `field_points_m` through the fitted homography. | No. It is serialization consistency and collapses to ~1e-4 m by construction. |
| `in_sample` | Residual against the real observations that constrained the solve. | No. Optimistically biased; it is a floor on error, not an estimate of it. |
| `held_out` | Residual against observations withheld from the solve. | Yes. This is the only class that does. |

### Declaring provenance

Calibration YAMLs may carry a `calibration_evidence` block:

```yaml
calibration_evidence:
  schema_version: 2
  correspondence_provenance: synthetic_bridge   # or: measured
  in_sample_fit:
    thresholds: null
    threshold_decision_required: true
    left_camera:
      full_point_count: 5
      line_observation_count: 42
      point_residual_m: {n: 5, mean_m: ..., median_m: ..., p90_m: ..., max_m: ..., rmse_m: ...}
      line_deviation_m: {n: 42, ...}
  held_out_validation:
    status: unavailable
    reason: No held-out current-pose truth exists for this calibration.
```

Rules:

- A YAML with **no** block parses as `unknown` provenance. Absence of a
  declaration is not a claim of measurement, so it is never upgraded to
  `measured`.
- A `synthetic_bridge` block **must** carry `in_sample_fit`; the bridged
  residual alone cannot describe quality, so a bare declaration is rejected.
- `support_image_points` define the projection trust hull **only**. They are
  never consumed as correspondences: 64 of QF-1's 75 clicks are line-only
  observations that fix one field coordinate, and treating them as full 2D
  pairs would invent the unmeasured axis.
- Point and line residual populations overlap by construction (a full point on
  a field line also constrains that line). The two counts must not be summed.

### Earning `held_out_validated`

Held-out validation fails closed. Declaring `status: available` is a statement
of intent, not evidence, so a block must satisfy **every** requirement below or
it is rejected with named reasons:

```yaml
held_out_validation:
  status: available
  independent_of_solve: true        # withheld from the fit, not reused from it
  decision: pass                    # a human accepted the comparison
  evidence_artifacts:               # real image/video files that actually decode
    - evidence/qf1_held_out_overlay.png
  per_camera:                       # both cameras, each with n >= 4
    left_camera:  {n: 12, mean_m: .., median_m: .., p90_m: .., max_m: .., rmse_m: ..}
    right_camera: {n: 10, mean_m: .., median_m: .., p90_m: .., max_m: .., rmse_m: ..}
```

A block that never claims availability is recorded as *no attempt*, not as a
rejection — absence of evidence is not evidence offered and refused.

**Per match, the cameras must still hold the pose.** Held-out evidence describes
the calibration at one camera pose, the ground's reference. Before a run
(`run_game`, so also every cloud job and live finish) counts it, it checks its
own two videos against that reference with the drift gate
(`calibration_pose_check`, see [GROUND_REGISTRY_AND_DRIFT_GATE.md](GROUND_REGISTRY_AND_DRIFT_GATE.md)):

- the run's ground is the entry in `grounds/` whose `reference_calibration` is
  this calibration (same content; a gate's `pose_check` block aside, and for a
  corrected game calibration its re-aimed points);
- the evidence counts when both cameras are `unchanged`;
- it also counts when a moved camera's corrected pose qualifies under
  `corrected_pose_inheritance/1.0.0` and the run's lens model is the ground's:
  the run then projects with the gate's corrected game calibration;
- otherwise (a camera moved and does not qualify, could not be verified, a lens
  mismatch, no or two ground entries, a gate error) the run projects with the
  calibration it was given and replaces `held_out_validation` with
  `status: unavailable` and the reason, so it reads `in_sample_only`.

The record is in the run manifest (`distance_quality.calibration_pose_check`,
with `projection: given|corrected`) and the gate's report, game calibration and
overlays in `pose_check/`.

### Two ceilings, deliberately separate

| Ceiling | Question it answers | Statistic | Value |
| --- | --- | --- | --- |
| Physical plausibility | Is this a measurement at all? | `max_m` | The real field diagonal (QF-1: **46.45 m** from 37.25 × 27.75), falling back to `HELD_OUT_MAX_PLAUSIBLE_ERROR_M` = 50 m only when the caller cannot supply it |
| Production acceptance | Is this good enough to publish? | `mean_m` **only** | `HELD_OUT_MAX_ACCEPTED_MEAN_ERROR_M` = 1.0 m, versioned `calibration_accuracy_policy/2.1.0` (including decoded visual evidence) |

Plausibility is a sanity bound, not an accuracy judgement: it distinguishes a
broken value from a bad calibration. Acceptance is the accuracy judgement.

### Which statistic controls acceptance

**Mean error, and nothing else.** The repository's approved rule gates the mean
(`scripts/calibration_audit.py --fail-mean-error-m 1.0`, applied as
`mean_error > threshold`; `CALIBRATION_AUDIT_WORKFLOW.md`: "`> 1.0m`: fail").

A 1.0 m bound on *maximum* error is a materially different and far stricter
rule. `median_m`, `p90_m`, `max_m` and `rmse_m` are **recorded but never
gated** — inferring a bound for any of them would manufacture a policy the
project never agreed to. Each needs its own approval against real held-out data
before it can gate anything. Every verdict records this explicitly:

```json
"unapproved_statistic_thresholds": {
  "median_m": null, "p90_m": null, "max_m": null, "rmse_m": null
}
```

### The payload does not choose its own threshold

`accepted_max_error_m` is **not** required and **not** honoured. If present it
is recorded as `payload_declared_bound_ignored` and has no effect in either
direction — it can neither buy acceptance nor block it. What counts as
publishable is a project decision, owned by the versioned policy
(`policy.owner: "project"`).

### Sufficient observations

Each camera must independently supply at least
`HELD_OUT_MIN_OBSERVATIONS_PER_CAMERA` = 4 held-out observations. This is a
structural minimum rather than a tuned quality threshold: a planar homography
has 8 degrees of freedom and is determined by 4 point correspondences, so fewer
cannot constrain it. Each camera has its own homography, so validating one says
nothing about the other.

### Field geometry provenance

The plausibility bound is auditable rather than an unexplained constant. Solve
results and run manifests record:

```json
"calibration_field_geometry": {
  "length_m": 37.25, "width_m": 27.75,
  "diagonal_m": 46.450242195278165,
  "diagonal_derivation": "hypot(length_m, width_m)"
}
```

and the verdict records `physical_plausibility_basis`
(`field_diagonal_m` or `generic_fallback`).

### Visual evidence

`evidence_artifacts` must be regular, non-empty files with a supported image or
video suffix (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`,
`.mp4`, `.mov`) **and the media must actually decode**. Images must decode with
positive dimensions; videos must open and yield at least one positive-dimension
frame. Renaming text or truncated bytes to a media extension fails closed. A
directory, JSON blob, Markdown note, or corrupt file cannot prove that somebody
reviewed the projection.

### Accuracy states

| State | Meaning |
| --- | --- |
| `unvalidated` | No residual evidence and no accepted held-out validation. |
| `unverified_residual` | Residuals exist but provenance is undeclared, so they cannot be attributed to a bridged, in-sample, or held-out population. |
| `in_sample_only` | Provenance is declared and residuals are in-sample. Optimistically biased. |
| `held_out_validated` | Independent held-out evidence was supplied and accepted. The only state that opens readiness. |

### Numeric hygiene

Residual populations must be finite and non-negative; a NaN, an infinity, or a
negative distance is a broken measurement, not a small error, and is rejected
rather than summarized. Persisted summaries must additionally satisfy every
invariant a real distribution obeys:

    median <= p90 <= max        mean <= rmse <= max

They are also checked for agreement between `n` and the declared counts, and
for reporting `null` rather than `0.0` on an empty population.

### Schema versioning

`calibration_evidence.schema_version` is currently `2`. Version `1` still
parses for its in-sample content but can never yield a validated verdict,
because it predates the held-out acceptance requirements and cannot express
them. Version parsing is strict: `2.9` is not "version 2" and `true` is not
`1` — both are rejected rather than truncated.

### Thresholds

`in_sample_fit.thresholds` is deliberately `null`. The existing `0.5 m` bound
was chosen for a reprojection RMSE and carries no justification for a mean,
p90, max, or line-deviation statistic — QF-1's right camera already shows an
in-sample max of `0.662 m` against that bound. Gating on these numbers requires
its own threshold decision made against real data.

### Effect on readiness

`production_readiness.gates.calibration_validated` is true only when held-out
evidence exists. Identity continuity says nothing about whether the metres
those identities sit at are correct, so unvalidated calibration withholds
readiness and withholds every metre-denominated metric in the post-game report
under `calibration_accuracy_unvalidated`. This is distinct from
`calibration_gate_failed`, which means the residual bound was breached.

### Historical artifacts

Run manifests written before this contract carry no semantics field. Benchmark
rollups label them `unverified-semantics` rather than restating them as
accuracy evidence; the recorded `0.000m` entries in `benchmark-history.md` are
bridged residuals, not measurements.
