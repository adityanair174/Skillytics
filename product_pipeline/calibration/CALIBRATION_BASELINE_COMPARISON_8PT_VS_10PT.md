# Calibration Baseline Comparison: 8pt vs 10pt

Date: 2026-05-15
Inputs:
- `output/projection_baseline_8pt_check/projection_baseline_summary.json`
- `output/projection_baseline_10pt_check/projection_baseline_summary.json`
- `product_pipeline/calibration/CALIBRATION_BASELINE_DECISION.md`

Scope: read-only comparison report. No runtime/config/code changes.

## 1) Summary table comparing 8pt vs 10pt for left_camera and right_camera

| Camera | Baseline | Point Count | Mean Reprojection Error (m) | Max Reprojection Error (m) |
|---|---|---:|---:|---:|
| left_camera | 8pt | 8 | 0.2712 | 0.6281 |
| left_camera | 10pt | 10 | 0.1777 | 0.5814 |
| right_camera | 8pt | 8 | 0.1382 | 0.1870 |
| right_camera | 10pt | 10 | 0.2400 | 0.7889 |

Delta (10pt vs 8pt):

| Camera | Point Count Δ | Mean Error Δ (m) | Mean Error Δ (%) | Max Error Δ (m) | Max Error Δ (%) |
|---|---:|---:|---:|---:|---:|
| left_camera | +2 | -0.0935 | -34.49% | -0.0467 | -7.43% |
| right_camera | +2 | +0.1017 | +73.62% | +0.6020 | +321.92% |

## 2) Point count comparison

- Both cameras increase from 8 points to 10 points (+2 each) in the 10pt baseline.
- Higher point count alone does not guarantee better fit quality for both cameras.

## 3) Mean reprojection error comparison

- left_camera: improves from 0.2712 m (8pt) to 0.1777 m (10pt), a 34.49% reduction.
- right_camera: degrades from 0.1382 m (8pt) to 0.2400 m (10pt), a 73.62% increase.

Interpretation: mean fit improves materially for left, but worsens substantially for right.

## 4) Max reprojection error comparison

- left_camera: improves from 0.6281 m (8pt) to 0.5814 m (10pt), a 7.43% reduction.
- right_camera: degrades from 0.1870 m (8pt) to 0.7889 m (10pt), a 321.92% increase.

Interpretation: right_camera in 10pt introduces a major worst-case outlier risk.

## 5) Source/destination bounds comparison

left_camera bounds:
- 8pt source bounds: x=[646.26, 1948.52], y=[212.19, 732.76]
- 10pt source bounds: x=[544.79, 1525.40], y=[290.84, 684.50]
- 8pt destination bounds (m): x=[0.00, 37.25], y=[0.00, 20.00]
- 10pt destination bounds (m): x=[0.00, 37.25], y=[0.00, 13.88]

right_camera bounds:
- 8pt source bounds: x=[-158.95, 1223.02], y=[231.37, 740.21]
- 10pt source bounds: x=[8.83, 992.39], y=[276.15, 716.82]
- 8pt destination bounds (m): x=[0.00, 37.25], y=[0.00, 20.00]
- 10pt destination bounds (m): x=[0.00, 37.25], y=[0.00, 13.88]

Notes:
- 10pt destination coverage for both cameras is compressed in y (max y: 13.88 m vs 20.00 m in 8pt summary).
- Source bounds also shift materially between baselines, so this is not a pure like-for-like point-distribution extension.

## 6) Interpretation of results

Evaluating the stated conclusion against measured metrics:

- "10pt improves left_camera point fit": supported.
  - Mean and max reprojection errors both decrease on left_camera.

- "10pt worsens right_camera point fit substantially": supported.
  - Mean error increases by ~74%.
  - Max error increases by ~322%, indicating severe right-camera outlier behavior.

- Mixed-camera outcome means baseline quality is asymmetric: left improves, right regresses strongly.

## 7) Recommendation on whether to promote 10pt right now

Recommendation: do NOT promote 10pt to runtime default at this time.

Rationale:
- Right-camera degradation is substantial in both mean and worst-case error.
- Current evidence does not show safe overall two-camera improvement.
- This aligns with `CALIBRATION_BASELINE_DECISION.md`: no runtime default change without matched downstream projection audit and runtime behavior checks.

## 8) Remaining evidence needed before changing runtime default

Before any promotion decision, collect the same evidence gates already defined in `CALIBRATION_BASELINE_DECISION.md`:

1. Matched projection audit in correct coordinate space per baseline.
2. Lower-band anchor evidence to evaluate one-sided drift/signed bias.
3. Calibration debug visual proof (reprojection overlays, field probes) for both baselines on identical frames.
4. Short canonical A/B runs with identical inputs/settings except calibration file.
5. Stability checks (supported-region distribution, edge saturation, outliers, trust/support behavior).
6. Promotion thresholds check (median/p90/bias/edge-saturation gates).

Additional immediate need from this comparison:
- Focused right_camera root-cause audit for the 10pt set (point placement quality, correspondence consistency, and spatial spread relative to runtime projection support regions).

## 9) Next validation experiment

Run the next controlled experiment as a downstream projection audit + short runtime A/B, with right-camera emphasis:

A) Baseline A (current default): `product_pipeline/calibration/calibration_undistorted_8pt.yaml`
B) Baseline B (candidate): `product_pipeline/calibration/calibration_points.yaml`

Protocol:
1. Use one fixed frame pair / short clip segment from current venue setup.
2. Generate calibration debug artifacts for A and B at same frame index.
3. Run projection audit in each baseline’s correct coordinate-space mode.
4. Run short canonical A/B with identical settings, changing only `--calibration-points`.
5. Compare:
   - per-camera projection errors (median/p90/max)
   - signed x-bias and lower-band behavior
   - support/trust fields and field-map plausibility
   - explicit right_camera outlier patterns
6. Decide promotion only if right_camera regression is eliminated and full gate criteria pass.

---

Decision in this report: keep current runtime default unchanged; 10pt is not promotion-ready yet due to substantial right_camera fit regression pending downstream projection audit.