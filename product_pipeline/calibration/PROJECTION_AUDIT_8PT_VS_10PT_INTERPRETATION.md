# Projection Audit Interpretation: 8pt vs 10pt

Date: 2026-05-15
Author: Skillytics engineering audit note

## 1) What was compared

We ran `product_pipeline.projection_audit` on the same known frame pair for both calibration candidates, and compared metric + visual outputs.

Shared frame inputs:
- `product_pipeline/calibration/cam0_marking_frame.png`
- `product_pipeline/calibration/cam1_marking_frame.png`

Shared click truth payload:
- `product_pipeline/calibration/current_baseline_clicks_10pt.json`

Compared calibration runs:
- 10pt candidate
  - calibration: `product_pipeline/calibration/calibration_points.yaml`
  - projection mode: `raw_image_space`
- 8pt runtime default candidate
  - calibration: `product_pipeline/calibration/calibration_undistorted_8pt.yaml`
  - projection mode: `undistorted_runtime_space`
  - camera intrinsics: `product_pipeline/calibration/camera_intrinsics.json`

Observed summary metrics:
- 10pt left median: 0.065m, p90: 0.324m
- 10pt right median: 0.085m, p90: 0.448m
- 8pt left median: 11.573m, p90: 17.741m
- 8pt right median: 10.882m, p90: 17.649m

## 2) What coordinate spaces were used

Two different coordinate contracts were exercised intentionally:

- `raw_image_space`:
  - UV clicks are interpreted in the original distorted image pixel space.
  - Appropriate for raw-image calibrations and raw click payloads.

- `undistorted_runtime_space`:
  - UV clicks are first interpreted/compared in runtime undistorted space.
  - Requires camera intrinsics and undistortion-consistent click truth.
  - Appropriate for `calibration_undistorted_8pt.yaml` when runtime projection operates in undistorted space.

Key implication: the click payload itself must match the audit mode’s coordinate space, or errors can be dominated by space mismatch rather than true calibration quality.

## 3) Why the 10pt audit result is likely valid for the current raw click payload

The 10pt run used:
- raw-space calibration (`calibration_points.yaml`)
- raw-space projection mode (`raw_image_space`)
- raw-space clicks from `current_baseline_clicks_10pt.json`

This is a space-consistent setup. Very low median and p90 errors on both cameras strongly indicate internal geometric consistency for this specific raw-space payload/frame context. In short: the 10pt result is likely measuring what we intended to measure for raw-space behavior.

## 4) Why the 8pt audit result may be invalid due to coordinate-space mismatch

The 8pt run used undistorted runtime projection mode, but reused the same click truth payload that was created for the raw-space 10pt baseline (`current_baseline_clicks_10pt.json`).

That creates a likely mismatch:
- calibration expects/evaluates in undistorted runtime space,
- click truth points are likely raw-space UVs.

In this condition, very large errors can be produced even if the underlying 8pt calibration is usable in its intended runtime path. Therefore, the 8pt numeric result here is best interpreted as inconclusive for absolute quality, because audit truth and projection space are not proven to be aligned.

## 5) Why we should not immediately promote 10pt despite strong audit numbers

Even with strong raw-space audit metrics, immediate runtime promotion is not yet justified because:

1. Runtime contract risk:
   - Current runtime default path is undistorted 8pt (`calibration_undistorted_8pt.yaml`).
   - Promoting a raw-space 10pt baseline changes projection contract and can impact downstream logic unexpectedly.

2. Evidence scope is narrow:
   - This audit uses one known frame set and one click payload.
   - It is not yet a downstream behavior validation across smoke clip player foot-points / minimap trajectories / analytics outputs.

3. Lower-band/full-pitch promotion criteria are not fully closed:
   - Current evidence does not complete full independent lower-band truth coverage in the intended runtime space for both candidates.

4. A/B in intended runtime modes is incomplete:
   - We do not yet have like-for-like downstream comparisons where each calibration is evaluated in its intended operational mode over a smoke sequence.

## 6) What evidence is still missing

Missing evidence before any default switch decision:

- Undistorted-space truth markers (or correctly transformed markers) for auditing 8pt in `undistorted_runtime_space`.
- A smoke-frame or short-window downstream A/B where:
  - 8pt runs in its intended undistorted runtime mode,
  - 10pt runs in its intended raw runtime mode (or an explicitly adapted undistorted variant),
  - outputs are compared on projection stability and analytics plausibility.
- Visual proof on representative player foot-point projections (not only calibration marker reprojection).
- Consistent acceptance criteria across both calibrations for minimap drift/bias and support region behavior.

## 7) What the next correct validation experiment should be

Recommended next experiment (no config/code changes required):

Path A (preferred for geometric truth):
1. Produce marker click truth in undistorted coordinate space for the same known frame pair, OR transform trusted raw markers into undistorted space with the same intrinsics pipeline used at runtime.
2. Re-run projection audit for 8pt in `undistorted_runtime_space` with that aligned truth.
3. Compare updated 8pt metrics/overlays against the existing 10pt raw-space audit as “each in intended mode, with space-aligned truth”.

Path B (runtime behavior validation):
1. Run short smoke-frame/clip projection comparisons for each calibration in its intended mode.
2. Compare downstream outputs (projected foot-points, minimap track consistency, and obvious bias/drift artifacts).
3. Decide promotion only if geometric + downstream behavior both pass predefined thresholds.

## 8) Clear recommendation for runtime default today

Recommendation today:
- Keep runtime default as `calibration_undistorted_8pt.yaml` for now.
- Treat the 10pt audit as strong evidence that raw-space 10pt is internally consistent with the current raw click payload.
- Treat the 8pt audit in this comparison as inconclusive (not failed) until truth clicks are aligned to undistorted space (or equivalently transformed).
- Run the next validation experiment above before any runtime default change.

Non-action note:
- This interpretation does not modify runtime config, calibration YAMLs, or production code.