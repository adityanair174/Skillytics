# Calibration Baseline Decision (No Runtime Change Yet)

Date: 2026-05-15
Scope: clarify baseline ambiguity between `calibration_undistorted_8pt.yaml` and `calibration_points.yaml` without changing runtime behavior.

> **Historical operational decision — superseded for accuracy/readiness
> semantics.** This page remains the record of why the launcher did not switch
> calibration files in May 2026. Its A/B criteria screen candidates; they do
> not earn `held_out_validated`. Use the current
> [Calibration Quality Evidence Contract](README.md#calibration-quality-evidence-contract)
> for readiness and publication. The operational 8-point default is retained
> without claiming held-out accuracy.

## 1) What calibration files currently exist

Primary checked-in calibration point sets in `product_pipeline/calibration/`:

- `calibration_undistorted_8pt.yaml`
  - 8 correspondences per camera
  - marker-style IDs (`M_y.._x..`)
- `calibration_points.yaml`
  - 10 correspondences per camera
  - cone IDs (`C01..C09`, `C15`)
- `calibration_points_5pt_backup.yaml`
  - 5-point historical backup/seed baseline
- `calibration_points_16pt.yaml`
  - 16-point set documented as degraded (not runtime-safe)

Other YAMLs in this folder include field/layout templates, audit payloads, and generated candidates (for example in `generated_lower_anchor_guides/`), but those are not currently documented as runtime defaults.

## 2) Which one is currently used by runtime default

Current runtime default is:

- `product_pipeline/configs/launch.default.yaml`
  - `calibration_points: product_pipeline/calibration/calibration_undistorted_8pt.yaml`

This is the effective launcher default used by canonical local runs unless overridden.

## 3) What each file appears to represent

- `calibration_undistorted_8pt.yaml`
  - Appears to be the active runtime calibration for the current integrated pipeline path.
  - `product_pipeline/README.md` Calibration Notes explicitly says to use this as “current best runtime calibration”.
  - `product_pipeline/calibration/README.md` includes explicit undistorted-audit instructions for this file in `undistorted_runtime_space`, indicating this file is tied to a specific coordinate-space contract.

- `calibration_points.yaml`
  - Appears to be the older raw-space 10-point working baseline used for comparison, forensics, and rebuild workflows.
  - `product_pipeline/calibration/README.md` “Current Baseline” section still names this as current working baseline and reports strong RMSE figures.
  - Multiple calibration tools default/reference this filename (forensics/rebuild defaults), so it remains a major reference baseline.

- `calibration_points_5pt_backup.yaml`
  - Historical seed/backup used in guided expansion workflows.

- `calibration_points_16pt.yaml`
  - Explicitly documented as degraded and rejected for runtime use.

## 4) Risks of changing the runtime default immediately

1. Coordinate-space mismatch risk
   - The docs explicitly distinguish `raw_image_space` vs `undistorted_runtime_space` and state they are not directly comparable.
   - Changing default baseline without synchronized audit mode can produce plausible but wrong minimap projections.

2. Run-to-run comparability break
   - Existing smoke/integration expectations and operator habits currently align to launch default (`calibration_undistorted_8pt.yaml`).
   - Immediate switch would mix evidence across different baseline families.

3. Hidden downstream behavior differences
   - Projection support/trust fields, lower-band behavior, and global association stability can shift when baseline changes even if detector/tracker code is unchanged.

4. Operator confusion is already present
   - `product_pipeline/README.md` and `product_pipeline/calibration/README.md` currently point to different “baseline” narratives.
   - Changing default before formal decision evidence may amplify confusion.

## 5) What evidence is needed before promoting a different baseline

Require side-by-side evidence on the same clips, same camera geometry, same runtime settings:

1. Projection truth audit in matched coordinate space
   - For each candidate baseline, run `projection_audit` in the correct mode:
     - `calibration_undistorted_8pt.yaml` -> `undistorted_runtime_space` (+ intrinsics)
     - `calibration_points.yaml` -> raw-space audit path

2. Lower-band marker evidence
   - Include lower-band anchors (`C10-C14`, `C16`) or equivalent truth-pack coverage sufficient to evaluate one-sided drift and signed bias.

3. Calibration debug visual proof
   - Reprojection debug images + field probe artifacts for both candidates on identical frames.

4. End-to-end pipeline comparison
   - Short canonical runs comparing projection support/trust stats and field-map plausibility (same inputs, only calibration file changed).

5. Stability checks
   - Confirm no regressions in support-region error distribution and no new edge-saturation/pathological outliers.

## 6) Historical candidate-screening criteria (not the publication gate)

These checks were written to choose a stronger operational candidate across
audit + runtime comparisons. They do not validate predictive accuracy or
authorize publishing projection-derived metrics.

Minimum gate (derived from calibration README promotion guidance):

- supported-region median error <= 0.75 m
- supported-region p90 error <= 1.5 m
- absolute signed x-bias <= 0.5 m
- edge-saturated audit markers <= 2%
- lower-band markers present and no one-sided drift
- runtime image sizes exactly match calibration image sizes

And additionally:

- wins on at least two representative clips (not just one)
- no degradation in field-map trust/support behavior in canonical run outputs
- clear visual overlay evidence stored with the comparison

## 7) Recommended next validation experiment

Run a controlled A/B calibration baseline validation (no code/config default changes):

A) Baseline A: `product_pipeline/calibration/calibration_undistorted_8pt.yaml`
B) Baseline B: `product_pipeline/calibration/calibration_points.yaml`

Protocol:

1. Use one fixed frame pair (or short clip segment) from the active venue/camera setup.
2. Run `calibration_debug` for A and B with identical frame index and outputs.
3. Run `projection_audit` for A and B, each in its correct coordinate-space mode.
4. Run a short canonical `run_game` smoke for A and B with identical settings except `--calibration-points`.
5. Compare:
   - projection audit metrics (median/p90/bias/edge saturation)
   - lower-band marker behavior
   - run manifest projection/support/trust fields
   - field-map overlay plausibility
6. Archive results into one comparison folder and decide promotion only if criteria in section 6 pass.

## 8) Clear operator guidance: which file to use today

Use this today for canonical runtime unless you are running a controlled experiment:

- `product_pipeline/calibration/calibration_undistorted_8pt.yaml`

Why:

- It is the current launcher default in `product_pipeline/configs/launch.default.yaml`.
- It is aligned with current runtime documentation in `product_pipeline/README.md`.
- This guidance selects a coordinate-space/runtime profile only; it does not
  assert `held_out_validated`.

Use `product_pipeline/calibration/calibration_points.yaml` as comparison/reference baseline for calibration QA, forensics, and promotion experiments.

---

Decision status: the no-runtime-change decision remains in effect. The
accuracy/readiness interpretation of its evidence is superseded by the current
held-out evidence contract.
