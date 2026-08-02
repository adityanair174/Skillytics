# Calibration Current Status

Last updated: 2026-05-16

> **Historical operational decision — superseded for accuracy/readiness
> semantics.** This page still explains why the launcher kept the 8-point
> operational default in May 2026. Its point-fit, marker, and runtime-support
> results are candidate-selection evidence, not accepted held-out truth. Use
> the current
> [Calibration Quality Evidence Contract](README.md#calibration-quality-evidence-contract)
> for `validated`, readiness, and publication decisions. The 8-point default
> remains operationally wired, but it is not held-out validated.

## 1) Executive summary

Current decision: keep runtime default on `calibration_undistorted_8pt.yaml`.

Why:
- We now have three validation layers (point-fit, known-frame marker audit, runtime smoke).
- Evidence is mixed by layer and coordinate space.
- The most relevant runtime smoke signal currently favors 8pt for projection support and trusted rendering.
- 10pt should not be promoted to runtime default yet.

Practical stance:
- 10pt remains useful as a raw-space marker-audit reference.
- Promotion decisions must be based on real/model-mode runtime evidence, not marker audit alone.

## 2) Historical evidence table (May 2026; not accuracy validation)

| Validation layer | 8pt result | 10pt result | Immediate read |
|---|---:|---:|---|
| Point-fit validation (left mean error) | 0.271 m | 0.178 m | 10pt better on left |
| Point-fit validation (right mean error) | 0.138 m | 0.240 m | 8pt better on right |
| Known-frame marker audit | poor (even with transformed click payload) | strong in raw-space audit | 10pt stronger in that audit setup |
| Runtime smoke exact projection support | 50.78% | 30.67% | 8pt better in current smoke runtime |
| Runtime smoke trusted render fraction | 0.5078 | 0.3067 | 8pt better in current smoke runtime |

## 3) What each validation layer means

Point-fit validation:
- Measures homography fit quality against selected correspondence points.
- Useful for internal geometric consistency.
- Not sufficient on its own for runtime promotion, because it does not fully capture downstream projection behavior under runtime conditions.

Known-frame marker audit:
- Measures projection behavior against known marker locations on a selected frame/setup.
- Strong for sanity-checking coordinate-space behavior and directional bias.
- Must be interpreted in the correct projection mode/space; raw-space and undistorted-runtime-space are not interchangeable.

Runtime smoke comparison:
- Measures end-to-end pipeline behavior on the same clip and field spec.
- Most relevant operational signal for today’s runtime decision.
- Current smoke run indicates materially better support/coverage with 8pt.

## 4) Why 10pt should not be promoted yet

- Runtime smoke evidence is currently worse for 10pt on key operational metrics:
  - exact projection support: 30.67% (vs 50.78% for 8pt)
  - trusted render fraction: 0.3067 (vs 0.5078 for 8pt)
- Point-fit and marker-audit strengths for 10pt are not enough to override weaker runtime smoke behavior.
- Promotion without real/model-mode runtime validation would be premature.

## 5) Why 8pt remains runtime default today

- Current runtime-oriented evidence favors 8pt in this environment.
- 8pt produces higher exact support and higher trusted render fraction in side-by-side smoke runs on the same clip.
- Until model-mode runtime testing confirms otherwise, 8pt is the safer operational baseline.

## 6) Remaining risks

- Smoke comparison used fast/mock-style runtime settings; results are directional, not final promotion-grade proof.
- Marker audit outcomes depend on frame representativeness and coordinate-space compatibility.
- Mixed signals across layers indicate possible sensitivity to scene region, camera geometry, and calibration-space assumptions.

## 7) Next validation step

Run a short real/model-mode runtime comparison using the same clip pair and same field spec for both calibrations:
- Calibrations:
  - `product_pipeline/calibration/calibration_undistorted_8pt.yaml`
  - `product_pipeline/calibration/calibration_points.yaml`
- Keep all non-calibration runtime settings identical.
- Collect and compare at minimum:
  - projection support (exact/degraded/unsupported)
  - trusted render fraction
  - projection risk flags
  - minimap overlay/debug outputs

Use that model-mode result as the next promotion gate.

## 8) Operator instruction (use today)

Use `product_pipeline/calibration/calibration_undistorted_8pt.yaml` for runtime operations today.

Do not promote `product_pipeline/calibration/calibration_points.yaml` to runtime default yet.
