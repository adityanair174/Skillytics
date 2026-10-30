---
title: Calibration Evolution
page_type: research
status: mixed
updated: 2026-09-22
summary: How the repo moved from loose manual calibration toward seeded guidance and validation.
source_paths:
  - product_pipeline/calibration/README.md
  - product_pipeline/calibration/CALIBRATION_POSE_RECOVERY_EXPERIMENT.md
  - product_pipeline/src/product_pipeline/calibration_guidance.py
  - product_pipeline/web/calibration_tool/index.html
  - product_pipeline/tests/test_calibration_guidance.py
artifact_paths:
  - product_pipeline/calibration/calibration_undistorted_8pt.yaml
  - product_pipeline/calibration/calibration_points_5pt_backup.yaml
  - product_pipeline/calibration/calibration_points_16pt.yaml
  - product_pipeline/calibration/calibration_points.yaml
  - product_pipeline/calibration/calibration_guidance.json
  - product_pipeline/calibration/existing_clicks.json
  - product_pipeline/calibration/qf_era_session_mapping.json
  - product_pipeline/calibration/qf_era_hypothesis_candidates/calibration_h2_swapped_sensor_identity_cam0.json
  - product_pipeline/calibration/qf_era_hypothesis_candidates/calibration_h2_swapped_sensor_identity_cam1.json
---

# Calibration Evolution

## What This Page Answers

This page answers what the repo learned about calibration quality, why the workflow changed, and what the current “good calibration” philosophy really is.

## Current Truth

The repo now treats calibration as a guided reliability problem, not just a click-capture problem. The browser tool still records human clicks, but the workflow around it has changed substantially.

## Earlier Pattern

Earlier calibration behavior leaned toward:

- collect more points
- spread points across the field
- trust coverage as a proxy for quality

That sounds reasonable, but in practice it struggled with:

- cone identity ambiguity
- far-field visibility limits
- warped perspective near edges
- higher risk of clicking the wrong correspondence while still producing a formally solvable homography

## Turning Point

The workspace now preserves the turning point in artifacts:

- `calibration_points_5pt_backup.yaml`: small but trusted seed
- `calibration_points_16pt.yaml`: bigger but noisy set
- `calibration_guidance.json`: projected guide data from the trusted seed

This combination captures the repo’s lesson clearly: bigger point sets are not inherently better.

## Current Workflow

The current workflow adds two key ideas:

### Seed first

Start from trusted clicks and a seed homography.

### Guide and validate

Use the seed to project recommended cones into both images, then validate new clicks against prediction distance and provisional solve quality.

This changed the browser tool from a generic point collector into a guided calibration assistant.

## Current Workspace Result

The active calibration in this workspace is now the undistorted 8-point path. It matters because it kept the guidance-first philosophy, improved the right-camera solve materially, and expanded usable field-map coverage compared with the older 10-point baseline.

## Practical Calibration Philosophy Now

The repo’s current calibration philosophy is:

- trust seed quality over point count
- add only the next cones the geometry actually supports
- reject suspicious clicks explicitly
- keep negative examples around so the lesson is visible

## QF-era remount hypothesis experiment

The isolated pose-recovery experiment tested whether a trusted cone/marking
frame can be reused after a camera remount. The research runner matches static
features in a shared fisheye-undistorted space, estimates
`current image -> reference image`, and composes that transform with the
trusted field homography. Its registration gate is spatially distributed and
fail-closed; passing feature counts alone is not treated as proof of camera
identity.

The QF-era recordings have a bounded H2 provenance candidate: capture `cam0`
uses the `cam1` intrinsic profile and capture `cam1` uses `cam0`. On QF1 this
improves leave-one-out full-point mean error from `0.530m` to `0.280m` for
cam0 and from `0.701m` to `0.635m` for cam1. This remains historical evidence,
not a production default: cam0 has no solvable four-point folds, cam1 H2 has a
worse maximum LOO error, and the candidate files do not replace shipped
calibrations.

Same-mount controls across Game2, later QF1 frames, and QF2 accepted all
tested frames and remained below their candidate calibration noise floors under
both H1 and H2. Game4 confirmed that cross-camera plane homographies can pass
the feature gate while being the wrong identity; those directions are judged
against target-camera clicks, while identity/no-drift field-grid metrics are
only computed when reference and target share one image domain.

The complete evidence and reproduction command live in
[the pose-recovery experiment report](../../product_pipeline/calibration/CALIBRATION_POSE_RECOVERY_EXPERIMENT.md).
The explicit date-bounded mapping is in
[qf_era_session_mapping.json](../../product_pipeline/calibration/qf_era_session_mapping.json).

## Read Next

- [[calibration]]
- [[experiment-history]]
- [[current-state]]
