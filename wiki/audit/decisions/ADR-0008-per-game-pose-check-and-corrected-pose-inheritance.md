---
title: ADR-0008 Per-Game Pose Check and Corrected-Pose Inheritance
page_type: decision
status: canonical
updated: 2026-10-10
summary: A ground's validated calibration is reused per game only through a camera-rotation pose check; a corrected pose inherits the held-out validation only when steady and under 2 m.
decision_id: ADR-0008
decision_date: 2026-10-10
decision_type: calibration
decision_status: accepted
supersedes:
superseded_by:
related_pages:
  - wiki/core/calibration.md
  - wiki/research/calibration-evolution.md
source_paths:
  - product_pipeline/src/product_pipeline/calibration_drift_gate.py
  - product_pipeline/calibration/grounds/prokick.yaml
  - product_pipeline/calibration/GROUND_REGISTRY_AND_DRIFT_GATE.md
  - product_pipeline/PRODUCT_DECISIONS.md
artifact_paths:
  - product_pipeline/calibration/calibration_prokick_marking3.yaml
  - product_pipeline/calibration/reference_frames/prokick_marking3_cam0_reference.png
  - product_pipeline/calibration/reference_frames/prokick_marking3_cam1_reference.png
---

# ADR-0008 Per-Game Pose Check and Corrected-Pose Inheritance

## Context

Cameras are fixed per ground, so a ground is calibrated once from a marker visit,
but the calibration belongs to a camera pose and the mount moves. During the
2026-10-10 Pro Kick practice both cameras turned 0.10-0.20 degrees within an hour,
which shifts positions ~0.3-0.45 m at the far touchline. Reusing the calibration
blindly is unsafe; re-laying cones before every game is impractical. Cones left on
the pitch during that practice gave independent truth for how well the camera's
motion can be measured from the background.

## Decision

Reuse a ground's validated calibration for a game only through the per-game pose
check (`calibration_drift_gate`): match each camera against the ground's
empty-pitch reference in windows across the game and fit a pure camera rotation.
A window is `unchanged` (covered-area shift p90 <= 0.25 m), `corrected`, or
`not_verified` (fewer than 150 inliers, inlier ratio under 0.5, median fit over
1.0 px, or matches covering under 10% of the image).

A corrected pose keeps the reference's held-out validation
(`corrected_pose_inheritance/1.0.0`) only when every window passes the rotation
fit, the pose is steady within the game (spread p90 <= 0.25 m) and the correction
is under 2 m (p90). Otherwise the game calibration is written with held-out
validation unavailable. Approved by adityanair174 on 2026-10-10.

## Consequences

- the rotation fit predicted the cones' 1-2.3 px creep to 0.32 px (cam0) and
  0.35 px (cam1) mean error, about three times better than a free homography,
  which also failed a coverage rule on the right camera despite 800+ inliers
- most fixed-mount games can publish metres-based metrics without new markers
- inheritance is explicit and auditable under `held_out_validation.pose_inheritance`
- the daylight reference does not yet cover night games; one pose per game, no
  mid-game switching; not yet wired into the launcher

## Review Triggers

- reopen if a corrected game is later contradicted by independent check points
  (cones or taped painted markings) by more than the 1.0 m accuracy policy
- reopen if within-game creep regularly exceeds the 0.25 m steadiness bound,
  which would call for per-window calibrations
- revisit the 2 m cap once larger re-aims have been validated against markers

## Read Next

- [[wiki/audit/decision-register]]
- [[wiki/audit/product-change-log]]
- [[wiki/core/calibration]]
