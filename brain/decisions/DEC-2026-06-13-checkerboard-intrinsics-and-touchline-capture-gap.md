---
type: decision
title: Checkerboard Fisheye Intrinsics And Near-Touchline Capture Gap
slug: brain/decisions/dec-2026-06-13-checkerboard-intrinsics-and-touchline-capture-gap
tags:
- skillytics
- brain
- decision
- process
- calibration
- accepted
decision_id: DEC-2026-06-13-CHECKERBOARD-INTRINSICS
decision_type: process
decision_status: accepted
updated: 2026-06-13
summary: Adopt full-frame checkerboard-derived fisheye intrinsics as the lens foundation, and recognize the near-touchline minimap error as a cone-capture gap (no ground truth at the touchline), not a lens-model or re-click problem.
source_paths:
- product_pipeline/calibration/camera_intrinsics_checkerboard_left.json
- product_pipeline/calibration/camera_intrinsics_checkerboard_right.json
- product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json
- product_pipeline/calibration/grid_clicks_left.json
- product_pipeline/calibration/camera_intrinsics_fisheye_runtime_b.json
- scripts/process_checkerboard_calibration.py
---

# Checkerboard Fisheye Intrinsics And Near-Touchline Capture Gap

## Context

The minimap stays inaccurate near the near touchline (bottom of frame). The promoted fisheye runtime intrinsics (`camera_intrinsics_fisheye_runtime_b.json`) were derived from a legacy NPZ (`multi-cam-tracker/Association/calib/*_fisheye_calib.npz`) of unstable provenance that never measured the bottom of the frame (it extrapolated there). A full-frame checkerboard calibration campaign was run 2026-06-13 to obtain a trustworthy lens model, then validated against the field cone grid.

## What We Decided

1. Adopt **full-frame checkerboard fisheye intrinsics** as the lens foundation: `camera_intrinsics_checkerboard_{left,right}.json`, packaged for runtime as `camera_intrinsics_fisheye_checkerboard_runtime.json` (balance 0.0). RMS **0.558 px (left) / 0.668 px (right)**, well-conditioned, near-identical distortion vectors across both cameras, full-frame coverage including the bottom 20%.
2. Recognize the residual near-touchline minimap error as a **cone-capture gap**, not a lens or re-click problem. The fix is a new field capture with cones densely placed along the near touchline, then color auto-detect + homography re-solve in the new undistort space.

## Why This Won

- Checkerboard calibration is auto-detected (no manual click/label error) and multi-view. The campaign deliberately covered the bottom 20% of the frame (the broken region) after several capture iterations; that bottom coverage was the hard-won part.
- Head-to-head on clean field rows (W=0/5/10) the new checkerboard intrinsics and the legacy runtime fisheye are **comparable** — proving the lens was never the bottleneck. Both blow up at W>=15.
- Diagnosing the W=20 cone row showed the raw clicks are not even a line (`u` jumps 1727 -> 54 mid-row): scrambled near-band clicks, the historical lower-band failure (C10/C14 structural failures, RANSAC outlier rejection).
- The original cone capture is sparse at the near touchline; the recent "Markings-2" capture (2026-06-04) has **no cones on the field at all**. There is no ground truth at the touchline to fit — hence the capture gap.

## What We Rejected Or Deferred

- Pinhole rational model: marginally lower RMS but wild/overfit distortion coefficients that extrapolate badly into under-sampled corners. Fisheye chosen.
- Re-clicking the existing frame: cannot recover accuracy where few/no cones were physically placed at the touchline.
- Using Markings-2 for anchors: field is bare (no cones).
- Treating the intrinsics swap as sufficient: it is the correct foundation but does not move the minimap without near-touchline anchors.
- Promotion: **deferred**. The checkerboard intrinsics are a candidate; runtime profile B stays live until a re-solved homography beats the current lower-band audit (mean 0.11 m / max 0.16 m on the 10-pt subset).

## Consequences

- Next required step is a targeted field cone capture: cones at known (W,L) densely covering W>=15 to the near edge (~27.75 m) across full width, confirmed to land in the bottom of both camera frames; bright blue/yellow for color auto-detection.
- Rebuild path: color auto-detect cone centroids -> match to known grid -> undistort with checkerboard intrinsics -> solve `calibrate_field` homography -> lower-band audit -> promote candidate profile only if it beats current 0.11 m.
- The capture-coverage lesson (cover the bottom of the frame) now applies to both intrinsics (checkerboard) and the homography (field cones).

## Evidence And Anchors

- Checkerboard intrinsics: `product_pipeline/calibration/camera_intrinsics_checkerboard_{left,right}.json`
- Runtime-packaged candidate: `product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json`
- Superseded legacy-NPZ runtime fisheye: `product_pipeline/calibration/camera_intrinsics_fisheye_runtime_b.json`
- Corrupt near-band cone clicks: `product_pipeline/calibration/grid_clicks_left.json` (W=20 row non-monotonic)
- Checkerboard processor: `scripts/process_checkerboard_calibration.py`
- Related decision: [ADR-0005 Seeded Guidance Calibration Workflow](ADR-0005-seeded-guidance-calibration-workflow.md)

## Review Triggers

- After the near-touchline cone capture and homography re-solve: update this page with audit numbers and a promote/keep decision.
- If the re-solved lower-band audit fails to beat the current 0.11 m mean error, reopen the intrinsics-vs-anchors question.
- If focus or zoom on the camera rig changes, the checkerboard intrinsics must be recaptured (they are focus-specific).

## Update 2026-06-14 — New-pose homography rebuilt (no field trip)

The camera had moved since the cone capture, so old cones were unusable for the current pose and Markings-2 has no cones. Rebuilt the homography for the CURRENT pose from: 3 clicked field corners per camera + near-touchline points clicked at the mowing-stripe patch edges (known L at W=27.75) + auto-detected stripe edges, all undistorted with the checkerboard fisheye intrinsics. Stripe layout: dark patch at L=0, then 18 full 2 m patches, final 1.25 m partial patch -> edges at L = 0,2,...,36,37.25.

Result (CANDIDATE, not promoted): `calibration_newpose_{cam0,cam1}.json` (+ `newpose_*_world_points.csv` / `_clicked_points.csv`), intrinsics ref `camera_intrinsics_fisheye_checkerboard_runtime.json`. Reproj mean cam0 0.222 m / cam1 0.334 m; lower-band (W>=20) cam0 0.307 m / cam1 0.438 m (max 0.80 m on cam1's noisier touchline clicks); independent stripe L-residual ~0.5 m; bottom of frame now maps to W~28 m (was 47-58 m before depth was anchored). Top-down rectification shows stripes flattening to ~vertical even bands. Functional (~0.3-0.5 m), limited by faint-touchline click noise and edge extrapolation.

NOTE: this is the NEW pose (current/future games). The old-pose cone rebuild for existing footage remains marginal/unresolved. Promotion of the new-pose profile is pending user review (before/after).
