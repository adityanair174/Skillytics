---
type: decision
title: Fixed-Mount Deployment Architecture And Per-Game Drift Gate
slug: brain/decisions/dec-2026-06-20-fixed-mount-architecture
tags:
- skillytics
- brain
- decision
- product
- architecture
- calibration
- proposed
decision_id: DEC-2026-06-20-FIXED-MOUNT-ARCH
decision_type: product
decision_status: proposed
updated: 2026-06-20
summary: Cameras are permanently mounted per ground, so calibration is a once-per-ground manual-click setup whose output is stored in a ground registry and reused every game, guarded by a per-game drift gate that reuses, auto-corrects, or flags-for-re-click. The drift gate, ground registry, cloud ingest, GPU throughput, and stats delivery are not yet built.
source_paths:
- product_pipeline/src/product_pipeline/onboard_game.py
- product_pipeline/src/product_pipeline/calibration_from_clicks.py
- product_pipeline/src/product_pipeline/projection_audit.py
- product_pipeline/src/product_pipeline/run_game.py
- brain/assets/fixed-mount-architecture.svg
---

# Fixed-Mount Deployment Architecture And Per-Game Drift Gate

## Diagram

![Fixed-mount deployment architecture](../assets/fixed-mount-architecture.svg)

Green = built and validated today. Amber = still to build.

## Context

The product deploys cameras as a **fixed, permanent mount per ground**, not a fresh setup per game. The operator knows the real-world dimensions of every ground in advance. This reframes calibration from a per-game chore into a once-per-ground setup, and it forces the question of how to stay correct when the mount drifts.

The constraint that drives the whole design is **vibration**: a fixed mount still moves a little over time. This is not a footnote — it is the same failure that broke game4. A small camera rotation between captures pushed the far touchline 15-20 m off in the minimap, because the far half of the pitch is seen at a grazing angle, so a 1-2 px shift at the top of the frame becomes many meters of depth error. See [[dec-2026-06-13-checkerboard-intrinsics]] and the calibration history rollup for the underlying geometry.

## What We Decided

1. **Calibration is per-camera-pose, not per-ground.** A calibration file encodes the exact camera pose. Three layers are separated: ground dimensions (per ground, known in advance), camera intrinsics (per physical lens, the checkerboard fisheye file), and the homography from clicks (per pose).
2. **Calibrate once per ground via manual clicks.** The validated point+line click workflow ([[adr-0005]], `onboard_game.py`) is run once at install time. The result is stored in a **ground registry** keyed by ground: `{dimensions, saved calibration}`.
3. **Reuse the stored calibration every game** — selecting a ground auto-fetches its dimensions and calibration. No per-game clicking in the normal case.
4. **Guard every game with a drift gate.** Because the mount can vibrate, the stored calibration is never trusted blindly. At the start of each game the gate compares the live frame against the stored calibration frame and takes one of three branches:
   - within tolerance -> **reuse** the stored calibration;
   - small drift -> **auto-correct** by registering the live frame against the stored frame (the static field/goals are the calibration target) and composing the correction, then re-auditing before trusting it;
   - large drift (camera knocked) -> **flag for re-click**, routing back to the registry rather than shipping confident-but-wrong stats.
5. **The vision core is reused unchanged.** Detector + tracker + minimap projection ([[architecture-and-finalized-approach]]) run exactly as today once a calibration clears the gate.

## What Is Built vs To Build

- **Built and validated (green):** the manual-click calibration (`onboard_game.py`, `calibration_from_clicks.py`), validated end-to-end on game4 and QF-1; the camera capture; detector + tracker; minimap projection.
- **To build (amber):** the ground registry (dimensions + saved calibration per ground); the per-game drift gate; cloud ingest/upload over ground wifi; GPU throughput; stats delivery to the app.

## Why This Direction Won

- It matches the real deployment (fixed mounts) and removes per-game manual clicking, which would not scale.
- It keeps the proven vision pipeline untouched — the new work is a calibration-lifecycle wrapper, not a pipeline rewrite, consistent with the thin-wrapper philosophy of [[adr-0002]].
- It makes drift an explicit, gated decision instead of a silent corruption of downstream metrics, consistent with the promotion-gate philosophy of [[dec-2026-06-14-minimap-review-output]].

## What We Rejected Or Deferred

- **Treating calibration as a static per-ground asset you simply fetch.** Rejected: it ignores pose drift and would silently produce wrong stats after any vibration.
- **Re-clicking every game.** Rejected for the fixed-mount case: unnecessary manual labor when the camera usually has not moved.
- **Trusting a stored calibration with no per-game check.** Rejected: the game4 evidence shows small drift is catastrophic for the far band.
- **Building the drift gate now.** Deferred: still concept-stage. The audit machinery (`projection_audit.py`, `calibration_audit.py`) can measure reprojection error, but the automatic frame-to-frame registration and the reuse/auto-correct/flag thresholds are not designed or built. There is no automatic field-line detection in the pipeline today; game4 lines were traced by hand.

## Open Risk And Key Unknowns

The drift gate is the only genuinely new and load-bearing engineering here; everything else amber is known-pattern plumbing. Open questions before it can be built:

- what drift magnitude counts as "fine" (threshold, in meters of reprojection error);
- whether frame-to-frame registration auto-correct is reliable, or whether it masks real degradation;
- how the gate fails *before* shipping a bad minimap, not after.

Separately, the vision core runs at ~1 fps on CPU today; "cloud processing" of a 90-minute match is not real until inference is on GPU. See [[pipeline-local-run-2026-06]].

## Evidence And Anchors

- [Architecture diagram](../assets/fixed-mount-architecture.svg)
- [Onboard CLI](../../product_pipeline/src/product_pipeline/onboard_game.py)
- [Click-to-calibration solver](../../product_pipeline/src/product_pipeline/calibration_from_clicks.py)
- [Projection audit (drift-measurement building block)](../../product_pipeline/src/product_pipeline/projection_audit.py)
- [Runtime engine](../../product_pipeline/src/product_pipeline/run_game.py)
- [Checkerboard intrinsics decision](DEC-2026-06-13-checkerboard-intrinsics-and-touchline-capture-gap.md)
- [Seeded guidance calibration workflow](ADR-0005-seeded-guidance-calibration-workflow.md)
- [Thin backend wrapper](ADR-0002-thin-s3-api-sqs-worker-backend.md)

## Review Triggers

- promote to `accepted` once the drift gate is designed (thresholds + auto-correct approach validated on a real drifted capture).
- revisit if any ground uses a non-fixed or relocatable camera, which would invalidate the once-per-ground reuse assumption.
- revisit if the ground registry data model is implemented, so its schema is recorded here.
- update if cloud ingest or GPU inference materially changes the run boundary.
