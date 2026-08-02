# Product Decisions (Locked)

These decisions are intentionally explicit and should be treated as default product behavior unless changed by a new written decision.

## Core Pipeline

1. Canonical path is two-camera batch (`left` + `right`) with no stitching.
2. Detection/tracking stack is RF-DETR + ByteTrack per camera.
3. Global identity is cross-camera association in shared metric field space.
   Geometry remains the default mode. When ReID is explicitly selected, the
   validated recipe is OSNet de-crossing at `0.20` with guarded handoff overlap
   refinement enabled.
4. Player distance is computed in meters on field-plane coordinates.
5. Output contract is JSON + CSV + overlay MP4 (+ field positions timeline).
6. Team identification is seeded and match-local when a seed JSON is supplied; no-seed runs skip team ID instead of silently falling back to unsupervised clustering.

## Distance and Mapping

1. Distances are for `person` class only.
2. Same-frame dual-camera points use confidence-weighted fusion.
3. Gap interpolation is allowed up to 45 aligned frames.
4. Gaps longer than 45 frames split trajectory segments.
5. Jitter suppression and speed clamp are applied before accumulation.
6. The `0.5m` reprojection-RMSE hard fail is a solve/in-sample consistency
   guard. Passing it does **not** validate calibration accuracy; bridged
   correspondences can pass with a near-zero residual by construction.
7. Projection-derived product metrics become publishable only after independent
   held-out evidence earns `held_out_validated` under the versioned project
   policy. See the
   [Calibration Quality Evidence Contract](calibration/README.md#calibration-quality-evidence-contract).

## Deployment Path

1. Upload path is UI -> S3.
2. Trigger path is API -> SQS message.
3. Processing path is EC2 worker polling SQS and running canonical `run_game`.
4. Outputs are uploaded to S3 with job status JSON for lifecycle tracking.
5. Thin FastAPI backend provides pre-signed uploads, job create, and job status.

## Scope Exclusions

1. Stitching pipeline is out of scope.
2. Real-time streaming path is out of scope for canonical delivery.
3. API auth/multi-tenant hardening is out of scope in the current thin backend.
