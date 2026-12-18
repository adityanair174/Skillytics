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
7. Practice sessions (`--session-type practice`, no sides) decide players by
   presence on the pitch and movement instead of Team A / Team B, publish
   individual metrics and touches without team labels, and mark possession and
   passing not applicable. Their readiness skips the presence and longest-gap
   continuity gates (people step off and come back; teleport and calibration
   gates still apply), and the 80% exact-projection publish gate is graded on
   the confirmed players' positions only. Match semantics are unchanged.
   Approved by adityanair174, 2026-10-10 and 2026-10-11.
8. Ball tracking uses the phase2i weights with the
   `ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json`
   config: an object that stays still for 30 s is never the ball (and what was
   reported on it earlier is dropped), and broad searches ignore everything more
   than 3 m outside the pitch, from the game's calibration. A ball resting
   untouched for 30 s or more is not shown while it rests. Approved by
   adityanair174, 2026-10-12. See
   [the promotion record](BALL_TRACKER_STATIC_SPOTS_PITCH_FILTER_2026_10_12.md).
   On the pilot grounds (`prokick`, `prokick-qf`) the slices track the ball with
   ball tracker V3 (`--ball-tracker v3`), with the same config. A camera stuck
   on a spare ball is still retried with V2's still-lock rule. This was the
   owner's decision of 2026-12-18, taken against V3's failed gates (R1, R3,
   and team touches -23.4% on QF-2's labelled window). `run_game` defaults to
   V2 everywhere else. See
   [ADR-0012](../wiki/audit/decisions/ADR-0012-ball-tracker-v3-on-the-pilot-grounds.md).
9. In a match, touches come from ball contact kept by the touch classifier
   (`configs/touch_classifier.v1.json`): a velocity change of the ball next to a
   team player. Each touch holds the ball for its team until the next, at most
   10 s. Team possession is shown as a directional estimate only while every
   labelled window is within 10 points of the true split. Four were; a fifth
   (QF-2 00:00-05:00, 2026-11-02) was 16.3 off, so the share is withheld.
   Instead the report says who had more of the ball (even within 5 points
   of 50%), right on all five windows; approved 2026-11-02, to be tested
   on the next labelled window. No touch counts while play is stopped (team
   median speed over ±8 s under 0.7 m/s), approved 2026-11-02. A touch while
   the ball is dead (the dead-ball filter, `configs/dead_ball_filter.v1.json`)
   still holds the ball for possession but is not counted as a touch, pass or
   tackle, approved 2026-11-28. Each team's touch count is shown as an
   estimate (directional), opened 2026-11-28 by adityanair174 on the QF-1 and
   QF-2 windows ("Open it now"); two labelled windows of a pilot-rig match
   re-check it, and it is withheld again if either team is outside 20%.
   Touches and passing stay withheld until their own labelled checks pass.
   A pass goes to a teammate; to the other team after the ball moved at least
   3 m it was intercepted; a change of team where the ball barely moved is a
   tackle, not a failed pass; a pass before the other team's restart went out
   of play (approved 2026-11-02). Practice sessions keep the proximity rule. Approved by adityanair174,
   2026-11-01. See ADR-0011 and
   [the benchmark playbook](../docs/agent-playbooks/ball-events-benchmark-v1.md).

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
8. A ground's validated calibration is reused for a game only through the
   per-game pose check (`calibration_drift_gate`). A camera that turned is
   corrected from the measured rotation and keeps the reference's held-out
   validation only when every window passes the rotation fit (>=150 inliers,
   median <=1.0 px), the pose is steady within the game (spread p90 <= 0.25 m)
   and the correction is under 2 m (p90). Otherwise metres-based metrics stay
   withheld until re-validated. Approved by adityanair174, 2026-10-10. See
   [Ground registry and drift gate](calibration/GROUND_REGISTRY_AND_DRIFT_GATE.md).
9. Projection-support percentages exclude detections more than 3 m outside the
   pitch (people on a neighbouring ground); they are reported separately as
   `off_pitch_excluded_count`.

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
