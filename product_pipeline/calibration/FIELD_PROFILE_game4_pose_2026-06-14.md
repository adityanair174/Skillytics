# Field calibration — home ground, game4 camera pose (2026-06-14)

Validated two-camera calibration for the home ground, solved from **game4 frame 236**.

## Files
- `field_profile_game4_pose_2026-06-14.json` — consolidated profile (both homographies + field model + provenance + validation).
- `calibration_game4_cam0.json` / `calibration_game4_cam1.json` — per-camera homographies (image → field metres).
- `camera_intrinsics_fisheye_checkerboard_runtime.json` — fisheye intrinsics (lens; pose-independent).
- `game4_frame236_clicks.json` — the source manual clicks.
- `scripts/solve_game4_calibration.py` — the solver (point + line DLT, fisheye-undistort).

## Accuracy
- cam0 (left): full-point mean **0.22 m**, max 0.43 m.
- cam1 (right): full-point mean **0.17 m**, max 0.30 m (depth pinned by the right-goal posts at W=12.125 / 15.625).
- Cross-camera: fused projections of the same players coincide.

## What is reusable vs pose-specific  ⚠️ READ THIS
| Part | Reusable for any video on this ground? | Survives the camera moving? |
|---|---|---|
| Intrinsics (fisheye K/D) | Yes — it's the lens | No (only changes with lens/zoom swap) |
| Field model (37.25×27.75, midline 18.625, goal) | Yes — the pitch is fixed | No |
| **Homography (cam0, cam1)** | Yes — **only while the camera is not moved** | **No — this is the fragile part** |

A homography encodes the exact camera pose. A few degrees of tilt → metres of error at the far end
(proven: the earlier markings-clip calibration was off 15–20 m on game4 purely from a pose difference).

**Bottom line:** cameras bolted down & untouched → this profile is the ground's calibration for every
video. A camera bumped/re-aimed → re-solve that camera (below).

## Field model (world coords: X=L 0–37.25, Y=W 0–27.75)
- Far touchline W=0, near touchline W=27.75, midline (halfway line) L=18.625.
- Right-end goal: on the L=37.25 line, centred (W=13.875), 3.5 m post-to-post → posts at W=12.125 and 15.625.

## How to re-calibrate after a camera move (~10 min)
1. Pull a clear frame from the new footage (per camera).
2. Open `output/game4_manual_calibration_frames/game4_field_click_tool.html` (serve the folder over http so images load).
3. Click full points + line traces you can see: far touchline, midline, the goal-post bases, any corner.
   The world coords above don't change — only the pixels do.
4. Re-run `scripts/solve_game4_calibration.py` (point it at the new clicks) and check the residuals + minimap.

## Status
VALIDATED standalone. **Not yet promoted** into the runtime pipeline (`configs/pipeline.default.yaml`
loads calibration in a different format) — promotion is the next step to make the official game outputs
use this calibration.
