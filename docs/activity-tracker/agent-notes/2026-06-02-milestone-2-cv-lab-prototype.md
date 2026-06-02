# Milestone 2 CV Lab prototype notes

Date: 2026-06-02
Branch: activity-tracker-foundation
Scope: `apps/activity-tracker` + `docs/activity-tracker/agent-notes/` only

## What was implemented
- Added an isolated CV Lab entry point from the Activity Tracker home screen.
- Added a web-only `CvLabScreen` for one drill: lateral shuffle between two virtual cones.
- Implemented browser camera startup with `getUserMedia`.
- Added a live overlay canvas with:
  - left and right cone zones
  - center guide lane
  - basic pose skeleton and landmarks when available
- Used MediaPipe Pose loaded from CDN at runtime to avoid Metro bundle issues.
- Derived simple movement signals from shoulders/hips/ankles.
- Added zone-based shuffle rep counting with dwell + cooldown rules to reduce jitter.
- Added live feedback for pose quality, current zone, confidence, stance width, and last shuffle direction.
- Kept the CV Lab separate from normal mission/drill completion logic.

## Counting rule
- A rep is counted when the athlete reaches the opposite side zone with stable pose quality after previously locking into the other side zone.
- Center and transition zones are guidance-only and do not count as reps.

## Validation notes
Commands run in `apps/activity-tracker` unless noted:
- `npm install`
- `npm run typecheck`
- `npm test`
- `npm run build:web` → failed under default Node `v18.19.1` because Expo/Metro expects modern Node features (`toReversed`)
- `bash -lc 'source ~/Dev/Skillytics/scripts/activity-tracker-preview-common.sh && load_node_env && cd ~/Dev/Skillytics/apps/activity-tracker && node -v && npm run build:web'` → passed under Node `v20.19.4`
- `./scripts/at-refresh` from repo root → passed, rebuilt web export, confirmed preview server on `:8088`

## Known limitations
- Pose runs only in the web build for this prototype.
- Thresholds are fixed and may need tuning for different camera distances.
- MediaPipe Pose is loaded from CDN at runtime, so internet access is required for first use.
- The VPS environment did not allow live manual camera interaction, so browser-camera behavior is validated by build/test only here.
