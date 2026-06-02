# Skillytics Activity Tracker — Milestone 2 CV Lab Brief

## Product Goal
Define a narrow CV Lab prototype inside `apps/activity-tracker` that proves camera-guided drill validation can make one training drill feel interactive, measurable, and coach-like.

Milestone 2 should answer:
"Can we use a browser camera plus lightweight pose detection to validate one drill well enough to improve product feel?"

## Why CV Is Needed
Milestone 1 proves the manual mission loop. Milestone 2 should test whether CV can:
- reduce self-report friction
- give instant movement feedback
- make drill completion feel earned
- create a stronger habit loop than timer-only flows

## First Drill Recommendation
Start with exactly one drill:
**Lateral shuffle between two virtual cones**

Why this drill first:
- simple left/right movement pattern
- no ball tracking required
- easy to explain visually
- compatible with coarse pose estimates
- good fit for zone-based rep counting

## Recommended Technical Direction
Use a **web-first prototype** only:
- browser camera (`getUserMedia`)
- MediaPipe Pose for body landmarks
- canvas/video overlay for guidance and feedback
- no backend
- no native build

This should stay a CV Lab inside the Activity Tracker app, not a full cross-app CV platform.

## Body Landmarks / Signals To Use
Prefer a small signal set only:
- left hip and right hip
- left ankle and right ankle
- optional shoulders for torso orientation sanity check

Derived signals:
- hip center X position
- ankle spread / stance width
- body presence / pose confidence
- zone entry: left zone vs right zone
- simple movement direction and rep completion

## Overlay Ideas
Keep overlays instructional, not AR-precise:
- pose skeleton
- two virtual cones marking left/right targets
- left and right movement zones
- optional ladder lane / footwork corridor
- center start zone
- confidence or quality badge

## One-Drill Acceptance Criteria
Milestone 2 is successful when:
- user can open one drill and grant camera permission in browser
- camera preview renders with pose skeleton overlay
- left/right cone zones are visible on screen
- system detects when the athlete moves from one side to the other
- system counts simple lateral shuffle reps between zones
- system shows basic confidence/quality feedback
- system can recover gracefully from low confidence or user leaving frame
- implementation remains isolated to the Activity Tracker app/docs scope

## Non-Goals
Do not build:
- ball tracking
- full AR precision
- native mobile build
- backend or cloud services
- paid features
- match analytics integration
- general CV infrastructure for the whole app
- multi-drill CV coverage

## Risks
- browser camera quality and lighting may reduce pose confidence
- MediaPipe pose may be noisy for fast footwork
- zone thresholds may need calibration across device positions
- rep counting can drift if start/reset rules are too loose
- overlays may feel inaccurate if we over-promise precision

## Implementation Phases
### Phase 1 — CV Lab Setup
- add one drill-specific CV Lab entry point in `apps/activity-tracker`
- render camera feed plus canvas overlay
- connect MediaPipe pose and confirm landmark visibility

### Phase 2 — Zone Logic
- define center, left, and right shuffle zones
- derive hip/ankle movement signals
- detect side-to-side transitions

### Phase 3 — Rep Counting + Feedback
- count one rep when user moves cleanly across both target zones
- show live state: in frame, left, right, rep counted
- surface basic confidence/quality feedback

### Phase 4 — Validation
- manually test on laptop and phone browser
- verify one-drill flow is understandable and stable
- document threshold issues before expanding scope

## Recommended Next Step
Implement only the lateral shuffle CV Lab prototype in `apps/activity-tracker`, validate one-drill usability, then decide whether broader CV investment is justified.
