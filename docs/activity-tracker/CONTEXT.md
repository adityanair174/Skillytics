# Activity Tracker Context

## Current Objective
Prepare and implement milestone 1 as a narrow vertical slice for a mobile-first Activity Tracker in `apps/activity-tracker`.

## Milestone 1 Goal
Prove one satisfying end-to-end local mission loop:
- onboarding
- mission assignment
- 3-drill completion flow
- XP/rewards/attribute updates
- progress/card feedback

## Frozen Milestone 1 Decisions
- Required onboarding fields: `name`, `position`, `dominantFoot`, `trainingGoal`, `skillLevel`
- Mission: exactly 3 drills based on `trainingGoal`
- XP: fixed XP per completed drill; session XP is sum of completed drills
- Levels: `0, 100, 250, 450, 700, 1000 XP`, then `+350 XP` per level
- Attributes: drill-defined gains, cap at `99`
- Starting attributes: Beginner `45`, Intermediate `60`, Competitive `70`
- Streak: increments only when at least one session is completed on a new calendar day
- Rewards: issued per completed drill
- Persistence: local only; no backend/auth
- Share card: visual completion card only; screenshot-friendly; no native share
- Audience: amateur ballers age 16–35 for V1

## In Scope
- Product docs for milestone 1
- App boundary: `apps/activity-tracker`
- Local-only state and persistence
- Onboarding, mission flow, completion, footballer card/progress

## Out of Scope
- `product_pipeline`
- `multi-cam-tracker`
- `metric_conversion`
- tracking/calibration systems
- backend/auth
- AI/camera tracking
- coach/parent workflows

## Key Docs
- `docs/activity-tracker/product-doctrine.md`
- `docs/activity-tracker/milestone-1-implementation-brief.md`
- `docs/activity-tracker/decision-log.md`
- `docs/activity-tracker/mvp-scope.md`
- `docs/activity-tracker/product-brief.md`
