# Skillytics Activity Tracker — Agent Backlog

## Working Rule

All work should be small, reversible, and contained.

Do not modify:
- product_pipeline
- multi-cam-tracker
- metric_conversion
- existing calibration files
- existing tracking pipeline files

The activity tracker should live in:
- apps/activity-tracker

unless repo inspection suggests a better location.

## Phase 0 — Documentation

Status: In progress

Tasks:
- Create product brief
- Create MVP scope
- Create drill taxonomy
- Create UI direction
- Create backlog
- Create decision log
- Create product doctrine / North Star

Acceptance criteria:
- docs/activity-tracker contains usable context for Hermes
- Programmer can build without asking basic product questions

## Phase 0.5 — Operator Lock Decisions Before App Code

Owner: Operator

Goal:
Resolve the minimum product decisions that would otherwise cause churn during implementation.

Must decide:
- Minimal onboarding fields for milestone 1
- XP / level / streak formula
- Attribute gain formula
- Single fixed mission vs lightweight mission rotation
- In-memory only vs lightweight local persistence
- Whether share card is in or out for the first demo

Acceptance criteria:
- Programmer can implement without inventing progression rules
- Scope boundaries are explicit enough to reject overbuild requests

## Phase 1 — App Skeleton

Owner: Programmer

Goal:
Create the first Expo React Native TypeScript app skeleton.

Scope:
- apps/activity-tracker
- App launches
- Basic navigation
- Placeholder screens for the core mission flow

Screens:
- Home
- Drill Detail
- Active Session
- Completion
- Footballer Card
- Progress
- Drill Library
- Optional lightweight onboarding or seeded profile entry

Acceptance criteria:
- App can be installed/launched locally
- Navigation works
- No backend
- No auth
- No camera
- No existing CV pipeline files modified

## Phase 2 — Domain Model + Local State

Owner: Programmer

Goal:
Define the app's core local product logic before broad UI buildout.

Scope:
- Typed drill data
- Local player profile model
- Mission model
- XP / level / streak rules
- Attribute update rules
- Seeded local state or lightweight local persistence

Acceptance criteria:
- Drill, player, mission, and progression models are typed and easy to extend
- One seeded mission can be rendered from local data
- Completing a simulated session can update local state

## Phase 3 — Core Mission Vertical Slice

Owner: Programmer

Goal:
Deliver one satisfying end-to-end training loop.

Scope:
- Home mission card
- Drill detail page
- Timer-based active session
- Completion reward screen
- Updated footballer card / progress state

Acceptance criteria:
- User can move through one complete mission flow without dead ends
- Timer start/pause/resume/complete works
- XP, streak, and attribute updates are visible after completion
- The flow feels coherent even with mock/local data only

## Phase 4 — Drill Library + Content Coverage

Owner: Programmer

Goal:
Expand from one vertical slice into a believable drill product surface.

Scope:
- Add at least 12 drills
- Add drill categories
- Add attribute rewards
- Add drill library browsing and filtering
- Add drill detail content for all included drills

Acceptance criteria:
- User can browse drills
- User can filter or view by category
- User can open drill details
- Content breadth supports the demo without obvious repetition

## Phase 5 — Footballer Card + Progress Surface

Owner: Programmer

Goal:
Strengthen the emotional payoff and retention surface.

Scope:
- Improve footballer card presentation
- Progress screen summaries
- Strongest attribute / growth display
- Streak visibility
- Level-up feedback

Acceptance criteria:
- Footballer card clearly reflects player growth
- Progress screen makes improvement legible
- Reward loop feels stronger than a generic checklist app

## Phase 6 — Visual Polish + Optional Share Card

Owner: Programmer

Goal:
Make the demo feel memorable and presentation-ready.

Scope:
- Dark mode
- Footballer card UI polish
- XP bars
- Mission cards
- Drill cards
- Completion reward card
- Optional share-card screen if milestone 1 is already strong

Acceptance criteria:
- App looks demo-worthy
- UI feels closer to football game than generic fitness app
- Completion screen feels rewarding
- Share card, if included, is screenshot-ready and does not require social integration

## Phase 7 — Tracking Feasibility

Owner: Researcher + Programmer

Goal:
Evaluate whether camera/sensor tracking should enter v2.

Scope:
- Research MediaPipe, ML Kit, and phone sensors
- Prototype one simple drill only if feasible
- Document limitations

Acceptance criteria:
- One technical note created
- One small prototype if feasible
- No broad AI tracking implementation yet

## Immediate Next Task

Operator should convert the locked product decisions into an execution-ready implementation brief for the programmer before app code starts.
