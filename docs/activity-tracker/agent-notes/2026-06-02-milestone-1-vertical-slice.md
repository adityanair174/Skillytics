# Milestone 1 vertical slice implementation notes

Date: 2026-06-02
Branch: activity-tracker-foundation
Scope: `apps/activity-tracker` only

## What was implemented
- Created a new Expo + React Native + TypeScript prototype app under `apps/activity-tracker`
- Added local onboarding with required fields only:
  - `name`
  - `position`
  - `dominantFoot`
  - `trainingGoal`
  - `skillLevel`
- Added fixed mission templates keyed by `trainingGoal`
- Seeded 12 typed drills total, with exactly 3 drills per mission
- Implemented drill detail, active session flow, completion summary, and footballer card/progress view
- Added local persistence with AsyncStorage for:
  - profile
  - attributes
  - progress
  - rewards
  - session history

## Frozen rule implementation
- Starting attributes:
  - Beginner = 45
  - Intermediate = 60
  - Competitive = 70
- Attribute gains are per drill and clamped to 99
- XP is fixed per completed drill
- Session XP is the sum of completed drills only
- Level thresholds implemented as:
  - 0, 100, 250, 450, 700, 1000
  - then +350 XP per level
- Streak increments once per new local calendar day only
- Same-day repeat sessions do not increment streak
- Gap of more than one day resets streak to 1 on the next completed session

## Flow notes
- Home shows one mission for the player’s selected `trainingGoal`
- Drill detail is read-only and starts the current mission
- Active session supports:
  - start
  - pause
  - resume
  - complete drill
  - finish session early after at least one completed drill
- Completing all 3 drills auto-finalizes the mission
- Completion screen includes a screenshot-friendly summary card

## Validation notes
Commands run in `apps/activity-tracker`:
- `npm install`
- `npm run typecheck`
- `npm test`
- `npm run build:web`
- `CI=1 npx expo start --offline`

Observed result:
- TypeScript passed
- Tests passed
- Expo web export passed to `apps/activity-tracker/dist`
- Metro server started on VPS at `http://localhost:8081` in offline mode before command timeout

## Known limitations
- No native device interaction was tested on the VPS
- In-progress active mission timer state is not restored after force-closing mid-session; persisted progress is restored after completed sessions
- No backend, auth, analytics integration, or native share implementation was added by design
