# Skillytics Activity Tracker — Milestone 1 Implementation Brief

## Objective
Build a programmer-ready milestone 1 vertical slice for the Activity Tracker inside `apps/activity-tracker`.

This milestone must prove one satisfying end-to-end loop:
1. User completes onboarding or uses a local seeded profile
2. User sees one mission tailored to `trainingGoal`
3. User completes a 3-drill mission through timer/manual flows
4. User receives rewards, XP, attribute gains, and streak updates
5. User sees updated card/progress state locally

This is a local-only prototype. Do not write or depend on backend, auth, CV pipeline, tracking, calibration, or match analytics code.

## Milestone 1 Goal
Deliver a working mobile-first demo that makes the daily football training loop feel real enough to validate retention and product feel.

Desired outcome:
"I can open the app, complete a short football mission, and immediately see my footballer improve."

## Frozen Product Decisions
These are locked for milestone 1 and should not be re-designed during implementation:
- Onboarding required fields: `name`, `position`, `dominantFoot`, `trainingGoal`, `skillLevel`
- Mission size: exactly 3 drills, selected from `trainingGoal`
- XP: each completed drill awards fixed XP; session XP is the sum of completed drills
- Levels: thresholds are `0, 100, 250, 450, 700, 1000`, then `+350 XP` per level
- Attributes: drills define attribute gains; attributes cap at `99`
- Starting attributes by skill level: Beginner `45`, Intermediate `60`, Competitive `70`
- Streak: increment only when at least one session is completed on a new calendar day
- Rewards: issued per completed drill
- Persistence: local persistence only; no backend/auth
- Share card: visual completion card only; screenshot-friendly; no native share integration
- Audience: amateur ballers age 16–35 for V1; youth/parents remain future context only

## Screens In Scope
1. Onboarding
   - Required fields only for milestone 1
   - Ability to save local profile and proceed

2. Home / Today’s Mission
   - Greeting / player summary
   - Current streak
   - Current level / XP snapshot
   - Today’s mission headline based on `trainingGoal`
   - 3-drill mission preview
   - CTA to start mission

3. Drill Detail
   - Drill name
   - Category / training goal alignment
   - Duration
   - Instructions
   - Reward preview: XP + attribute gains

4. Active Drill / Session
   - Start
   - Pause
   - Resume
   - Complete
   - Manual completion flow is acceptable

5. Completion Summary
   - Completed drills
   - XP earned this session
   - Rewards earned
   - Attribute increases
   - Streak result
   - Screenshot-friendly completion/share card visual

6. Footballer Card / Progress
   - Player identity
   - Level
   - Total XP
   - Current streak
   - Attribute values
   - Sessions completed

## Explicitly Out of Scope
- Backend
- Login/auth
- Cloud sync
- Push notifications
- Social graph/feed
- Native share sheet integration
- Real camera tracking
- Ball tracking
- Pose detection
- Match analytics integration
- Coach or parent workflows
- Dynamic AI-generated drills
- Content management system
- Payments
- Leaderboards
- Any changes to `product_pipeline`, `multi-cam-tracker`, `metric_conversion`, or tracking/calibration code

## Folder Boundary
All app work should stay inside:
- `apps/activity-tracker`

Do not couple milestone 1 state or UI to existing CV pipeline code.

## Recommended Local Data Models
Use simple local TypeScript models/interfaces. Exact naming can vary, but milestone 1 should cover these concepts.

### PlayerProfile
- `id`
- `name`
- `position`
- `dominantFoot`
- `trainingGoal`
- `skillLevel`
- `createdAt`

### PlayerAttributes
- `pace`
- `stamina`
- `agility`
- `strength`
- `ballControl`
- `weakFoot`
- `reaction`

Rule:
- Initialize every attribute from `skillLevel` baseline
- Cap all attribute values at `99`

### DrillDefinition
- `id`
- `name`
- `trainingGoal`
- `durationSeconds`
- `instructions`
- `xpReward`
- `attributeGains`
- `equipmentNeeded` optional

### MissionDefinition
- `id`
- `trainingGoal`
- `title`
- `drillIds` exactly 3

### SessionRecord
- `id`
- `missionId`
- `dateLocal`
- `completedDrillIds`
- `earnedXp`
- `earnedRewards`
- `attributeDelta`
- `startedAt`
- `completedAt`

### ProgressState
- `totalXp`
- `level`
- `currentStreak`
- `lastCompletedSessionDate`
- `sessionsCompletedCount`

### RewardRecord
- `id`
- `drillId`
- `sessionId`
- `label`
- `awardedAt`

## Mission Rules
- A mission contains exactly 3 drills
- Mission selection is based on the player’s `trainingGoal`
- Milestone 1 can use fixed local mission templates per training goal
- User completes drills one by one through the active session flow
- Session XP equals the sum of completed drills only
- Rewards are granted per completed drill only
- A session counts as completed when at least one drill is completed and the completion flow is finalized

## XP, Level, Streak, and Attribute Rules
### XP
- XP is fixed per drill definition
- No bonus XP rules in milestone 1
- Session XP = sum of XP from completed drills

### Levels
Use these thresholds:
- Level 1: `0`
- Level 2: `100`
- Level 3: `250`
- Level 4: `450`
- Level 5: `700`
- Level 6: `1000`
- Level 7+: add `350 XP` per level after `1000`

Programmer expectation:
- Centralize level-threshold logic in one utility
- Support deterministic level calculation from `totalXp`

### Starting Attributes
- Beginner: all attributes start at `45`
- Intermediate: all attributes start at `60`
- Competitive: all attributes start at `70`

### Attribute Gains
- Each drill defines its own attribute gain map
- On completion, apply gains to current attributes
- Clamp final values to max `99`

### Streak
- Streak increments only when the user completes at least one session on a new local calendar day
- Multiple sessions on the same day do not increase streak more than once
- If a day is skipped, streak reset behavior should be explicit in implementation; recommended rule: reset when the next completed session is more than one calendar day after `lastCompletedSessionDate`

## Persistence Choice
Use local persistence only.

Recommended approach:
- Store profile, progress, missions, and session history locally inside `apps/activity-tracker`
- Lightweight device storage is acceptable
- No backend, auth, or remote sync assumptions should appear anywhere in milestone 1 code

## Likely Folders / Files Programmer Should Create
All paths below are relative to `apps/activity-tracker`.

- `app/` or `src/app/`
  - screen entry points / route files
- `src/screens/`
  - `OnboardingScreen.tsx`
  - `HomeScreen.tsx`
  - `DrillDetailScreen.tsx`
  - `ActiveSessionScreen.tsx`
  - `CompletionScreen.tsx`
  - `ProgressScreen.tsx`
- `src/components/`
  - footballer card
  - XP/progress widgets
  - mission cards
  - drill cards
- `src/data/`
  - local drill seed data
  - local mission templates
- `src/types/`
  - profile / drill / mission / progress / session types
- `src/lib/` or `src/utils/`
  - level calculation
  - streak calculation
  - attribute application
  - mission assembly helpers
- `src/state/`
  - local app state / store
- `src/storage/`
  - local persistence adapters
- `src/constants/`
  - attribute names
  - level thresholds
  - training goals

Exact structure can vary, but the boundary must remain inside `apps/activity-tracker`.

## Acceptance Criteria
Milestone 1 is done when all of the following are true:
- App surface exists under `apps/activity-tracker`
- User can create a local profile with required fields: `name`, `position`, `dominantFoot`, `trainingGoal`, `skillLevel`
- User can land on a home screen with one 3-drill mission based on `trainingGoal`
- User can open a drill detail view
- User can start, pause, resume, and complete drills
- Completing drills awards fixed per-drill XP
- Session XP is the sum of completed drill XP
- Completing drills awards per-drill rewards
- Attribute gains apply per drill and never exceed `99`
- Starting attributes match the chosen `skillLevel`
- Level is derived from the frozen threshold system
- Streak increases only once per new calendar day with a completed session
- Completion screen shows XP, rewards, attribute gains, and streak outcome
- Footballer card/progress screen reflects updated local state after completion
- State persists locally across app relaunches
- No backend/auth dependency exists
- No files outside the Activity Tracker app/docs scope are modified for milestone 1 implementation

## Validation Expectations
The implementing programmer should validate with:
1. Manual flow check
   - Onboarding → Home → Drill Detail → Active Session → Completion → Progress/Card
2. Rules verification
   - Confirm starting attributes by skill level
   - Confirm XP sum logic across partial/full drill completion cases
   - Confirm level calculation at threshold boundaries
   - Confirm attribute cap at `99`
   - Confirm same-day session does not increment streak twice
   - Confirm new-day completed session increments streak
3. Persistence check
   - Relaunch app and confirm profile/progress/session state is restored locally
4. Scope check
   - Confirm no backend/auth code was introduced
   - Confirm no changes were made to pipeline/tracking/calibration areas

## Non-Goals For Programmer
Do not spend milestone 1 time on:
- Production architecture beyond this vertical slice
- Premature abstraction for future backend sync
- Advanced design system work
- Real drill telemetry
- Native share integration
- Cross-device sync
- Broad content expansion beyond what is needed to prove the loop

## Recommended Next Step After This Brief
Implement the narrow vertical slice in `apps/activity-tracker` with local seed data first, then validate the full mission loop before adding breadth or polish.
