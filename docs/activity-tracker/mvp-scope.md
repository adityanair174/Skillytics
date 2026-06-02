# Skillytics Activity Tracker — MVP Scope

## MVP Goal

Build a clickable, mobile-first prototype that proves the core habit loop:

A footballer can open the app, complete short football-specific drills, earn XP, and see their footballer card improve.

The MVP should feel visually exciting, easy to use, and football-specific.

## Milestone 1 Goal

The first milestone should be a narrow vertical slice, not a full app:
- Create or use a simple local player profile
- View one daily mission
- Complete one short drill pack with timer-based manual completion
- Earn XP and update the footballer card locally
- See streak/progress feedback after completion

If this slice is not satisfying, expanding the app surface is the wrong next move.

## MVP Success Criteria

The first prototype is successful if a user can:
- Create a simple player profile
- See today's mission
- Browse drills
- Start a drill
- Complete a drill
- Earn XP
- See player attributes improve
- View progress and streaks
- See a visually appealing footballer card

## Included in V1

### 1. Onboarding / Player Profile

Fields:
- Name
- Age group
- Position
- Dominant foot
- Training goal
- Skill level

Training goals:
- Agility
- Endurance
- Strength
- Ball mastery
- Match fitness

Skill levels:
- Beginner
- Intermediate
- Competitive

### 2. Home / Today's Mission

The home screen should show:
- Player greeting
- Current streak
- Footballer card preview
- Today's mission
- Recommended drill pack
- XP reward
- Start button

Example mission:
"Become harder to mark."

### 3. Drill Library

The app should include at least 12 drills:
- 3 agility drills
- 3 endurance drills
- 3 strength drills
- 3 ball mastery or reaction drills

### 4. Drill Detail

Each drill should show:
- Name
- Category
- Duration
- Difficulty
- Equipment needed
- Description
- Step-by-step instructions
- Attributes improved
- XP reward

### 5. Active Session Timer

The player can start a drill and complete it using a timer-based flow.

Minimum behavior:
- Start
- Pause
- Resume
- Complete

### 6. Completion / XP Reward

After completing a drill or session, show:
- XP gained
- Attributes improved
- Streak update
- Motivational message
- Share-card preview

### 7. Footballer Card

The footballer card should show:
- Player name
- Position
- Level
- Total XP
- Current streak
- Player attributes
- Badge or role label

Attributes:
- Pace
- Stamina
- Agility
- Strength
- Ball Control
- Weak Foot
- Reaction

### 8. Progress Screen

Show:
- Total XP
- Current streak
- Sessions completed
- Weekly training count
- Strongest attribute
- Attribute growth

## Not Included in V1

Do not build these in the first prototype:
- Backend
- Login/auth
- Payments
- Social feed
- Real camera tracking
- Ball tracking
- Pose detection
- Wearable integration
- Coach dashboard
- Scout dashboard
- Match analytics integration
- Push notifications
- Real multiplayer leaderboards
- Challenge marketplace or community challenge system
- Dynamic drill generation
- Complex badge economy or unlock store
- Admin CMS for content management
- Cross-device sync

## Recommended V1 Tracking Approach

Use simple local tracking first:
- Manual completion
- Timer-based sessions
- Local XP calculation
- Local attribute updates

Do not use AI tracking in V1.

Reason:
The highest-priority MVP risk is not tracking accuracy. The first risk is whether footballers enjoy the drill loop, player-card progression, and visual reward system enough to come back.

## Recommended Tech Direction

Recommended stack:
- Expo
- React Native
- TypeScript
- Local mock data
- Local state or simple local persistence

Recommended app location:
- apps/activity-tracker
- Keep app-specific assets, components, copy, and local state inside that folder
- Do not couple the app skeleton to product_pipeline, multi-cam-tracker, or metric conversion code paths

## Risky Assumptions To Validate Early

1. Users will accept manual drill completion if the reward loop feels strong.
2. Attribute gains based on drill completion will feel believable without sensor validation.
3. A daily mission is more motivating than a flat list of drills.
4. 12 drills are enough to make the product feel real without feeling repetitive.
5. The footballer card will feel aspirational rather than gimmicky.
6. Short solo drills can be completed in the environments users actually have: room, garden, turf, gym, or park.

## Pre-Code Decisions Required

Before implementation starts, lock these decisions:
- Which onboarding fields are truly required in milestone 1 versus skippable
- Whether the first demo uses one fixed daily mission or lightweight mission rotation
- How XP, levels, streaks, and attribute gains are calculated locally
- Whether completion is per-drill or per-pack for reward purposes
- What exact persistence approach is allowed in v1: in-memory only or lightweight local storage
- Whether share card is milestone 1 or a later polish milestone

## First Prototype Acceptance Criteria

The first working demo should meet these criteria:
- App launches successfully
- User can create a minimal profile or use a seeded local profile
- Home screen shows one clear daily mission
- User can move through one complete mission flow: Home → Drill Detail → Active Session → Completion → Updated Card/Progress
- Drill library has at least 12 drills
- User can start and complete a drill
- XP is awarded after completion
- Footballer card updates
- Progress screen updates
- All state is local only
- No existing Skillytics CV pipeline files are modified

## Demo Goal

The first milestone is a clickable football training arcade demo.

The desired user reaction is:
"This looks sick. I want to train with this."
