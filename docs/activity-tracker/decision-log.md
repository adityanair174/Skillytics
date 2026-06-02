# Skillytics Activity Tracker — Decision Log

## Decision 001 — Keep Activity Tracker Separate From CV Pipeline

Date: 2026-06-02

Decision:
The activity tracker will be developed as a separate app surface and should not modify the existing Skillytics CV pipeline, calibration, multi-camera tracker, or metric conversion systems.

Reason:
The activity tracker is a mobile product surface, while the existing repo contains important computer vision and analytics pipeline work. Keeping them separate reduces risk.

Current direction:
Use apps/activity-tracker for the mobile app.

## Decision 002 — V1 Will Not Use AI Tracking

Date: 2026-06-02

Decision:
The first version will not include camera-based pose tracking, ball tracking, or sensor-based validation.

Reason:
The highest-priority MVP risk is habit and engagement, not tracking accuracy.

The first prototype should prove that footballers enjoy:
- The drill loop
- XP rewards
- Footballer card progression
- Streaks
- Visual training identity

V1 tracking approach:
- Manual completion
- Timer-based sessions
- Local XP updates
- Local attribute progression

## Decision 003 — Footballer Card Is The Emotional Core

Date: 2026-06-02

Decision:
The footballer card is the main product hook.

Reason:
Footballers are more likely to care about improving attributes like pace, stamina, agility, ball control, weak foot, strength, and reaction than generic fitness metrics like calories or steps.

## Decision 004 — Build Mobile-First

Date: 2026-06-02

Decision:
The activity tracker should be mobile-first.

Reason:
The user will likely train on a field, terrace, room, gym, or turf. The phone is the natural device for drill guidance, timers, and progress.

Recommended stack:
- Expo
- React Native
- TypeScript

## Decision 005 — First Milestone Is A Clickable Training Arcade Demo

Date: 2026-06-02

Decision:
The first milestone is not a full production app. It is a clickable, demo-worthy football training arcade prototype.

Acceptance criteria:
- Onboarding works
- Today's mission appears
- Drill library exists
- User can complete drills
- XP updates
- Footballer card improves
- Progress screen updates
- UI feels visually exciting

## Decision 006 — Do Not Build Backend In V1

Date: 2026-06-02

Decision:
Do not build a backend, login system, payment system, or social graph in the first prototype.

Reason:
These increase complexity before the core product loop is validated.

The first version should focus on:
- Product feel
- Daily training loop
- Player identity
- Progression
- Demo quality

## Decision 007 — Milestone 1 Must Be A Narrow Vertical Slice

Date: 2026-06-02

Decision:
The first implementation milestone should prove one end-to-end mission flow before expanding content breadth or polish.

Milestone 1 flow:
- Create or use a local player profile
- View one daily mission
- Start a drill pack
- Complete via timer/manual flow
- Receive XP and attribute updates
- See the footballer card and progress update

Reason:
A broad app shell can create false confidence. The real product risk is whether one training session feels motivating enough to repeat.

## Decision 008 — Programmer Should Not Invent Progression Rules

Date: 2026-06-02

Decision:
XP, level, streak, and attribute gain rules must be explicitly defined by product docs before implementation begins.

Reason:
If these rules are left ambiguous, the programmer will make product decisions by default and the team will burn time reworking core progression behavior.

## Decision 009 — Milestone 1 Rules Are Frozen

Date: 2026-06-02

Decision:
The following product rules are frozen for milestone 1 implementation:
- Onboarding required fields: `name`, `position`, `dominantFoot`, `trainingGoal`, `skillLevel`
- Mission composition: exactly 3 drills based on `trainingGoal`
- XP: fixed XP per completed drill; session XP is the sum of completed drills
- Levels: `0, 100, 250, 450, 700, 1000 XP`, then `+350 XP` per level
- Attributes: drill-defined gains capped at `99`
- Starting attributes: Beginner `45`, Intermediate `60`, Competitive `70`
- Streak: increments only when at least one session is completed on a new calendar day
- Rewards: issued per completed drill
- Persistence: local persistence only; no backend/auth
- Share card: visual completion card only; screenshot-friendly; no native sharing
- Audience: amateur ballers age 16–35 for V1; youth/parents remain future context only

Reason:
Milestone 1 needs locked progression and scope rules so the programmer can implement a stable vertical slice without reopening core product decisions.

Implementation effect:
- These rules should be treated as source-of-truth constraints for milestone 1
- Any deviation requires an explicit product-doc change first
