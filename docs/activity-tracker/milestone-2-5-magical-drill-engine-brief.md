# Skillytics Activity Tracker — Milestone 2.5 Magical Drill Engine Brief

## Product Goal
Turn the Milestone 2 lateral shuffle CV Lab into one unforgettable football drill experience that feels like a real training station, not a tech demo.

This milestone should answer:
**Can one camera-verified drill feel addictive, football-specific, and believable enough that players want one more rep immediately?**

Priority is depth, not breadth.
Do not add many drills yet.
Make one drill feel worth repeating.

## Drill Concept
**Drill name:** Magical Drill Engine — Lateral Shuffle Gate

Training fantasy:
- stay sharp on your feet
- shift fast across the line
- arrive balanced
- build a late-game engine
- become harder to beat or mark in tight spaces

The drill should feel like a coach-led football footwork station, framed around match-readiness rather than generic fitness.

## Complete Drill Flow
1. Player opens the drill.
2. App explains the football purpose in one short line.
3. Camera view opens with lane, cones, and target zones visible.
4. Player enters the setup position and gets confirmed as ready.
5. Short countdown begins.
6. Drill starts with live coach cues and movement feedback.
7. Each clean side-to-side traversal counts as a rep.
8. Good streaks trigger combo and score feedback.
9. Drill ends after the configured work window or rep target.
10. End screen shows score, reps, best status, and reward.
11. Player sees Footballer Card impact and wants another attempt.

## Setup / Ready State
Before the drill starts, the app should confirm:
- player is visible in frame
- player is standing inside the center start zone
- stance is wide enough for a believable ready position
- pose confidence is high enough to begin

Ready-state UI should communicate:
- **In frame**
- **Move into start zone**
- **Set your stance**
- **Ready**

The goal is to remove uncertainty before motion begins.

## Countdown
Use a short, energetic countdown:
- `3`
- `2`
- `1`
- `Go`

The transition should feel like the start of a real drill station.
Visual energy can increase during countdown, but do not overcomplicate it.

## Visual Arena / Cones / Zones
The drill should present a simple football training arena overlay:
- center start zone
- left target zone
- right target zone
- two visible virtual cones or gates
- clear lateral lane / corridor
- subtle pose skeleton for verification confidence

Visual principles:
- read instantly on a phone or laptop camera
- feel like a training setup, not a sci-fi AR game
- keep zones believable, bold, and easy to understand
- make successful target entry obvious

## Coach Cues
Coach cues should be short, football-native, and reactive.
Examples:
- `Stay light`
- `Shift`
- `Across`
- `Set`
- `Quick feet`
- `Balance`
- `Keep moving`
- `Finish the rep`

Cue rules:
- reinforce rhythm, sharpness, and football intent
- do not pretend to give precise biomechanics coaching
- prefer motivational micro-cues over long instructional text

## Rep Counting
Rep counting should remain simple and trustworthy.

Recommended rule:
- player starts in center
- player enters one side target zone
- then crosses cleanly to the opposite side target zone
- a rep counts only after a valid left-to-right or right-to-left traversal

Guardrails:
- no rep from jitter inside one zone
- no double count from noisy landmark flicker
- require a meaningful side change before next count
- if tracking confidence drops, pause counting instead of faking precision

## Combo / Score Feedback
The drill should reward rhythm, not just survival.

Live feedback can include:
- current reps
- active combo streak
- simple score that increases for clean consecutive traversals
- quality states such as `Clean`, `Sharp`, or `Strong run`

Scoring principle:
- score should reflect believable completion and consistency
- do not create deep arcade systems yet
- combo should encourage sustained movement without making the drill feel fake

## End-of-Drill Score Screen
End screen should feel rewarding and clear.
Show:
- total reps
- best combo
- final score
- completion status
- whether a personal best was set
- one short football summary line

Example summary lines:
- `Sharp feet. Strong engine work.`
- `You stayed active across the lane.`
- `Clean movement under fatigue.`

## Personal Best
Personal best should be lightweight but meaningful.

Track at least:
- highest rep total for this drill
- best score for this drill
- optional best combo if easy to support

When a PB is beaten, celebrate it clearly.
The feeling should be:
**I proved I improved.**

## Footballer Card Reward
Completion should update the player’s football identity, not just show raw activity.

Reward output should connect the drill to attributes such as:
- agility
- stamina
- reaction
- match-readiness
- engine

The end moment should hint that this drill is shaping the player profile and feeding the Footballer Card.
Even if the underlying progression is simple, the presentation should feel football-specific and earned.

## What Should Feel Magical
The magic is not fancy graphics alone.
It is the combination of:
- instant understanding of what to do
- believable camera verification
- strong football training atmosphere
- satisfying rep confirmation
- reactive cueing during motion
- visible rhythm through combos and score
- a proud end-state with PB and card reward

The player should feel:
- seen
- tested
- rewarded
- sharper than before

If this works, one drill should already feel like a mini football progression game.

## Acceptance Criteria
Milestone 2.5 succeeds when:
- one drill flow exists from ready state to score screen
- the drill feels football-specific, not like generic cardio
- setup state clearly tells the player how to get ready
- countdown transitions cleanly into the live drill
- arena overlay clearly shows cones, lane, and target zones
- system counts believable side-to-side reps only
- live cues and feedback make the drill feel active
- combo and score feedback create replay motivation
- end screen shows reps, score, and PB state
- completion connects visibly to Footballer Card progression
- scope remains limited to improving this one drill experience

## Non-Goals
Do not add:
- multiple new drills
- ball tracking
- advanced biomechanics coaching
- full match analytics integration
- backend services
- social systems
- content library expansion
- complex ranking systems
- broad CV infrastructure beyond this drill flow

## Implementation Phases
### Phase 1 — Drill Identity Layer
- rename/frame the lateral shuffle as a football-native drill experience
- define the football purpose, cue tone, and end-state reward language
- align the UI around one memorable drill loop

### Phase 2 — Ready State + Arena Presentation
- polish setup state
- make start zone, lane, cones, and targets immediately legible
- ensure the drill begins only from a believable ready position

### Phase 3 — Live Drill Game Feel
- add countdown polish
- refine rep counting transitions
- layer coach cues, combo logic, and score feedback onto the existing CV loop

### Phase 4 — Reward + Replay Hook
- add end-of-drill score screen
- show personal best state
- connect result to Footballer Card reward language
- make replay feel desirable without adding new drills

## Recommended Next Step
Implement the drill flow UX for this single lateral shuffle experience inside the Activity Tracker app before introducing any second drill.
