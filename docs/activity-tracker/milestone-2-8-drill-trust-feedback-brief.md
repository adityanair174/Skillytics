# Skillytics Activity Tracker — Milestone 2.8 Drill Trust + Feedback Pass

## Product Goal
Make the existing lateral shuffle CV Lab feel trustworthy, responsive, and rewarding enough that players believe the result and want another run.

This milestone should answer:
**Can one existing drill become reliable and satisfying enough to feel like real football training product value, not just a cool arena demo?**

Principle:
**One magical, trustworthy drill is more valuable than ten shallow drills.**

## Why This Milestone Exists
Milestone 2.5 established the football-specific arena feel.
The next step is not more drill breadth.
The next step is trust.

If players do not trust setup, counting, feedback, or rewards, the magic breaks.
This pass should tighten the full loop around the current lateral shuffle only.

## Scope
Improve the existing lateral shuffle drill in these areas:
- setup calibration UX
- readiness guidance
- rep-count tuning
- hidden/debug tuning panel
- sound cues
- combo feedback
- score screen improvements
- personal best handling
- Footballer Card reward connection
- PWA / Add-to-Home-Screen recommendation

## Setup Calibration UX
Before the player starts, the drill should help them create a believable setup with minimal guesswork.

The setup flow should make it obvious:
- where to place the phone
- how far back to stand
- whether the full body is visible enough
- whether the start zone is aligned correctly
- whether lighting/confidence is good enough to begin

Recommended setup guidance:
- short placement hint such as `Place phone low and stable, 2–3 metres away`
- one-line framing hint such as `Keep your full body in view with space to move left and right`
- simple live setup states: `Camera OK`, `Body in frame`, `Move back`, `Shift left`, `Shift right`, `Low confidence`
- optional calibration confirmation moment before readiness becomes available

Goal:
remove the feeling that rep accuracy depends on secret positioning rules.

## Readiness Guidance
Readiness should be explicit, stable, and easy to read from distance.

The player should know exactly why they are not ready yet.
Use compact status chips or equivalent guidance for:
- in frame
- centered in start zone
- stance wide enough
- confidence good enough
- ready to begin

Rules:
- do not flash rapidly between ready and not ready
- prefer short stabilization windows over immediate state flipping
- if confidence is weak, explain it instead of silently blocking start

The player should feel:
**the app is waiting for a believable starting position, not randomly refusing to start.**

## Rep-Count Tuning
Rep counting is the trust core of this milestone.
Count fewer reps if necessary, but count believable reps.

Recommended tuning principles:
- require a clear center-to-side-to-opposite-side traversal pattern
- require meaningful zone entry, not edge jitter
- require a reset condition before the next count when needed
- debounce noisy rapid landmark flicker
- pause or suppress counts when pose confidence drops below a usable threshold
- prefer under-counting over obvious false positives

The drill should feel:
- responsive when movement is clean
- conservative when signal is weak
- consistent across repeated runs in the same setup

## Hidden / Debug Tuning Panel
Add a hidden or low-visibility debug panel for development and tuning, not for normal player flow.

It should expose only the most useful drill diagnostics, such as:
- pose confidence
- zone state
- readiness state
- current side / target state
- rep eligibility state
- debounce / cooldown state
- viewport or orientation facts if relevant

Optional tuning controls can include:
- confidence threshold
- zone width / sensitivity
- stance-width threshold
- rep debounce timing
- readiness stabilization timing

Rules:
- hidden behind a small debug affordance
- off by default
- no debug clutter in the normal arena experience

## Sound Cues
Sound should strengthen drill rhythm and trust without becoming noisy.

Recommended cue moments:
- ready confirmed
- countdown ticks
- `Go`
- clean rep counted
- combo milestone hit
- personal best achieved
- drill complete

Sound principles:
- short, punchy, football-training feel
- each cue should have a distinct meaning
- must degrade gracefully when muted or unavailable
- do not rely on sound as the only feedback channel

## Combo Feedback
Combo feedback should reward rhythm and sharpness, not create arcade chaos.

Recommended approach:
- show combo only after consecutive clean reps
- break or cool down combo when rhythm drops or confidence becomes weak
- use football-native praise such as `Sharp`, `Clean`, `Quick feet`, `Strong run`
- keep combo readable and brief in the arena

Goal:
make sustained movement feel rewarding without making the scoring system feel fake.

## Score Screen Improvements
The end screen should feel more conclusive and more legible as proof.

Show at minimum:
- total reps
- final score
- best combo
- completion summary
- personal best status
- one short football summary line
- visible replay CTA
- visible return CTA

Recommended additions:
- a small trust note such as `Verified from camera movement` when appropriate
- a simple breakdown of what drove score: reps + combo + completion
- clearer visual hierarchy so the best result is instantly understood

## Personal Best Handling
Personal bests should feel earned and stable.

Track at least:
- best rep total for this drill
- best score for this drill
- optional best combo if low effort

Rules:
- only update PBs on completed runs
- distinguish `New Best` clearly from normal completion
- if a score is not a PB, still show how close the player was
- do not spam PB celebration for marginal state noise or incomplete runs

Desired feeling:
**I improved because I performed better, not because the app got generous.**

## Footballer Card Reward Connection
The result screen should connect the drill to football identity, not just activity logging.

Completion messaging should reinforce attributes such as:
- agility
- stamina
- reaction
- engine
- match-readiness

Recommended output:
- a short reward summary tied to the drill result
- a visible hint that this session feeds Footballer Card progression
- language that frames the drill as player development, not cardio volume

Example direction:
`Lateral sharpness work feeds Agility + Engine progress.`

## PWA / Add-to-Home-Screen Recommendation
Because this drill is camera-based, repeatable, and mobile-first, the product should encourage a more app-like launch path.

Recommendation:
add a lightweight post-run or setup recommendation to install / Add to Home Screen when the experience is supported.

Why:
- faster repeat access
- stronger training-product feel
- easier habit formation
- less browser-friction perception during drill use

Rules:
- recommendation should be polite, not blocking
- show after value is demonstrated, not before first trust is earned
- do not make install a requirement for drill use

## Acceptance Criteria
Milestone 2.8 succeeds when:
- the existing lateral shuffle drill has clearer setup guidance before play
- readiness states explain what the player must fix
- rep counting is more believable and less noisy than the prior pass
- counting pauses or behaves conservatively when confidence is weak
- a hidden debug/tuning panel exists for threshold validation without cluttering the normal UI
- sound cues reinforce key drill events
- combo feedback feels motivating but restrained
- the score screen better explains result, completion, and replay value
- personal bests update cleanly and only on valid completed runs
- end-of-run reward language connects visibly to Footballer Card progression
- the brief includes a non-blocking PWA/Add-to-Home-Screen recommendation
- no new drills are introduced in this milestone

## Non-Goals
Do not add:
- new drill types
- ball tracking
- advanced technique grading
- backend services
- social or leaderboard systems
- broad match analytics integration
- deep progression redesign
- full coaching intelligence claims
- visual debug clutter in the main player experience

## Implementation Phases
### Phase 1 — Setup Trust
- improve calibration/setup copy
- stabilize readiness guidance
- make start requirements explicit and readable

### Phase 2 — Counting Trust
- tune rep traversal rules
- add debounce / reset safeguards
- ensure low-confidence states suppress bad counts

### Phase 3 — Feedback Layer
- add sound cues
- refine combo feedback
- improve live event confirmation for clean reps

### Phase 4 — Reward + Proof
- improve score screen clarity
- add durable PB handling
- connect results to Footballer Card reward language
- add non-blocking Add-to-Home-Screen recommendation

## Recommended Next Step
Implement Milestone 2.8 inside the existing lateral shuffle arena flow before introducing any second CV drill.
