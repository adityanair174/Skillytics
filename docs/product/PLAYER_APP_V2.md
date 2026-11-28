# Player app v2: the redesign for the December pilot

Status: in progress on `feature/player-app-v2` (stacked on PR #63). Started 2026-11-27. The pilot moved to the
end of December 2026, so this lands in phases, each one shippable on its own.

## What the player should feel

Open the app after a match and, within seconds, know three things: **what happened to me**, **what I do next**,
and **who I'm becoming**. Then want to come back during the week, not just once after the match.

The evidence for each choice below is the 2026-11-27 review of the live app (Game 4 demo and the real 24-minute
QF-1 match at phone width):

- The app's best moments are seeing yourself: the floodlight "Find yourself" and the story player.
- The advice isn't personal: across 18 QF-1 players there were 5 different edges; 7 got "Offer one wide angle"
  (5 of them on one team) and 5 got "Play your next game with the cameras on".
- Numbers have no "so what"; held-back numbers are a dead end; full-match moments are data moments
  ("busiest fifteen seconds"), not football moments.
- Five tabs plus about ten more screens; Journey repeats My Game; after one match, Journey, The Cut and Passport are
  mostly promises.
- Bug: the shipped January demo games join every published match's list, so a pilot player is told "Your team
  played Game 2 too".

## Principles

1. **One question per tab.** Today: what do I do now? Match: what happened? You: who am I becoming?
2. **You on screen first.** Every match opens on footage and paths of the player, not on numbers.
3. **Advice that fits the player.** Ask where they play and what they want; pick only patterns that stand out;
   never give a whole team the same advice.
4. **Honest numbers.** The trust gates and "held back" stay. A held-back number always comes with the thing the
   player can do about it.
5. **Come back for something new, not to protect a streak.** Daily content from the player's own match; no
   leaderboards, no streak loss, no ranking of players (youth players are in the pilot).
6. **Privacy holds.** Footage stays inside the sign-in-locked app. The shareable Match Film stays footage-free.

## Structure: three tabs

| Tab | Answers | Holds |
|---|---|---|
| **Today** (`/`) | What do I do now? | One hero card for where you are in the week (story, highlights, focus, session, match day, the answer), the week strip, and the daily "Read the game". Training sessions open from here (`/train` stays as the full plan page). |
| **Match** (`/match`, old `/game`) | What happened? | Story, **Your highlights**, your game in one line, the ball, Go deeper, the film, past matches. |
| **You** (`/you`, old `/journey`, `/passport`) | Who am I becoming? | Your card, your focus and whether it's showing up, moments you kept, your season, settings. |

Old links keep working.

## New in v2

- **Your highlights (follow-cam).** Each player's moments played back in the real footage with a virtual camera
  that follows them: it picks the camera that sees them best, crops a 9:16 window around them and glides with
  them. Stories-style: tap for the next moment, hold to pause, keep the ones you like. In-app only.
- **Your focus, personal.** After "That's me", two taps: where you usually play, and what you want right now.
  Candidate focuses are scored by how much they stand out against the other players in the same match; roles and
  goals filter them; teammates don't all get the same one. Players we couldn't follow get "Help the cameras find
  you" (tap yourself in a few moments) as their focus instead of "play with the cameras on".
- **Read the game (daily, phase 2).** Three quick questions from your own match each day: find yourself in a frame
  (sharpens your numbers), where's the space, what would you try here.
- **Your engine (phase 2).** One card that says one thing about your running (first vs last stretch, busiest
  spell), with the rest behind Go deeper.

## Phases

1. **This PR (built 2026-11-27):** the demo-game fix, the three tabs, Your highlights, the personal focus.
2. **Built 2026-11-28:** Read the game, Your engine, and your season with personal bests on You.
3. **Progress across devices: built 2026-11-28, no setup needed** (it uses the player-tags bucket and salt).
   Still to come: "your match is in" notifications and teammate invites, which need your setup.
4. **Pipeline:** re-run a match automatically after players tap themselves in (today `player_tags refinish` is
   manual).

## Defaults taken (2026-11-27, user didn't choose; easy to change)

- Three tabs instead of five.
- Footage highlights stay in the app; no saving or sending clips.
- PR #63 stays unmerged; this branch is built on it.

## Phase 1: what was built and measured (2026-11-27)

Measured on the real 24-minute QF-1 match (AWS run of 30 Oct, the app's local store) and the Game 4 demo, at
375 px, in the dev preview.

| Area | Before | After |
|---|---|---|
| Demo games | QF-1's Today read "Your next match is in · Game 2"; a pilot player would be told "Your team played Game 2 too". | Real and demo matches never mix (`history.ts` `yourPool`). |
| Highlights | None; a whole match had 2 moments per player (QF-1 Dev: busiest 15 s, fastest second). | `/reel/<match>`: 7 moments for Dev, about 40 s, footage zoomed on him, one a real on-the-ball moment at 22:18. |
| Focus spread (18 QF-1 players) | wide-angle 7 (5 on one team), other-end 3, busy-fifteen 2, through-middle 1, nothing to do 5. | other-end 2, finish-strong 2, wide-angle 3 (each standing out), busy-fifteen 2, through-middle 1, help-cameras 5, starting point 3. |
| Players we couldn't follow (5 of 18) | "Play your next game with the cameras on". | "Help the cameras find you", with the button going to the taps. |
| Tabs | Today, My Game, Train, Journey, Passport (+ ~10 screens). | Today, Match, You. Old addresses still work. |

Files: `lib/followcam.ts` (shot planning), `data/reel.ts` + `screens/Reel.tsx` + `styles/reel.css` (highlights),
`data/moments.ts` `allMoments` (runs, ball moments), `data/focus.ts` (choosing a focus), `data/edge.ts` `edgeFor`
(focuses by name, three new ones), `components/ProfileCard.tsx` (two taps), `screens/Match.tsx`, `screens/You.tsx`.
Tests: 430 (follow-cam, moments, highlights, focus, proof for the new focuses).

Known limits: a player at the very edge of a camera's view stays at the edge of the shot (the footage ends there);
highlight counts on cards are left out because the footage check only runs inside the player; tags still need a
manual `player_tags refinish` before "Help the cameras find you" pays off.

## Phase 2: Read the game (2026-11-28)

`/read`, opened from a card on Today once the story's been watched (the Today tab carries a dot until today's set
is done). Three questions a day from your own match, the same all day and new the next, never repeating until a
pool runs out:

1. **Which one is you?** A real frame from a stretch you haven't tapped yourself in yet (the tag moments). A tap
   writes a real tag, the same as "Help us follow you". A player we couldn't follow gets three of these: that is
   their focus.
2. **Where's the biggest gap near the ball?** A frozen moment on the pitch from above. The gap is the point
   furthest from everyone (officials left out, unassigned players kept: they take up space), within 12 m of the
   ball and 2 m inside the lines. It only counts between 3 and 9 m with six or more others in view; a bigger gap
   on a small pitch means missing players, so the sparse Game 4 demo asks none. Spot on at 80% as open, close at 55%.
3. **Your focus.** "Ball's on the near side. Where would you go?" on the focus's own moments, answered against the
   run "Show me what you mean" suggests, then the dotted line of what you really did. "When was your busiest
   spell?" for busy-fifteen; "quicker early or late?" for finish-strong.

Answers are "spot on", "close" or "it was here", never wrong. The week (Monday to Sunday) shows the days you came
back; a missed day just stays empty. Stored on this device (`skillytics.read.v1`); "Forget this device" clears it.

Measured on QF-1: 34 to 125 believable gap questions per player (months of days), 7 to 28 ms to find them.
Files: `data/read.ts`, `screens/ReadGame.tsx` (lazy, 13 kB), `styles/read.css`, `components/ReadCard.tsx`.

## Phase 2: Your engine (2026-11-28)

On Match, "Your numbers" (six cards: where you played, pace strip, zones, top speed, work rate, ground covered,
efforts, the ball) becomes **Your engine**: one line about how you ran, your pace across the match, and three numbers,
with everything else folded under **All your numbers** (unchanged inside).

The line (`data/engine.ts`), in order: *You started quicker than you finished* / *You finished stronger than you
started* (whole matches only, first half against second, at least 15% apart, each half seen at least 30%), *Your
busiest spell came at 3:57* (clips, or when busy-fifteen is your focus: over a whole match everyone's busiest fifteen
seconds is far above their usual), else the story's pace line. A player whose movement or work rate is held back gets
"Your engine is held back for now" and the taps. When the line is about your focus, the card links to it.

QF-1: Dev (p8) "You started quicker than you finished. In the last 12 minutes you covered about 70% of the ground a
minute you did in the first 12 minutes", ~2.3 km, ~95 m/min, ~23 km/h, "That's your focus: Finish strong".

## Fixed: the fingerprint froze the page (2026-11-28)

Your fingerprint (You) drew itself in by redrawing every sample on every frame, twice, the glow blurred per segment:
about 3.3 s a frame on QF-1, and with the draw-in moving at most 0.1 s a frame the page froze for over a minute. Now
the track is thinned to at most 3,000 segments, stroked a brightness level at a time onto offscreen layers that only
receive the new stretch each frame, composed with one blur. Measured on QF-1: at most 34 ms a frame. With the
long-task timer, Today, Match, You and Read the game show no main-thread blocking beyond one ~120 ms page render.

## Phase 2: your season and personal bests (2026-11-28)

On You, right after the focus, the made-up "Preview a season" chart ("Illustrative, not your data") is gone. **Your
season** is now real, built from every match you've found yourself in (each read from its small match.json only, not
the much bigger tracks):

- totals: matches, minutes on camera, ground covered, days you read the game;
- one number across your matches as a line (work rate, top speed or ground covered), a held-back match a hollow ring
  with the line broken, the next match a dashed slot;
- **personal bests**: fastest, hardest-working, most ground, most sprinting. A first match sets "first marks"; a best
  is "new" when the latest match set it and otherwise says which match holds it; it only moves when the new figure
  reads higher as the app rounds it (two "~23 km/h" aren't a new best); held-back numbers and a best of nothing
  (no sprinting) never count. Yours alone, never anyone else's.

The Cut shows from three matches. Files: `data/season.ts` (replaces the illustrative season), `data/useSeason.ts`,
`data/load.ts` `loadBundle`, `components/SeasonSection.tsx`, `components/SeasonChart.tsx` (rewritten); the old chart's
styles, including a `.season` rule that clipped anything with that class out of sight, are removed.

## Phase 3: progress across devices (2026-11-28)

Every store that makes up a player's progress travels with their sign-in: `edge/progress.ts` (one file per player,
`progress/<salted hash of the email>.json`, in the player-tags bucket; GET, PUT merged with what's stored, DELETE),
`functions/api/progress.ts`, and `src/data/sync.ts` in the app: pulled and merged before the first draw (a new phone
skips "Find yourself"), each store write noted (`noteWrite`) and sent 1.5 s later or when the page is hidden. Merge
rules per store: the claim whole (newer wins); card details, links, plans and kept moments per entry (newer wins, so an
unkept moment stays unkept); what only grows (watched, Read the game, sessions, the log, lifecycle marks, tag answers)
combined. A cleared store travels as a clearing (null), so "Not you?" doesn't come back. Device preferences (sound,
zoom, the entry link) stay on the device.

On You: a line saying where progress is kept and when it was last saved; "Forget this device" clears the phone and
signs it out of Access; "Delete my saved progress" deletes the file. Checked with the dev server's stand-in
(`scripts/local-store.ts`, fixed dev player): localhost and 127.0.0.1 as two phones, a claim and a goal carried over,
a change on the second phone winning on the first, delete clearing both. 486 tests.

## Each team's touches (2026-11-28)

The first ball stat to pass its report gate is each team's touches (post_game_report 0.9.0 `team_ball_stats`, built on
`feature/ball-stats`): directional on a 30 fps match whose ball, still-object, calibration and practice checks pass,
withheld otherwise. The bundle carries what the report shows (`app_bundle.team_ball_payload` -> `team_ball`: status,
reason codes, exact counts; nothing when withheld). The Match screen shows them under "The ball", your team first,
rounded (to 10 from 100 touches up, to 5 below) and always "about" while directional, with the report's own
explanation; with counts beside it, the possession call drops its "not by how much" note. The How screen says how
they're counted. Your own touches, passes and tackles stay dark. Checked on QF-1's real report (284 / 221 ->
"about 280" / "about 220", estimated) and QF-2's (withheld: nothing shown). 490 tests.

