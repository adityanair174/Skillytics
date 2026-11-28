# Skillytics player app

The logged-in consumer experience: a player-development loop, not a stats
dashboard. It is built from `docs/product/vision/SKILLYTICS_PRODUCT_VISION.md`
(on `feature/pilot-release-candidate`) and the trust contract in
`docs/product/post-game-analytics-v2.md`.

> Every match should tell you what to do next. In one glance.

**Day app, night match.** Everything the player does (Today, Train, Journey,
Passport) lives in daylight: paper, ink, blue for the system and lime for the one
thing to do next. The match itself (the story, replays, Find yourself, every
pitch) stays under the lights, where lime marks the player. The serif is the
human voice. Tokens live in `src/styles/app.css`: day by default, night under
`html[data-mode="night"]` (whole routes) or `.night` (one card), so a component
works on either. `night.css` holds the match screens, `day.css` the pillars.

## Run it

```bash
cd player-app
npm install
npm run export:game4   # builds public/data/game4 from local run outputs (needs .vision)
npm run export:replay  # optional: the footage for the Living Replay (needs ffmpeg)
npm run dev            # http://127.0.0.1:5180
```

`npm test` runs the trust and insight rules against Game 4's data, committed as
fixtures in `tests/fixtures/game4/` (positions, metrics and statuses only: no
images, no names), so a fresh checkout can run the suite. After re-exporting the
bundle, refresh them with `npm run fixtures:update`. `npm run build` typechecks
and builds a static site (`public/_redirects` gives SPA routing on Netlify;
Cloudflare Pages does that by itself and skips the rule).

## Deploy (app.skillytics.pro)

The app goes live on Cloudflare Pages behind Cloudflare Access: only the email
addresses on your list can sign in (with a one-time code, no password).
`functions/_middleware.ts` refuses every request without Access's signed token,
data files included (`edge/access.ts`). It also serves the replay footage in byte
ranges, which Pages doesn't do itself and Safari needs (`edge/ranges.ts`). One-time
setup, inviting players and limits: `docs/launch/skillytics-pro.md`.

```bash
npm run deploy                                          # build, fit clips under 25 MiB, confirm, upload, check the lock
npm run check:lock -- https://skillytics-app.pages.dev  # nothing opens without signing in
```

`public/data/` isn't in git, so the app always deploys from the machine that
exported it.

## Matches the cloud publishes (no deploy)

Game 4 and Game 2 ship with the app (`public/data/`, `src/data/matches.json`). Every other match
arrives by itself: when a match's finish succeeds in the cloud (and its ground has recorded consent),
`product_pipeline/app_publish.py` builds its bundle with the same builder as
`scripts/export_match_bundle.py` (`product_pipeline/app_bundle.py`) and writes it to an R2 bucket
bound to the app as `MATCHES`.

- **The list** comes from `GET /api/matches` (`functions/api/matches.ts`, `edge/store.ts`): the
  shipped matches, then the published ones (`catalog/<match>.json`), oldest first. The app reads it
  once before it first draws (`loadCatalog` in `src/data/matches.ts`); without it (no binding yet,
  plain `npm run dev`) the shipped matches are the list. Order is when a match was played: shipped
  matches 19 Jan 2026 plus their game number, published ones their start time to the second.
- **The files** come from `GET /store/matches/<match>/runs/<run>/...` (`functions/store/[[path]].ts`),
  byte ranges straight from R2 for the footage. Each match has its folder (`matchBase`); a new run of
  a match (a re-run with players' tags) gets a new folder, and the list points at it.
- **Your match** is the one you found yourself in (`yourMatchId`). Before that, the match a link
  named (`/?match=<match>`, kept on the device) or else the newest published match: that's where
  Find yourself starts, and tagging (Player tags, below) follows. A claim only counts in the match
  it was made in, and a claim on a match taken out of the app counts as none.
- **Statuses** are the report's, as for the shipped matches: the cloud never applies the preview
  assumption, so a withheld number arrives withheld.

To see it locally, publish a run into `player-app/.store` (gitignored) and `npm run dev`: the dev
server answers `/api/matches` and `/store/` from that folder with the same `edge/store.ts`
(`scripts/local-store.ts`). Setup and the command: `docs/launch/skillytics-pro.md`, "Matches without
a deploy".

## What's in it

Five pillars, each answering one question in one glance:

| Surface | Answers | Vision doc | What it does |
|---|---|---|---|
| **Find yourself** (`/find`) | Which one is you? | MOMENT, roster `player_confirmed` | The opening ritual. "We found your game." The real Game 4 camera frame rises out of black and a floodlight sweeps across it, finding each player as it passes. Then the light is yours: players inside it resolve to full colour. Tap yourself and confirm against three real moments of that player, then tap yourself in a few more moments spread over the match (**Player tags**, below), and everything else falls dark, the camera pushes in, and a lime trail leaves your feet in the real frame. The turf then folds flat into the top-down pitch, the trail still drawing, until your whole game is laid out: "There you are." |
| **Today** (`/`) | What do I do now? | §8 Today / Your Next Edge | One edge as a headline and a pitch diagram, last match vs next match ("0 of 3 → once"), and the week as four steps: watch your story, two sessions, match day. The next step is lit; each has one button. |
| **My Game** (`/game`, `/game/game4`) | What happened? | §9 Match Story | Three blocks, each fact once. **Watch**: your story (the big tile, the real match frame, new until watched), **your match film** (your real path drawing itself) and **the full match story** (the night scrollytelling, chapter by chapter). **Moments**: a swipeable row of cards (the turn, your busiest fifteen seconds, your fastest second, the ball spells behind your edge); a pattern that came back is one card ("Three times") that plays every instance in the real footage, and each card can be saved. **Your numbers**: one sentence in the story's own words, then where you played (heat with the share written on each band of the pitch) and your pace second by second (busiest stretch and fastest second open the footage), then top speed on the walk / jog / run / sprint scale, work rate, ground covered and strong efforts. Once you've found yourself in an earlier match, every number shows that match too (**you vs you**, never other players); until then the section asks you to find yourself in it. Held-back numbers stay held back, in one line. |
| **Train** (`/train`) | What do I practise? | §10 Development Block | **Your week**: set the next match day and the sessions spread themselves before it (rest day when there's room), shown as a day strip; move any session to another day. **Sessions** show the kit you need and the drills, each opening an animated demo. The **runner** shows the demo, a big clock, chimes and vibrates when a drill ends and keeps the screen awake; afterwards one tap for how it felt (and an optional line) goes into the **practice log**, alongside team training or kickabouts. **Match day** under the lights: the cue, your own words for it (also on the mission card), a five-minute primer. No streaks. |
| **Journey** (`/journey`, `/cut`) | Am I getting better? | §11–13 | **Proof of transfer as a loop**: the question your match asked (0 of 3), the work you've logged, the match that tests it (your planned day), the answer; the current step is lit with one button (Train for it, Set match day, Mission card). **Who you're becoming**: a few evidence-gated lines (where you play, what you do when the ball goes wide, your rhythm, when the game turns), each with its evidence; they firm up over three matches, and no role is suggested before then. Your fingerprint, **moments you kept** (saved in My Game), and **your season** (Game 4, your next match, the slots ahead) next to The Cut. |
| **Passport** (`/passport`) | Who am I as a player? | §15 | The card from skillytics.pro, filled with your match: its level (Beginner, Amateur at 10 matches, Rising at 50, Advanced at 100) and colours come only from matches on camera; its picture is where you played, built up as a contour model that gains a plate with every match; a big mark you choose (shirt number, or your initial), your signature line, and counts from your record (matches, moments kept, sessions); tilt, flip, save or send it. **Your record** (matches on camera, seconds in view, team, self-chosen position, sessions done, practice logged). **On the card you save**: switches for team, where you play, signature and numbers (numbers start off); the card counts your moments and sessions, but what's in them, and your edge, never go on it. **Your football history**: Game 4, Block 1 and its sessions, your next match. Private by default. |
| **How sure are we?** (`/how`) | Can I trust this? | trust contract | Light levels explained, this match's limits, the preview assumption. |

## Player tags

Who is who over a whole match is the pipeline's weakest part: one of its identities can be two
look-alike players, half a match each. So after "Yes, that's me" a player taps themselves in a
few moments, one per stretch of the match (`src/components/TagMoments.tsx`). Each moment is the
camera picture around the player we think is them, everyone outlined and our guess lit: they tap
themselves (the lit one, or whoever is really them) or say they're not in it, and a back-up
moment from the same stretch comes up. "Later" leaves it for a card on My Game (`/follow`).

- **The moments** come with the bundle: `tag_moments.json` and a crop per moment under `tags/`,
  written by the bundle builder (`product_pipeline/app_bundle.py`) with `product_pipeline.player_tags.select_tag_moments`
  (5 stretches, up to 2 back-ups each, clear boxes on the identity's longest tracks first).
- **A tap is a tag**: the camera, the frame index and the tapped person's box, all the
  pipeline's own (`src/data/tags.ts`). The answers stay on the device and go to the tag store,
  `PUT /api/tags/<match>` (`functions/api/tags/[match].ts`, `edge/tags.ts`): one `player_tags/1`
  file per player per match in R2, under a salted hash of the sign-in email. No photo, name or
  email. If the store can't take them, they're sent again on the next visit.
- **The next run** (`python -m product_pipeline.player_tags seeds`, then the finish with
  `--identity-seeds`) names identities after the tags. A run renumbers everyone, so the bundle
  says which run its keys belong to (`identity.run`) and who it named after their tags
  (`identity.tagged`, tag store id -> key). Your claim follows your tags to your new key; a
  claim from another run without tags is dropped, and you find yourself again
  (`resolveClaim`). Other matches (You vs you) don't ask for tags yet.

Setting up the store and using the tags: `docs/launch/skillytics-pro.md`, "Player tags".

## The arrival, in detail

`src/lib/arrival.ts` draws it frame by frame from the time since you confirmed: about
four seconds to "There you are", six and a half until the whole trail is drawn. The trail
in the camera frame and the fold use a camera-to-pitch mapping (`src/lib/homography.ts`)
fitted from the players themselves: where each one's feet are in the frame and where the
tracker put them at that second. On Game 4 it fits to under a metre for most of the
frame; the fisheye's far left edge is off by two or so, which a transition hides and
nothing measures. Without a good fit it cross-fades instead. With reduced motion it lands
straight on the finished picture.

## Your match story (`/story/game4`)

Watching it is the first step of the week on Today, and its cover leads My Game,
where the frames also appear as glance tiles. Each frame has one line, a five-word `short`
for tiles, and a short caption. The story is up to nine frames built per player by
`src/data/story.ts`:

1. Cold open
2. The game's arc (team territory)
3. Where you were, with your nearest teammate
4. Your moment
5. Your rhythm
6. The pattern
7. Your next edge
8. Your week
9. The promise

Each frame is skipped when its evidence is withheld. The pattern uses **ball position as
context only** (user-approved), e.g. "ball far, you followed; ball near, you stayed
central". It never counts touches. Your next edge, drills, mission and Proof of
Transfer baseline all come from that pattern (`src/data/edge.ts`). Game context lives
in `src/data/game.ts`. A whole match (150 s or more) reads in minutes ("24 minutes of
Sat 5 Jul."); the short samples keep their seconds.

**How it plays: cut like a film, not paged like a slideshow.** `src/data/storyScenes.ts`
stages the frames as scenes made of beats on one pitch at night
(`src/components/story/StoryStage.tsx`, a single canvas for the whole story). A tap reveals
the next beat and the picture builds on what is already there; a tap during a transition
hurries it; the left edge goes back; holding pauses. `src/lib/storyEngine.ts` runs it (tested
in `tests/story-engine.test.ts`). Each scene comes in through its own transition:

| Scene | Way in | What builds |
|---|---|---|
| Cold open | daybreak | a plain mono slate in the dark, then the floodlights flicker on and the match plays as a time-lapse with comet tails, then everyone dims and your line draws ("We found you.") |
| The game | wash | each team's colour over the ground it held, first stretch then the turn |
| Where you were | rise | your heat rising off the turf |
| Your moment | slam | one number slammed down (× your usual pace, or km/h), then the moment replayed close up |
| Your rhythm | line | your line draws while the metres climb; then the pitch lengths pile up, slowly and then all at once; then walk / jog / run / sprint |
| The ball | flaps | who had more of the ball on a split-flap board (only when the report shows the call), then each ball spell, `1 / 3`… |
| Your next edge | line | the part of the pitch it's about, marked |
| Your week | rise | the plan and its button |
| Next | portal-out | the pitch pulls back into today's dot on your line of matches ("You are here."), then the slate comes back empty for the next match, with the mission |

The counter in the top corner tells the story rather than counting pages: the match clock
in the time-lapse, your team's share in the wash, `×61` while the lengths pile up, `MATCH 02`
at the end. Words rise out of a mask one at a time (`src/components/story/StoryCopy.tsx`,
`src/styles/story.css`). Reduced motion keeps every beat and line but cuts straight to them.
The story's cover on Today and My Game shares the view-transition name `story-cover` with
the stage, so the cover grows into the story and back; switching tabs pans the way you moved
(`data-nav-dir`, set by the nav).

Dev only: `?as=p8&name=Arjun` opens the app as a player (`&match=<id>` in another match,
such as a published one in `.store`), and `/story/game4?frame=4` opens the scene telling
that frame.

## My Game in detail

- **Moments** (`src/data/moments.ts`): derived per player and gated like the story
  (no ball moments without the ball finding, no fastest second without a speed
  estimate). Ball moments use ball position only. A moment borrows a camera crop
  only if it was taken within 1.5 s of the moment. Saved moments live in
  `src/data/saved.ts`.
  `groupMoments` gathers repeats of a ball pattern into one card (your edge first,
  then time order); saving a card saves every moment in it.
- **Your numbers** (`src/components/game/Numbers.tsx`, `src/data/numbers.ts`): the
  read on top reuses the story's where and rhythm lines, so page and story agree. The
  pace strip is one bar per second for a short sample, and about 180 bars for a whole
  match (10 s each for 24 minutes, 20 s for an hour), in the pipeline's zones (walk < 2,
  jog 2–4, run 4–6, sprint > 6 m/s), a gap where the cameras lost you. Bars that average
  several seconds scale to the strip's own peak (they never get near a sprint), while
  their colours keep the zones. Top speed sits on those same boundaries, the one
  documented yardstick that needs no other player.
- **Held back for now** (`coverageWaits()` in `src/data/trust.ts`): the figures held back
  only because the cameras didn't see enough of you share one card: how much of the match
  they saw you for, and the mark each figure needs ("Ground covered from 70%"). A figure
  held back for any other reason keeps its own tile and reason. Once you've answered your
  first tap moment, the card offers the ones left (the top of My Game asks first, so the
  page never asks twice). Touches, passes and tackles, while all three are dark, are one
  quiet line instead of three rows of "Held back".

**Whole matches** (`src/data/duration.ts`): from 150 s a recording reads as a match.
Times are in minutes ("20 of the 24 minutes"), "the match" instead of "the sample",
halves are the recording split at its middle and named as such ("Last 12 min", never
"second half", which would claim the referee's half-time), and time axes tick at round
steps that fit a phone (0:30 for a sample, 5 or 15 minutes for a match). The 90-second
samples read exactly as before. The team territory animation plays a whole match as a
time-lapse of about 90 seconds, the replay's lanes draw about 400 pace bars across it, and
the match film opens on "Your 24 minutes". Team territory (`computeTerritory`) keeps one keyframe a
second on a whole match (five on a sample) and builds each player's Gaussian as a row
times a column, so a 24-minute match takes about 70 ms and 6 MB instead of 740 ms and
31 MB (a Mac with an M5 chip). A distance of a kilometre or more keeps its own unit in
words (`displayText`), so "2.27 km" is never read as 2.27 m.
- **You vs you, number by number** (`src/lib/compare.ts`): each figure next to the same
  figure from your latest match before this one, with Ghost's rules: both matches
  pass their own gates, a difference counts only at 15% or more and beyond the display
  rounding, and the words describe two games ("Busier in Game 2"), never progress.
  Never other players: their numbers mostly measure age, size, position and camera
  time, estimates are never ranked, and the contract avoids cross-team comparisons of
  youth players. On each scale the dot travels from the other match to this one.
- **Timeline** (`src/components/game/Timeline.tsx`): the replay with lanes (team
  territory, your pace, ball spells) now lives on the Living Replay only; My Game
  no longer repeats it.

## Journey in detail

- **Traits** (`src/data/journey.ts`): built only from findings and metrics that passed
  their gates (no ball trait without the ball finding, nothing from a held-back
  metric), each stating its evidence ("3 of 3 times"). The one your edge is working on
  is marked. With one match they're a first line, not a portrait: the profile firms
  up over three matches.
- **Proof loop** (`src/components/journey/ProofLoop.tsx`): reads the same plan, block
  progress and practice log as Today and Train, so finishing a session or setting a
  match day moves it on everywhere.

## Passport in detail

- **What's on the card** (`cardContent()` in `src/components/PlayerCard.tsx`) is one
  pure function used by the card on screen and the saved image, so what you see is
  what you send. Numbers are off until switched on, and only non-withheld metrics can
  appear. Choices live in `src/data/passport.ts` (the old Blue/Night/Paper style is no
  longer offered; the level sets the colours).
- **Levels** (`src/data/tiers.ts`): the website card's four levels and colours, from
  matches on camera only, and how many of the model's plates are up (`platesFor`).
- **The picture** (`src/lib/relief.ts`): the player's heat (`lib/heat.ts`) cut as a
  contour model, one plate per zone, drawn with the website card's camera (isometric,
  from a corner); the top plate is lit and marked "Most time here" once it's up. Held-back
  movement shows the pitch with no plates. In dev, `/passport?matches=60` previews a later
  level, labelled Illustrative; it is not in the production build.

## 3D pitches (`src/lib/iso.ts`)

The pitch as skillytics.pro draws it (one camera from a corner, solids shaded by the way
they face, one lit part), shared by three pictures:
- **Passport card**: the player's zones as a contour model (`src/lib/relief.ts`).
- **Where you played** (My Game): the same model with every plate of this match, rising
  when it comes into view; the far / middle / near bands lie on the pitch with their
  percentages, the main band lit, and "Cameras this side" along the near edge.
- **Match-day plan** (Today's match-day card, Train's Match day card, the mission sheet,
  `src/components/MatchDayPitch.tsx` + `src/lib/matchday.ts`): the turf, the goals and the
  mast with its two cameras switching on, the strip the edge is about lit on the ground,
  the player standing at their average position, and a dashed run into the strip
  (`runTarget`; none when they're already in it). The spot is real; the run is a
  suggestion. The saved mission card (`missionImage` in `src/lib/diagram.ts`) draws the
  same plan, finished, with a steeper camera to fill its tall panel and the player drawn
  larger than life so they read on a phone.
`src/components/IsoCanvas.tsx` sizes these canvases from a resize observer and plays
their arrival once, when first in view (finished straight away without motion).

## Living Replay (`/replay/game4`)

The real footage and the pitch on one clock. The light finds you in the footage (a
lime ring, your name, everything else dimmed a little), the same second plays on the
pitch with your trail, and the lanes underneath let you scrub the match. Wider screens
show the pitch as a broadcast-style inset you can swap with the footage; phones stack
them. Tap your trail on the pitch to jump to that moment. The camera follows you
automatically (it switches only after 0.8 s of a clearly better view), or pick one.

Every "Show me" lands here: moments in My Game, the story's moment and pattern frames,
Journey's traits and top speed. It takes `?m=` / `?ms=` (moment ids),
`?w=start-end,…&label=` (windows) or `?t=` (a second), and plays a list one clip at a
time.

**Show me what you mean** (`?edge=1`, from the edge on Today, the story's edge frame and
Train's match-day card) walks your next edge through your own moments. Each evidence
clip plays ("The ball goes to the near side. Watch where you go."), then the pitch takes
over: **What you did** draws your real path through the clip, the ball's path dotted and
the edge's band lit; **Try this once** goes back to where you were when it started and
a ghost of you makes the run (for showing for the ball: towards it, stopping about five
metres short, with the pass it opens up). The cards say it's an experiment, not a
correction, and the end card is the cue and the mission note. It moves on by itself
(a bar shows how long), Next skips ahead, and scrubbing, tapping the pitch or picking a
moment hands control back. The geometry is in `src/lib/showme.ts`; the ghost is a
direction to try, not a measured best position. With reduced motion the path and ghost
appear without animating.

`scripts/export_replay.py` writes `replay/left.mp4`, `replay/right.mp4` (1280 px,
H.264, a keyframe every half second, no audio) and `replay.json` (each player's box per
camera at 10 Hz) into `public/data/game4/`. It checks that video time equals match time
before writing. Footage of real players stays out of git; without it the replay falls
back to the pitch view.

## Match Film (`/film/game4`)

Your game as a 30–45 second vertical (9:16) video to send, from My Game ("Your match
film") or the story's last frame. It is the story cut down to its best lines over the
top-down pitch: the title (your name, the match, the month), your 90 seconds replayed
with your trail, the camera leaning in on your busiest moment, where you played as
light, your rhythm as pace bars, and the end card. Each line comes from the story, so it
passes the same trust gates, and every frame says "Estimated from two match cameras".

It's the privacy-safe version by design: no footage and no photos, so nobody else's
face is in it, and the other players are dots. It never names the venue. Switches decide
what else goes in: your name (on), numbers (off: work rate and top speed as rounded
`~` estimates), your next edge (off: it stays private unless you add it).

The preview is the film itself (`src/lib/film.ts` draws every frame from a time `t`).
**Make the video** draws each frame again at 1080 × 1920 and encodes it with the
browser's own H.264 encoder (WebCodecs, Baseline profile) into an MP4 written by
`src/lib/mp4.ts`. That takes about five seconds for a 33-second film on a laptop, and
gives a file WhatsApp, Instagram and the phone's gallery accept. Browsers without
WebCodecs record the preview in real time instead (MP4 where supported, else WebM).
Sending is a second tap, because a share sheet only opens straight after one.

## You vs you (`/ghost`)

Two of your games on one pitch: you in Game 4 in lime, and you in Game 2 as a dashed
white ghost, played on the same clock (the same clock, not the same moments: two
different games side by side). Underneath, the same questions are asked of both games
with the same rules: when the ball went to your edge's side (did you go towards it?),
the other touchline too when both games have enough of it, where you played, your work
rate, and how much the cameras saw of you. Each row carries
the weaker of the two games' lights, a difference only counts at 15% or more (the insight
contract), and the ball row has replay buttons for both games' moments.

Game 2 was played earlier the same day by the same red-bib team, so there's no training
between the games. The screen says so: this is how the same player played two different
games, never progress. The other match's time of day is never shown (the filenames'
clock is wrong about the hour).

Recognising the same player across two matches is the weakest part of the technology,
so the app never guesses. You find yourself in Game 2 with the same ritual
(`/ghost/find/game2`), and that saves a link (`src/data/links.ts`) without touching who
you are in Game 4. Inside Game 2, `LinkedIdentity` makes "you" the linked player, so Find
yourself and the Living Replay work there unchanged. The card in Journey only appears
when Game 2's bundle is on the device.

Game 2's data: 7:00–8:30 of `Tournament-ProKick-26th Jan-2026-2/Game-2` (90 seconds, both
cameras), run through the pipeline with Game 4's calibration (all five games that day
share one camera pose), ball model and settings. `npm run export:game2` and
`npm run export:replay:game2` write `public/data/game2/`. Team seeds were labelled by eye
from the run's contact sheet (red bibs vs black shirts, two keepers, three off-pitch
adults). Game 4's p8 is Game 2's p14 (same kit down to the knee sleeves); their JSON is
committed in `tests/fixtures/game2` so the comparison is tested on the real pair.

## The answer: Proof of transfer, revealed (`/proof`)

After your next match, the question your edge set is asked of it, with the same rules
that found the edge (`src/lib/proof.ts`): for "show for the ball on the near side", how
many times the ball went there and you went towards it; for the space edges, your share
of time in that part of the pitch, which has to move by 15 points to count. The reveal is
a full-screen sequence with nothing else on screen: your mission, "{next match}. We
looked for it.", then the moment on the real footage (the light finds you, the play
runs, it freezes and your path draws itself on the frame in lime: "There."), then
before and now, then a line. It says "We think we saw it" (positions are estimates) and,
when it didn't see it, "Not yet. Keep the same mission", never a grade; a match that gave
no chance, or where your movement is held back, isn't judged at all.

The trail on the footage uses a camera-to-pitch mapping fitted per camera from every
player's box around the moment against where the tracker put them
(`fitCamera` in `src/data/replay.ts`, boxes cut by the frame edge left out).

It only runs on a match played after the one that set the mission and linked like
Game 2 (`OTHER_MATCHES` entries carry `after`). There's no such match yet, so in the app
`/proof` says your next match isn't in yet, and Journey shows "The answer is in" only
once one is. To see the reveal before then, `/dev/proof` (dev builds only, absent from
production) runs it on real data with Game 2 standing in for the mission's match and
Game 4 for the next, under a banner saying it's a preview, not proof (same day, no
training between): a far-side mission (seen, on the footage), a near-side one (not yet,
three chances) and p14's real Game 2 edge (shares).

## One loop: history, blocks and Today

**Match history** (`src/data/history.ts`, catalog in `src/data/matches.ts`) is the one
place that knows your matches: every match you've found yourself in, oldest first, each
with its role to your current development block. The match that set the block is where
your edge came from; matches before it are context (You vs you), never a test, because no
training happened between them; matches after it test your mission (Proof). Journey,
Passport, The Cut, You vs you and Proof all read it, so nothing counts or picks matches
itself. "Who you're becoming" still says it's read from one match: linking another
doesn't firm a trait up until traits are actually computed across matches.

**Proof builds evidence over matches** (`src/lib/proof.ts`): one match where your mission
shows up is a first sign ("We saw a first sign. Your mission showed up in your game."),
two is "It's showing up again", three is "This is becoming part of your game", which
completes the block. A match without it after a sign says so ("It showed up before. One
match without it doesn't undo that."). After four looks without it becoming part of your
game you can keep going or think about a different edge, so a mission whose matches never
give a chance doesn't hold you forever. The reveal shows the ladder.

**Today shows one thing** (`src/data/lifecycle.ts`): the single unresolved stage, from what
you've actually done. Your game is ready (watch its story) → this is what we're working on
(Show me what you mean, or "I've got it") → next: N minutes (start the session) → match
day (your cue and mission card) → your next match is in (find yourself in it, or "I wasn't
in this one") → we looked for it → journey updated. When a new match arrives everything
else steps aside. The week underneath is where you are, not a menu. In dev builds
`?stage=proof` previews a stage you can't reach yet.

**Finding yourself in another match** is `/find/<match>`: the same ritual, inside that
match, saving a link to who you are there (`src/data/links.ts`) without touching your main
claim. A later match then goes straight to its answer; an earlier one to You vs you. "I
wasn't in this match" answers it for good, so the app stops asking and never counts it.

## Adding a match

A match processed in the cloud adds itself ([Matches the cloud publishes](#matches-the-cloud-publishes-no-deploy)).
To ship one with the app instead:

1. Run the pipeline on its clips and export the bundle and footage into
   `public/data/<id>/` (see `export:game2` and `export:replay:game2` in `package.json`).
2. Add one entry to `src/data/matches.json`: `id` (lowercase, as the folder), `title`,
   `order` (when it was played: YYYYMMDDHHMMSS, as published matches use) and `when` (how it
   relates to the first match, in words, never a time of day). The app checks the list when it
   loads and stops with a clear message if two matches share an id or an order.
3. Deploy. Players whose block began before the new match see "Your next match is in" on
   Today.

## Train in detail

- **Plan** (`src/data/plan.ts`): `planDays()` spreads open sessions over the last
  week before the match, evenly, so there's a rest day when there's room; with no
  match set, tomorrow and then every other day. The first visit writes the days
  down so "Tuesday" doesn't slide forward. Today, Train and the story's week frame
  all read the same plan (`src/data/training.ts`).
- **Drill demos** (`src/lib/drills.ts`, `src/components/DrillDemo.tsx`): each
  drill names a demo shape (wall pass, shoulder check, diagonal run, react to a
  side, half-turn, burst, chase, shuttle, ball mastery, rehearse). A shape is a
  few keyframes for the player, the ball and where the player is looking. Demos
  loop only while on screen and show one explanatory still for reduced motion.
  Every demo is visible at `/dev/drills` (dev builds only).
- **Practice log** (`src/data/log.ts`): finished sessions log themselves; how it
  felt is the player's word ("Felt natural", "Getting there", "Hard work"), never
  a score. Journey shows the work logged next to Proof of Transfer.

## Confidence becomes light

Statuses come from the pipeline, never from the app:

- `available` → **full** (Verified): real precision
- `directional` → **half** (Estimated): "about 90 m", rounded per the spec, never ranked
- `withheld` → **empty** (Held back): no number at all, just a plain reason (with the
  real coverage and gate, e.g. "we saw you for 47%… distance needs 70%")

The badge dot is literally full, half or empty, in blue by day and lime at night.

Findings follow the insight contract: nothing is built on a withheld metric,
comparisons need a 15% difference, spatial patterns need two review windows, at
most three findings, one per metric family, always in "pattern to review"
language. See `tests/`.

Pictures that sum up a player's movement (the heat map, the Journey fingerprint,
the card's texture, the story's closing trace) follow the movement map's gate:
when it is held back, they are too (`movementShown()` in `src/data/trust.ts`).

## Where the data comes from

`scripts/export_match_bundle.py` turns a run into `public/data/<match>/` with
`product_pipeline/app_bundle.py` (which the cloud uses for the matches it publishes):

- **positions**: `output/game4_prokick_90s_production_v3/field_map_timeline_polished.json`
  (trusted fused positions; gaps stay gaps; 10 Hz, decimetres)
- **metrics**: `output/game4_prokick_90s_production_v3_metricsfix/player_metrics.json`
- **statuses**: `product_pipeline.post_game_report.build_post_game_report`
  (0.4.0 gates, run unchanged); a run with its own `post_game_report.json` and no preview
  assumption (every published match) keeps that report as it is
- **imagery**: a frame and per-player crops cut from the run's own input clips
- **kits**: team names come from pixel colour in the footage, not assumptions

Internal track ids never reach the UI or the bundle's text.

### The one preview assumption

`--assume-calibration-validated` treats this run's calibration as validated.
The shipped 0.4.0 contract otherwise withholds every distance and speed for
`calibration_accuracy_unvalidated` (this v3 run used
`calibration_game4_bridged.yaml`). Game 4's pose-recovered calibration passes
held-out validation, so a re-run on it is expected to produce these directional
statuses. The assumption is recorded in the bundle and shown on `/how`. Nothing
else is upgraded, and the bundle contains no `available` status.

### What the exporter found

The kit check flagged **G7**: labelled team B (red bibs) but blue in all three
extracted moments, consistent with the pipeline's
`seeded_team_player_high_goal_zone_dwell_g7` warning and probably a bad seed in
`team_seeds.migrated.json`. The app holds that player for review instead of
asserting a team.

## Illustrative content

Only one match exists, so the season chart and The Cut preview are illustrative,
drawn differently (hollow, dashed) and labelled "not your data". Every real
number comes from Game 4.

## On the home screen

`public/manifest.webmanifest` and the icons make Add to Home Screen open full screen. The
icons are rendered from the favicon's design by `scripts/make_icons.py`
(`.vision/bin/python player-app/scripts/make_icons.py`); re-run it after changing the
favicon. The whole app sits behind Cloudflare Access, and browsers fetch a manifest without
cookies unless told to, so its `<link>` carries `crossorigin="use-credentials"`.
`theme-color` follows day and night (`useNightMode` in `src/App.tsx`).

## Not done yet

- No accounts, backend or sync: the claim, session progress, plan, practice log,
  watched stories, saved moments and passport details live in this browser's
  localStorage, kept per player (a second person who finds themselves on the same
  device starts clean). The stores in `src/data/` share state live, so the tab icons
  update as you go.
- One match. Multi-match baselines, real Proof of Transfer and The Cut need more
  captured matches.
- Footage of real players is bundled locally. Get venue, player and guardian
  consent before deploying it anywhere public.
