# Skillytics website

Static Vite website for the Skillytics product story. The root page is **V8 — Find
yourself in the game**, and it is the page that goes live at skillytics.pro. The V7 page
it replaced ("Your game stays") is kept on the shelf as `versions/v7-your-game-stays/`,
V6 ("Your next chapter") as `versions/v6-your-next-chapter/`, and the Matchbook before
them as `versions/v1-matchbook/`.

The versions/ folder is a small design shelf of past and experimental directions.
Open /versions/ while the dev server is running to compare them.

## Design direction

The hero uses five floodlight beats: “You still think about it.” →
“How good could you have been?” → “But the game isn't over.” → “So, stop wondering
about who you could've been” → “Find out how good you can become.” The
second and final thoughts are emphasised; the longer fourth thought has smaller
responsive type. The hero spans 250svh, and reduced-motion/no-script visitors see
the final thought.
One pinned match scene (420svh, `src/find.js`) follows. *Your next game could tell
you* sits over a drawing of the pitch on match day (`src/pitch-view.js`): isometric,
looking down at 30° from a corner, with the turf, both goals and one mast at the
halfway line behind the near touchline carrying the two cameras. The players of a real
pilot match (`public/data/territory_hero.json`, no ball because its track is too noisy)
stand on it and play on their own, in real time, until the visitor scrolls; scroll then
takes over the match clock from wherever it got to. The drawing follows the rules of
the “Anatomy” explainer figures: one camera, solids shaded by the way they face the
light, one lit part (the cameras while they film, later the player you pick) and no
words inside the drawing. In Play the cameras light up and each shows the half it
films; in Your match the camera rises until it looks straight down, the goals and mast
fall away and every player shortens into a dot. That overhead view is exactly the
match view (`fitPitch`), so the dots visitors choose from are the players they just
watched. The match steps are Play, Your match, Find yourself, Your movement, One thing
to try and Next game, using the supplied headlines and supporting copy. The match holds
while visitors choose a dot or ask for an example; the selected player's path draws,
smoothed and broken where tracking lost them. The run and passes are an illustrated
example on the same pitch, labelled “Run into space” and “Ball back.” For Next game the
camera comes back down to match day: the cameras film again (“Filming · next game”) and
the pass, the run and the ball back play out with the players standing on the pitch, so
the story ends where it began.

A short dusk band (24–48px) hands over to “Every match adds to your card”: the card
pins (360svh) and scroll takes it through Beginner, Amateur, Rising and Advanced
(Match 01, 10, 50+, 100+), with the real zones of that same player
(`public/data/player_portrait.json`) built up as a contour model (`src/card-relief.js`):
one plate per zone, stacked like a topographic model on a small night pitch, rising a
plate at a time as the matches add up, until the top plate, where they spent most time,
is lit and marked. The view lowers and turns slowly as the model grows, and on desktop
it turns with the pointer as the card leans. The shelved V7 keeps the flat map. Then “The world may not
know your name. Yet.”, the early-pilot invitation and the FAQ.

The two bottom captions have been removed from the match scene. The FAQ
still explains that the tracked movement is from a pilot match and that the
pass-and-run example and card progression are illustrations. There is no
match footage (the pilot footage includes under-18s), no AI-generated imagery, no
cities, no notifications and no "we recognised you": the visitor picks themselves. The
FAQ says what is true today (invite-only pilot, consent first, removal on request) and
matches `privacy.html`. The early-access form prepares an email draft to
`nairaditya281994@gmail.com` (`CONTACT_EMAIL` in `src/modules/enquiry.js`) with the
visitor's name and city. The visitor must send the email from their mail app; the
website does not claim the enquiry has been submitted.

The header and footer link players to the app sign-in at app.skillytics.pro
(`skillytics.pro/login` redirects there too).

## Football entrance

The homepage opens with an original particle football inspired by the formation,
rotation and fade in the supplied Stratix Cup screen recording. Ivory particles
gather into a spherical 32-panel ball with quiet lime seams, then fade into the
existing hero after about 3.5 seconds. This is a brief brand entrance, not a fake
loading percentage. No model, image asset or additional dependency is downloaded.

`src/modules/football-geometry.js` builds a truncated icosahedron and samples its
curved panels. `src/modules/football-intro.js` renders the particles on a canvas;
`src/styles/football-intro.css` styles the opening screen. A small inline bootstrap
in `index.html` opens a native modal before the main bundle paints. Skip and Escape
work immediately, and an independent 4.5-second timeout releases the page if the
bundle fails. The animation is bypassed for reduced motion and direct section links.
The canvas caps device pixel ratio at 2 and uses fewer particles below 600px.
Animation frames and listeners stop when the screen closes. The preserved versions
and the consumer app do not use this entrance.

Validate with `npm test` and `npm run build:site`, then reload `/` in the browser to
inspect formation, the hero handoff and Skip. Check a desktop viewport and a narrow
phone viewport, Escape, and a direct link such as `/#find`. Geometry tests verify
the closed 12-pentagon / 20-hexagon surface and finite unit-sphere samples. Entry
tests exercise the missing-bundle timeout, immediate exits and motion/link bypasses.

## Local development

```bash
cd website
npm install
npm run dev
```

Production build:

```bash
npm run build
```

Tests:

```bash
npm test
```

Going live (Cloudflare Pages; one-time setup in `docs/launch/skillytics-pro.md`):

```bash
npm run deploy   # builds the homepage alone (vite.site.config.js) and uploads it
```

The live build leaves out the `versions/` shelf, which stays a local tool.

## Main files

- `index.html` — semantic page structure and product copy
- `src/styles/main.css` — the shared visual system; `src/styles/v8.css` — the V8 page on top of it (the find scene, the dusk band, the card's surface and tiers)
- `src/main.js` — wires the hero, the scenes, the card and the reveals
- `src/find.js`, `src/find-model.js` — the "Find yourself in the game" scene and its pure maths (steps, freeze frame, path smoothing, the next-match geometry)
- `src/pitch-view.js` — the scene's camera (isometric, rising to overhead, landing on `fitPitch`) and the match-day drawing's geometry (turf, goals, the camera mast and what each camera films)
- `src/card-stages.js` — the card's four tiers and their colours
- `src/card-relief.js` — the card's picture as a contour model: plates, walls, how they rise, the card's camera
- `src/modules/story.js`, `nav.js`, `territory.js` — the four-beat hero, header and menu with the FAQ, and the hero pitch canvas
- `src/modules/scenes.js`, `timeline.js` — pinned and scroll-through scenes and their maths
- `src/modules/replay.js` — tracks, positions and the pitch fit for the real match
- `src/modules/card.js`, `contours.js` — the player card and its contour art
- `src/modules/enquiry.js` — the early-pilot email draft and copy fallback

`every-week.js`, `match.js` and `next-step.js` are used only by the V7 page on the
shelf. The other modules in `src/modules/` are earlier experiments and are not imported
by the page.

## Interaction and accessibility notes

- The homepage has the same stadium menu on desktop and mobile. Its small entrance
  gates open and four individual navigation tickets unroll from the actual entrance
  into their positions with a shallow fold and 70ms spacing. The gates open in
  420ms; the links unfold smoothly in 540ms, with no overshoot. The menu has no
  decorative pitch header or tagline. Escape, outside click and
  focus leaving the header close it; Arrow Down opens it and focuses the first
  link. Closed links are inert. Three quiet floodlight pulses invite a first
  opening, starting after seven seconds; opening stops them for the browser session.
- Buttons, primary links and FAQ disclosures give a visible 640ms football kick.
  The original 23px ball stays fully visible through a short wind-up, spinning
  flight and one soft landing bounce, then fades. A small ring marks the strike.
  Navigation never waits for it. Feedback uses SVG and the browser animation API,
  caps concurrent kicks at two, cleans itself up, and works inside the enquiry
  dialog. Reduced motion disables kicks and the menu nudge, and opens the menu
  immediately. These interactions are included in the production homepage.
  Sources: `src/modules/microinteractions.js`, `src/styles/microinteractions.css`
  and `src/modules/nav.js`.
- Finding yourself works with a tap, a click or "Show me an example"; only a player the visitor chose is labelled "THAT’S ME".
- A first visit on a phone always shows the next thing to do: the hero says “Swipe up to
  begin” on touch screens (and steps aside once you do), the match story shows its six steps
  as a bar along the bottom (below 900px), the players' rings pulse while nobody is chosen,
  and once the hero's own button has scrolled away the header offers Join
  (`.nav-join`, `html.past-hero` from `nav.js`).
- On a phone held upright the match view always stands the pitch upright (`uprightFor` in
  `pitch-view.js`): Chrome on iPhone keeps a bar at the top and the bottom, and the shorter
  screen used to tip the pitch onto its side. Below 720px of height the step words are tighter
  so the pitch keeps its size.
- Without motion (`prefers-reduced-motion`), the pinned scenes sit still and show their last frame.
- Arrows are drawn (inline SVG), never the ↗ / ↘ characters, which iPhones show as emoji.
- On touch screens the page drops what makes phone scrolling stutter: the frosted header, blurred hero text, blend layers over the hero, canvas blur glows, the frosted panels over the match and the card's moving blur and glow (held still instead). The hero background draws at 1x, at most 30 times a second, and keeps moving while you scroll. Scroll frames never read the layout.
- The FAQ uses native disclosures, and a skip link jumps past the hero.

Website directions:

- versions/ — preserved and experimental website directions; see versions/README.md
