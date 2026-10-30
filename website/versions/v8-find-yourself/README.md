# V8: Find yourself in the game

**The first cut.** This is V8 as it stood on the shelf before it became the root page on
5 October 2026. The live page has moved on since: the next-match moment is drawn on the
same pitch rather than an overlay, the paths are smoothed, and a dusk band and textured
surface lead into the card. See `website/README.md` for the live page.

A homepage candidate on the shelf (never published by `npm run deploy`). It answers the
hero's question with the product loop, in one pinned scene, instead of separate sections.

## The page

1. **Hero:** visually unchanged from the live page: "How good can you still become?"
   The real-match canvas keeps moving while the page scrolls, renders its soft colour
   field in one pass and caps the desktop backing canvas at 1.5x for steadier motion.
   The second button reads "See how it works" and goes to the scene.
2. **Find yourself in the game** (`src/find.js`, `src/find-model.js`): one pitch that
   changes as you scroll (420svh), using the real pilot tracking in
   `/data/territory_hero.json`:
   - "Your next game could tell you."
   - **01 Play:** the match plays, with players as dots. "Play at a Skillytics partner
     turf. Two cameras capture the match. Nothing to wear. Just play."
   - **02 Open Skillytics:** a compact match-ready card bridges the filmed game to the
     app. "After the whistle, open Skillytics. Your game is waiting."
   - **03 Find yourself:** the match holds on its busiest moment. "Which player were
     you?" A persistent cue tells visitors to tap or click a player dot; hover previews
     "THIS PLAYER?" and a click confirms "THAT'S ME". "Show me an example" and passive
     scrolling follow the old replay player (gid 9) as an explicitly labelled example.
   - **04 See your game:** everyone else steps back and your path draws itself, broken
     where tracking lost you. "You left everything on the pitch. Now you can see it."
   - **05 One thing to try** and **06 See it show up:** an illustration over the dimmed
     pitch, driven by the scroll: the run to try, then pass, run, ball back, "There."
     "Match 1 shows you your game. Match 2 shows you whether it changed."
   - On desktop, each beat is composed as a left-hand copy rail beside a large
     right-hand pitch. Phones retain the pitch-first vertical sequence.
3. **Your card:** the live page's real pilot zones, presented as four player-controlled
   levels: Beginner at Match 01, Amateur at Match 10, Rising at Match 50+ and Advanced
   at Match 100+. The section pins for 360svh and scroll blends the card through
   graphite, moss, electric blue and champion gold while its tier, copy and numbers
   advance. The card earns its playing identity at the Rising level. V8 has no click or
   download action.
4. **The first generation:** "For everyone who still has something left to find in their
   game." / "The world may not know your name. Yet." / Join the early pilot.
5. The FAQ, footer and enquiry dialog, as on the live page.

## What it doesn't claim

There are no cities and no "find a pitch" (no pitch can be booked yet), no push
notification, and no "we recognised you": you pick yourself, as in the app. There is no
match footage: the pilot footage includes under-18s, and their consent covers invited
players in the app, not a public page. The steps that aren't the real match say
"Illustrative example. In the pilot, it comes from your own match."

## Built on the live page

`src/main.js` imports the live page's stylesheet and modules (`../../../src/...`: hero,
nav, card, enquiry, scenes, replay, contours) and adds `find.js` and `styles/v8.css`.
To promote V8: move `index.html`, `src/main.js`, `src/find*.js` and `styles/v8.css` into
the root (fixing the import paths), drop the `noindex` meta, retire the modules only V7
uses (`every-week.js`, `match.js`, `next-step.js`), and move `tests/find.test.js` to the
root tests.

## Length

The pilot invitation starts at about screen 7.3 at 1280×800, and about 7.7 on a 375×667
phone (live V7: 11.3; V6: 8.9).

Preview: `npm run dev` in `website/`, then `/versions/v8-find-yourself/`.
