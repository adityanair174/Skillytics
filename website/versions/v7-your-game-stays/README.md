# V7: Your game stays

Shelf version, never published by `npm run deploy`. Same design system as the live
V6 (Space Grotesk / Manrope / DM Mono, ink #080b09, paper #eeeee5, lime #cbfa73,
olive #657d3d).

## The page, in six moments

1. **Hero**: unchanged from the live page (copied `story.js`, `territory.js`).
2. **Every week** (`every-week.js`): pinned; lines of an ordinary game appear, then fade
   with a faint real match frame, leaving "Your game shouldn't disappear."
3. **A real match** (`match.js`, `replay.js`): pinned canvas; 47 s of real pilot tracking
   (`/data/territory_hero.json`, gid 9, keyframes 1 to 142, unbroken) played by scrolling.
   Every player appears, one is picked out, their path stays. No ball: its track in that
   export is too noisy. Caption: "Real tracking from a pilot match, shown as dots".
4. **The next step** (`next-step.js`): not pinned; three small night pitches (SVG) that
   each play their moment as they come into view, one after another: see one thing (you
   pass and stay) → try it once (the run into space, drawn as a dashed arrow) → see it
   show up (pass, run, the ball back, "There."). The markup is the last frame, so it
   reads the same without motion; "Play it again" replays what's on screen. "Match 1
   shows you your game. Match 2 shows you whether it changed." Label: "Illustrative
   example. In the pilot, it comes from your own match."
5. **Your card** (`card.js`, `contours.js`): pinned; a trading card that fills in from
   Match 01 to 20. Its picture is real: gid 9's heat (`/data/player_portrait.json`) drawn
   as contour rings, more each stage like a map being surveyed, under the path from the
   replay. It says "Still finding out." until Match 12, when it earns "The box-to-box
   runner". Big outlined 07, Aditya · No. 7, three counts (matches, moments kept,
   milestones), progress pips, barcode; the foil frame brightens each stage and a light
   band follows the pointer (drifts on touch at Match 20); a "20 matches" stamp at the
   end. "Keep this card" saves the same design as a PNG. Label: "Illustrative card,
   drawn from a real pilot player's movement."
6. **Join + FAQ + closing line**: same enquiry dialog as live (`enquiry.js`
   from root `main.js`); five FAQ answers that match the privacy page and the live app
   (invite-only pilot, one-time code sign-in, consent first, removal on request) plus
   V6's "chasing a professional career" answer; closing "The world may not know your
   name. Yet."

No AI image, no development footage, no invented numbers or cities.

## Status (4 October 2026)

Complete: all six moments, the copied hero, real-match replay, interactive next step,
progressive card and PNG download, enquiry dialog, FAQ, closing line, page/replay tests,
and the V7 shelf entry. The full 28-test website suite and production build pass.
Browser checks pass at 375 × 812 and 1440 × 900 with no console errors; the hero,
replay, card, mobile navigation and enquiry dialog were inspected directly.

Review fixes, later on 4 October (31 tests):

- The Match and step buttons scroll to their stage. Before, they set it directly and
  the next scroll put it back (`goToStage` in `scenes.js`).
- On phones, honesty labels are at least 12px and tap targets at least 44px, the
  floors the live site keeps. Short phones (up to 830px and 760px tall) get a more
  compact card and next step, so the labels stay on screen.
- The card's match count no longer sits under the card at around 1024px wide.
- Inactive steps dim their picture, not their words. The step buttons stay buttons for
  screen readers (no `role="listitem"`).
- The ghost dots use the data's team numbers (1, 2), are quieter, and fade as "Then
  the game disappears" arrives.

Then (34 tests):

- Shorter: the pinned scenes are 210 / 360 / 250svh (phones 210 / 340 / 260) and the
  next step isn't pinned. At 1024 × 768 the page is 13.9 screens and the enquiry section
  starts at screen 11.3 (it was 19.6 and 17; the live page is 10.6 and 8.9). A test keeps
  the pinned total within budget.
- The next step is redrawn as three animated pitches (above).
- The card earns its name at Match 12.

Before promoting V7 to the root page: replace the `@import` of the live stylesheet in
`src/styles/main.css` with its own copy, and drop the `noindex` meta.

Preview: `npm run dev` in `website/`, then `/versions/v7-your-game-stays/`.
