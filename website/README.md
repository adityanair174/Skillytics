# Skillytics website

Static Vite website for the Skillytics product story. The root page is **V7 — Your
game stays**, and it is the page that goes live at skillytics.pro. The V6 page it
replaced ("Your next chapter") is kept on the shelf as `versions/v6-your-next-chapter/`,
and the Matchbook before it as `versions/v1-matchbook/`.

The versions/ folder is a small design shelf of past and experimental directions.
Open /versions/ while the dev server is running to compare them.

## Design direction

The page is six moments. The four-beat floodlight hero asks *How good can you still
become?* "Every week" shows an ordinary game fading away: *Your game shouldn't.* A
real pilot match is replayed from above as you scroll (47 seconds of tracking from
`public/data/territory_hero.json`, players as dots, no ball because its track is too
noisy), until one player's path is all that's left. "The next game" plays three small
pitches: see one thing, try it once, see it show up. "Your card" fills in from Match 01
to 20: the zones where that same player spent their time (`public/data/player_portrait.json`)
fill in ring by ring as you scroll, until their busiest spot is marked. It shows zones,
not their track, and only earns its name at Match 12. Then the early-pilot invitation,
the FAQ and the closing line.

Product truth stays visible: the replay and the card's movement are real and say so;
the three pitches and the card's twenty matches are labelled illustrations. There is no
AI-generated imagery. The FAQ says what is true today (invite-only pilot, consent
first, removal on request) and matches `privacy.html`. The early-access form prepares
an email draft to `nairaditya281994@gmail.com` (`CONTACT_EMAIL` in
`src/modules/enquiry.js`) with the visitor's name and city. The visitor must send the
email from their mail app; the website does not claim the enquiry has been submitted.

The header and footer link players to the app sign-in at app.skillytics.pro
(`skillytics.pro/login` redirects there too).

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
- `src/styles/main.css` — the visual system; the home page's own rules start at "Home page (V7)"
- `src/main.js` — wires the moments up, the scroll progress bar and the reveals
- `src/modules/story.js`, `nav.js`, `territory.js` — the four-beat hero, header and menu with the FAQ, and the hero pitch canvas
- `src/modules/scenes.js`, `timeline.js` — pinned, scroll-driven scenes and their maths
- `src/modules/every-week.js`, `match.js`, `replay.js` — "Every week" and the real-match replay
- `src/modules/next-step.js` — the three animated pitches
- `src/modules/card.js`, `contours.js` — the player card, its contour art and the PNG save
- `src/modules/enquiry.js` — the early-pilot email draft and copy fallback

The other modules in `src/modules/` are earlier experiments and are not imported by the page.

## Interaction and accessibility notes

- The mobile navigation exposes its expanded state, closes with `Escape`, and returns focus to the menu button.
- The Match buttons on the card and "Play it again" are real buttons; the Match buttons scroll to their stage.
- Without motion (`prefers-reduced-motion`), the pinned scenes sit still and show their last frame.
- Arrows are drawn (inline SVG), never the ↗ / ↘ characters, which iPhones show as emoji.
- On touch screens the page drops what makes phone scrolling stutter: the frosted header, blurred hero text, blend layers over the hero, and canvas blur glows. The hero background draws at 1x, at most 30 times a second, and holds still while you scroll. Scroll frames never read the layout.
- The FAQ uses native disclosures, and a skip link jumps past the hero.

Website directions:

- versions/ — preserved and experimental website directions; see versions/README.md
