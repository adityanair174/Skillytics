# Skillytics website

Static Vite website for the Skillytics product story. The root page is **V6 —
Your next chapter**, promoted from `versions/v6-player-in-progress/`, and it is
the page that goes live at skillytics.pro. The Matchbook it replaced is kept as
`versions/v1-matchbook/`.

The versions/ folder is a small design shelf. It preserves the Matchbook
direction as v1-matchbook/ and contains the newer v2-field-report/ direction,
which focuses on the physical match becoming a personal digital record. Open
/versions/ while the dev server is running to compare them.

## Design direction

Core line: *You leave everything on the pitch. Take your story with you.* The
four-beat floodlight hero leads into a night-pitch campaign image, a comparison
of real development-run images (frame 0300), an illustrative player card, a
player-first recognition story and an early-access invitation.

Product truth stays visible: the player card and its numbers are illustrative,
the comparison images are development outputs rather than a validated player
report, and the campaign photograph (`home-campaign.jpg`) is AI-generated. The
early-access form prepares an email draft to `nairaditya281994@gmail.com` with
the visitor's name and city. The visitor must send the email from their mail
app; the website does not claim the enquiry has already been submitted.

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
- `src/styles/main.css` — the V6 visual system, responsive layout, and reduced-motion behavior
- `src/main.js` — scroll progress, image comparison, player card states and PNG save, and the invitation dialog
- `src/modules/story.js`, `nav.js`, `territory.js` — the four-beat hero, header and menu with the FAQ, and the hero pitch canvas (`public/data/territory_hero.json`)
- `public/assets/media/home-campaign.jpg` — the AI-generated campaign image
- `public/assets/media/global_overlay_0300.jpg`, `field_map_overlay_0300.jpg` — real development-run outputs for the comparison

The other modules in `src/modules/` are earlier experiments and are not imported by the page.

## Interaction and accessibility notes

- The mobile navigation exposes its expanded state, closes with `Escape`, and returns focus to the menu button.
- The image comparison is a keyboard-accessible range input.
- The FAQ uses native disclosures, and a skip link jumps past the hero.
- Motion respects `prefers-reduced-motion`.

Website directions:

- versions/ — preserved and experimental website directions; see versions/README.md
