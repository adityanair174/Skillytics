# Skillytics website

Static Vite website for the Skillytics product story — a mass-market pitch
("See the game you actually played") built on a liquid-glass visual system.

## Design direction

The interface uses real Skillytics development artifacts inside a liquid-glass
visual system inspired by [LiquidGlass OSS](https://gitlab.com/ogtirth/liquidglass-oss),
implemented natively instead of importing the React/WebGL library:

- **Refraction** — Chromium gets true edge refraction via an SVG displacement
  map inside `backdrop-filter: url(#liquid-lens)` (gated by the `lens-on`
  class); other engines fall back to plain blur + saturation.
- **Specular light** — gradient bevels, inset highlights, and a
  pointer-tracked sheen on every `[data-glass]` surface.
- **Living data** — a canvas replay engine (`src/modules/pitch.js`) renders
  stored tracking output as a live minimap with replay, trails, and a
  progressively building heatmap (float-grid gaussian accumulation,
  max-normalized LUT colorization).

The content deliberately distinguishes stored development-run evidence from
guaranteed product performance. The site does not claim real-time processing
or professional-grade coverage.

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

## Main files

- `index.html` — semantic page structure, content, and the SVG lens filters
- `src/styles/main.css` — liquid-glass design system, responsive layout, and
  reduced-motion behavior
- `src/main.js` — page wiring (scenes, tabs, leaderboard, proof switcher)
- `src/modules/pitch.js` — canvas replay/trails/heatmap engine
- `src/modules/glass.js` — refraction gate, pointer sheen, hero tilt
- `src/modules/reveals.js` — scroll reveals and count-up numbers
- `src/modules/nav.js` — header, mobile menu, FAQ accordion
- `src/modules/site-data.js` — stored run numbers and the synthetic timeline
- `public/assets/media/` — tracked match and calibration evidence used by the page

`design-backup-2026-07-12/` holds the previous (pre-liquid-glass) design.

## Interaction and accessibility notes

- Replay/trails/heatmap and camera/field-map switchers are proper tab groups.
- The mobile navigation exposes its expanded state and closes with `Escape`.
- Canvas scenes pause when off-screen and render a static frame under
  `prefers-reduced-motion`; all other motion is disabled there too.
- Glass surfaces degrade gracefully when backdrop filtering is unavailable.
