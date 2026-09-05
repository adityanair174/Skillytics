# Skillytics website

Static Vite website for the Skillytics product story. The root page is **The
Matchbook**, a compact, player-first landing experience that starts with the
individual's next goal rather than a generic analytics feature list.

The versions/ folder is a small design shelf. It preserves the Matchbook
direction as v1-matchbook/ and contains the newer v2-field-report/ direction,
which focuses on the physical match becoming a personal digital record. Open
/versions/ while the dev server is running to compare them.

## Design direction

The page is intentionally short and editorial. It treats a match report like a
personal post-match ritual:

- choose what you are chasing next;
- see how two sideline cameras become a useful player story;
- recognize the kind of player you are trying to become;
- join the early pilot.

The goal picker is a real interaction. It swaps the copy, accent color, sample
metrics, and player passport goal for three different motivations. The replay
window uses a small CSS pitch animation alongside one real pipeline-output
image from the tracked development run. Sample numbers are labelled as sample
data and the pilot limitations remain visible.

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

## Main files

- `index.html` — semantic page structure and product copy
- `src/styles/main.css` — Matchbook visual system, responsive layout, and reduced-motion behavior
- `src/main.js` — navigation, goal picker, replay, reveal, and footer wiring
- `public/assets/media/global_overlay_0300.jpg` — real development-run output used as proof context

The older canvas and liquid-glass modules remain in `src/modules/` as prior
experiments and are not part of the current page entrypoint.

## Interaction and accessibility notes

- The goal picker is a tablist with keyboard arrow-key support and a focusable panel.
- The mobile navigation exposes its expanded state and closes with `Escape`.
- The sample replay can be paused and respects `prefers-reduced-motion`.
- The page is usable without JavaScript: reveal content remains visible and the core links still work.

Website directions:

- versions/ — preserved and experimental website directions; see versions/README.md
