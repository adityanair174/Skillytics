# V3 — FLOODLIGHT

Story-first homepage direction. Built around one image: the single bad
floodlight on every park pitch — the thing that decides whether a game is
merely happening or actually *visible*.

Positioning shift: sells the transformation (being seen) rather than the
artifact (a heatmap). Retires the lime/cyan palette and the glassmorphism of
[`archive-2026-07-12-liquid-glass`](../archive-2026-07-12-liquid-glass/).

`FLOODLIGHT.md` in this folder is the full 648-line creative direction and is
the source of truth for the concept. It was previously stranded on the
`website/floodlight-direction` branch, separate from this implementation.

Implementation notes:

- adds `src/modules/story.js` (hero readout that advances through thoughts)
- reworks `src/modules/nav.js` for mobile focus restoration
- ships `tests/nav.test.js` and `tests/story.test.js` — 3 tests, passing

Preview from the website root at `/versions/v3-floodlight/`.

Provenance: implemented 2026-08-09 in the `feature/skillytics-glass-website`
worktree and left uncommitted there. Snapshotted here 2026-09-05 so the work
lives in git alongside every other direction.
