# Post-game Report V2 Prototype

Additive, player-first static prototype for a confidence-aware Skillytics post-game report.
It does not modify the canonical pipeline, existing web tools, or generated run artifacts.

## Preview locally

From the repository root:

```bash
python3 -m http.server 8080 --directory product_pipeline/web/post_game_report_v2
```

Then open `http://localhost:8080`.

The page starts with a bundled Game4 V3 demonstration for tracker G:7. `Player 7`
is explicitly a demo label; the real-world player identity is not confirmed.

## Load a generated report

Generate the conservative V2 JSON contract from an existing run:

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.post_game_report \
  --run-dir output/game4_prokick_90s_production_v3 \
  --out /tmp/game4_post_game_report_v2.json
```

Open **Preview a generated report**, then choose or drop the JSON file. The file
is parsed locally in the browser and is not uploaded. The loader accepts the
top-level `post_game_report_v2` contract produced by the command, or the bundled
UI sample contract.

The current Python contract references a companion heatmap artifact but does not
embed field coordinates. When a generated JSON is loaded, the prototype renders
the player, metric eligibility, insights, and release decisions, while leaving
the canvas pitch empty rather than inventing a movement pattern. The bundled
sample demonstrates the intended canvas heatmap treatment.

The loader also honors `report_scope.sharing_allowed`. The current contract is
an operator preview, so the header clearly keeps customer sharing disabled and
shows the contract's explanation.

## Confidence language

- **Available**: passed the available release checks (statistical trust only —
  report visibility is governed separately by `report_scope.visibility`).
- **Directional**: useful for review, not an exact benchmark or causal claim.
- **Withheld**: hidden until quality improves; the JSON carries operator
  `reason_codes` plus a plain-language `user_message` for players.

The loader accepts both this vocabulary (`post_game_report/0.3.0`) and the
legacy `publish`/`suppressed` statuses from 0.1-0.2 JSONs.

For Game4 V3, movement, distance, work-rate, sustained-speed, and speed-zone
patterns are directional; touches, possession, and passing are suppressed. The
prototype therefore does not publish a possession split, pass-completion rate,
passing network, or raw maximum-speed claim.

Since `post_game_report/0.2.0`, each player's metrics also carry per-player
statuses and reason codes: coverage-gated metrics (heatmap 40%, distance and
speed zones 70%, work rate and effort counts 60%, sustained speed 40% plus a
minimum of fully-observed window time) are withheld for low-coverage players,
and any value that hit a report cap is withheld with the cap event recorded.
The metric strip shows tracking coverage, observed distance, work rate,
sustained speed, and strong-acceleration counts with their own status chips.

## Files

- `index.html` — semantic report structure, tabs, JSON loader, and empty states.
- `styles.css` — responsive visual system and accessibility states.
- `app.js` — safe DOM rendering, generator-schema adapter, tabs, loader, and canvas pitch/heatmap.
- `sample-report.js` — realistic Game4 V3 fallback content and directional heat-density points.

## Implementation boundaries

- Vanilla HTML, CSS, and JavaScript; no build step or runtime dependency.
- Heatmap and pitch are rendered with Canvas 2D; no SVG is used.
- Loaded JSON text is written with `textContent`; report data is never injected as HTML.
- Team analysis remains accessible as an explanatory locked tab when release checks fail.
- Keyboard tab navigation, focus treatment, status text, reduced-motion handling, and
  touch-sized controls are included.
- The report is a local prototype and is not connected to authentication, video playback,
  roster identity, persistence, or deployment.
