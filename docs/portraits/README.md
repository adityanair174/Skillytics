# Data Portraits

Self-contained HTML showcase artifacts generated from run
`output/game4_prokick_90s_production_v4` (90s game4 clip, 2026-07-12).
Open directly in any browser — no server needed.

- `territory_portrait.html` — animated team territory blankets, possession-front
  seam, player/ball motion, momentum pulse. Territory is computed from continuous
  fused player positions (not event proxies).
- `player_metrics_portrait.html` — per-player occupancy heatmaps, work-rate maps
  (run/sprint bursts drawn where they happened), speed-zone splits, stat lines.

Regenerate for any run:

```
.vision/bin/python product_pipeline/scripts/export_territory_portrait.py --run-dir output/<run>
.vision/bin/python product_pipeline/scripts/export_player_metrics_portrait.py --run-dir output/<run>
```

Templates live in `product_pipeline/src/product_pipeline/assets/`.
