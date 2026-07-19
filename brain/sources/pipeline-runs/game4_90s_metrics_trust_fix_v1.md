---
type: source
title: 'Offline Re-measure: Game4 90s Metrics Trust Fix V1'
slug: game4_90s_metrics_trust_fix_v1
tags:
- skillytics
- pipeline-run
- offline-remeasure
- player-metrics
- sustained-speed
- leaderboard-trust
run_slug: game4_90s_metrics_trust_fix_v1
manifest_source_path: output/game4_prokick_90s_production_v3_metricsfix/run_manifest.json
output_dir: output/game4_prokick_90s_production_v3_metricsfix
created_at_utc: '2026-07-19T11:45:00+00:00'
---

# Executive Summary

Offline re-measure of `game4_prokick_90s_production_v3` through the metric trust
fixes (`player-metrics` commit `d5384e0`), plus the first end-to-end V2 report
generated with the sustained-speed gate flipped to directional. No detector,
tracker, calibration, or ball artifacts were rerun; only the metric and visual
layers were recomputed from `field_map_timeline_polished.json`.

## What changed upstream

- Sustained top speed: best 1s net-displacement (chord) window over
  fully-observed steps only (interpolated + speed-clamped steps excluded),
  report cap 9.5 m/s with `top_speed_capped` flag.
- Acceleration: 0.5s chord-speed derivative, capped +/-10 m/s2 with
  `accel_capped` flag; `accel/decel_efforts_count` (>=2.5 m/s2 for >=0.4s).
- Speed zones classified by centered chord speed (bands still sum to
  `distance_m`).
- Leaderboards restricted to confirmed team players with >=30s observed time;
  exclusions counted in the manifest and declared in chart subtitles.
- New fields: `sustained_top_speed_mps`, `distance_per_min_m`,
  `observed_time_s`; new work-rate (m/min) leaderboard.

## Results (old v3 -> recomputed)

| Metric | v3 shipped | Recomputed |
|---|---|---|
| Top speed | 6 identities pinned at the 11.0 m/s clamp | 3.38-5.06 m/s sustained, 0 cap hits |
| Max accel | 17-62 m/s2 | <=10 m/s2 (10 players flagged capped) |
| Sprint distance G:7 | 12.05 m | 0.62 m |
| Distance board | keeper #1, referee #5, unassigned #3 | 7 team players, 12 hidden identities declared |
| Work rate | - | 39.5-76.9 m/min |

`distance_clamp_events_total` unchanged at 63 (identity switches; excluded from
sustained windows by construction). Trusted identities: 8 of 20; charted: 7
(G:1 hidden - only 8.2s observed).

## V2 report gate flip

`post_game_report.py` (imported from the codex working tree, adapted) now
accepts `sustained_top_speed_mps` as the robust speed statistic; raw-peak clamp
saturation no longer suppresses the metric (clamped steps cannot reach the
sustained window), only the metric's own 9.5 cap does. Payload key renamed
`sustained_speed_p95` -> `sustained_top_speed`. Result on this bundle:
`sustained_speed` = **directional** (reasons: production_readiness_failed,
projection_support_incomplete, distance_speed_clamps_present) with per-player
values 3.38-5.06 m/s; touches/possession/passing remain suppressed. Full JSON:
`output/game4_prokick_90s_production_v3_metricsfix/post_game_report_v2.json`.

## Reproduce

```bash
# metrics + visuals: see scratch script pattern; canonical path is a run with
# the committed distance_metrics/analytics_visuals code.
PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.post_game_report \
  --run-dir output/game4_prokick_90s_production_v3_metricsfix \
  --out output/game4_prokick_90s_production_v3_metricsfix/post_game_report_v2.json
```

## Follow-ups

- Team A seed coverage is the next chartable-player lever (3,130 vs 9,774
  labeled points; G:9 at 101m unassigned with 0.039 margin).
- `accel_capped_players_total=10` says residual identity noise still touches
  the accel cap; effort counts are the consumer-safe stat.
- Keeper-specific card instead of leaderboard inclusion.
