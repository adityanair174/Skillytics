---
type: concept
title: Team Identification
slug: wiki/core/team-identification
tags:
- skillytics
- wiki
- core
- workflow
- canonical
wiki_title: Team Identification
wiki_page_type: workflow
wiki_status: canonical
wiki_updated: 2026-04-17
wiki_summary: Seeded Team A / Team B identification inside the canonical product run, including operator seeding, analytics gating, and output artifacts.
wiki_source_paths:
- product_pipeline/src/product_pipeline/team_detection.py
- product_pipeline/src/product_pipeline/seed_thumbnails.py
- product_pipeline/src/product_pipeline/run_game.py
- product_pipeline/src/product_pipeline/report_export.py
- product_pipeline/src/product_pipeline/field_map_export.py
- product_pipeline/src/product_pipeline/overlay_export.py
- product_pipeline/src/product_pipeline/game_analytics.py
- product_pipeline/src/product_pipeline/launch_local.py
- product_pipeline/configs/pipeline.default.yaml
- product_pipeline/configs/launch.default.yaml
wiki_aliases:
- Team ID
- Seeded Team Identification
wiki_source_path: wiki/core/team-identification.md
---

# Team Identification

## What This Page Answers

This page answers how team labels now work in the canonical product run, how an operator is expected to seed a match, which labels are considered trustworthy enough for analytics, and which artifacts carry the result.

## Current Truth

The canonical team-identification path is now **seeded** and **match-local**.

- the operator provides a small JSON with exemplar global player IDs for `team_a` and `team_b`
- optional explicit IDs can also be provided for `goalkeeper` and `non_player`
- the pipeline propagates those labels across the core player set
- possession and pass analytics only use the filtered competitive labels, not every assigned label

The old unsupervised jersey-color clustering path is no longer the canonical behavior. If no seed JSON is provided, the canonical run **skips team identification entirely** instead of silently falling back to a weak heuristic.

The four possible team-role values are:

- `team_a`
- `team_b`
- `goalkeeper`
- `non_player`

These are product-internal labels. The pipeline does not infer home/away, side of play, or persistent identities across matches.

## Operator Workflow

The intended operator flow is:

1. run the canonical pipeline once to produce a normal output bundle with global player IDs
2. generate a seed contact sheet from that bundle with:
   - `python -m product_pipeline.seed_thumbnails --run <output_dir> --out <helper_dir>`
3. inspect the contact sheet and choose:
   - `2-3` outfield seeds for `team_a`
   - `2-3` outfield seeds for `team_b`
   - optional goalkeeper IDs
   - optional referee / coach / non-player IDs
   - optional holdout labels for audit only
4. save the JSON and rerun the canonical pipeline with `--team-seeds`
5. inspect `team_identification.json`, the manifest `team_identification` section, and rendered overlays before trusting downstream team analytics

The helper script writes a contact sheet where each row is one `global_player_id` with representative crops. This is the expected seed-picking interface for now.

## Inputs

### Runtime inputs

- `--team-seeds <path>`: enables seeded team identification
- `--skip-team-detection`: skips the stage entirely even if a seed path exists

The local launcher also exposes `team_seeds:` in:

- `product_pipeline/configs/launch.default.yaml`
- `product_pipeline/configs/local/launch.local.example.yaml`

### Seed JSON schema

Minimal example:

```json
{
  "match_label": "game4_prokick_90s",
  "team_a_global_ids": [1, 7, 14],
  "team_b_global_ids": [3, 12, 19],
  "goalkeeper_global_ids": [22, 30],
  "non_player_global_ids": [40, 41]
}
```

Optional holdout block:

```json
{
  "holdout_labels": {
    "team_a": [33, 45],
    "team_b": [8, 21]
  }
}
```

Validation rules:

- `team_a_global_ids` and `team_b_global_ids` must each contain at least one ID
- every listed ID must exist in `global_track_map`
- no ID may appear in more than one seed list or holdout list
- every seeded or holdout ID must have a usable appearance profile

If no seed path is passed at all, the stage returns `skipped_no_team_seeds` and the run proceeds without team labels.

## Assignment Method

### Appearance profile

For each global player, the pipeline samples torso crops from both cameras and builds one aggregated appearance profile.

Current defaults:

- up to `20` evenly spaced samples per camera
- bbox width and height must each be at least `12 px`
- detector score must be at least `0.4`
- valid appearance-mask fraction must be at least `0.15`

Each crop is normalized with grey-world color balancing, cropped to the upper torso, and encoded as:

- `24` hue bins
- `8` saturation bins
- Lab `a/b` mean + std
- Lab `L` mean + std

This matters because dark, white, or low-saturation kits often carry more useful signal in lightness/chroma than in hue alone.

Per-player embeddings are weighted means across usable crops. Larger, cleaner, higher-confidence crops contribute more.

### Core-player filter

Only the core player set is eligible for propagated team analytics. Current defaults require:

- `frames_seen >= 45`
- polished field-map presence ratio `>= 0.15`
- median bbox area above the configured floor
- at least one usable appearance profile
- not explicitly seeded as `goalkeeper` or `non_player`

Players filtered out here do not influence team prototypes and do not participate in team possession/pass rollups.

### Seeded prototypes and refinement

The seeded assignment flow is:

1. build Team A and Team B prototypes from seeded outfield embeddings
2. assign every eligible core player to the nearer prototype
3. run one refinement pass using high-margin inferred players plus the original seeds
4. keep seed labels locked throughout
5. force-fill remaining core players to the nearest final prototype

The current refinement and analytics-confidence thresholds live in `pipeline.default.yaml`:

- `prototype_refinement_margin`
- `low_confidence_margin`

### Analytics gating

The pipeline now separates:

- `team_map`: the full assigned surface, including `goalkeeper` and `non_player`
- `analytics_team_map`: the filtered surface used by possession, pass, and turnover logic

Only core players labeled `team_a` or `team_b` enter `analytics_team_map`. Low-margin inferred assignments are excluded from team analytics even if they still render with a visible team color.

## Outputs

### New artifact

When seeded team identification succeeds, the run writes:

- `team_identification.json`

This artifact includes:

- seed IDs used
- holdout labels
- per-player assignment details
- distances to Team A / Team B prototypes
- assignment margin
- assignment source
- core-player and filtered-extra status
- warning flags
- summary counts

### Extended outputs

The following surfaces now carry team metadata when the stage succeeds:

- `player_metrics.csv`
- `player_metrics.json`
- `field_positions_timeline.json`
- field-map overlays and camera overlays
- `run_manifest.json`

The main new `player_metrics` fields are:

- `team_id`
- `team_assignment_source`
- `team_assignment_margin`
- `is_core_player`

### Manifest surface

`run_manifest.json` now contains a `team_identification` section whether the stage ran or not.

Important status values:

- `ok`
- `skipped_no_team_seeds`
- `skipped_by_flag`

If the stage is skipped, the manifest still records that fact, but `team_identification.json` is not exported.

## Rendering Behavior

When `team_id` exists, overlays and minimap rendering use stable role-aware colors instead of per-player random colors.

- `team_a`: fixed Team A color
- `team_b`: fixed Team B color
- `goalkeeper`: goalkeeper color
- `non_player`: neutral grey

If no team label exists, the older deterministic fallback color remains in place for backwards compatibility.

Goalkeeper rendering is time-windowed when the keeper-slot schedule is available. The schedule can include multiple identities over a match because of track fragmentation or keeper rotations, but it permits at most one active keeper per goal at a frame. Team A, Team B, and non-player seed labels always win over the schedule; the schedule only decides when an identity already classified as `goalkeeper` should render in the goalkeeper color.

For validation, prefer the active-slot fields in `team_identification.summary` and the manifest:

- `goalkeeper_identity_count`: identities ever classified as goalkeeper
- `scheduled_goalkeeper_identity_count`: identities that ever held a scheduled keeper slot
- `active_goalkeeper_slot_count_max`: maximum active keeper slots in any frame; should be `<= 2`
- `active_goalkeeper_identity_count_max`: maximum unique goalkeeper identities rendered in any frame; should be `<= 2`

## What To Inspect When Labels Look Wrong

Check these in order:

1. `team_identification.warning_flags`
2. `team_identification.summary.holdout_accuracy`
3. `team_identification.summary.low_confidence_assignment_count`
4. `player_metrics.team_assignment_margin`
5. whether the wrong IDs were seeded in the first place

If holdout accuracy is weak or margins are low across the board, fix the seeds first before trusting any possession or pass breakdown.

## Important Files

- [../../product_pipeline/src/product_pipeline/team_detection.py](../../product_pipeline/src/product_pipeline/team_detection.py)
- [../../product_pipeline/src/product_pipeline/seed_thumbnails.py](../../product_pipeline/src/product_pipeline/seed_thumbnails.py)
- [../../product_pipeline/src/product_pipeline/run_game.py](../../product_pipeline/src/product_pipeline/run_game.py)
- [../../product_pipeline/src/product_pipeline/report_export.py](../../product_pipeline/src/product_pipeline/report_export.py)
- [../../product_pipeline/src/product_pipeline/field_map_export.py](../../product_pipeline/src/product_pipeline/field_map_export.py)
- [../../product_pipeline/src/product_pipeline/overlay_export.py](../../product_pipeline/src/product_pipeline/overlay_export.py)
- [../../product_pipeline/src/product_pipeline/game_analytics.py](../../product_pipeline/src/product_pipeline/game_analytics.py)

## Key Constraints

- this is a two-team, per-match workflow
- there is no silent fallback to old unsupervised clustering
- goalkeeper and non-player IDs are explicit exclusions, not team prototypes
- low-margin inferred labels can render visually while still being excluded from team analytics
- a healthy seeded run should be judged from `team_identification.json`, not from overlay colors alone

## Read Next

- [[canonical-two-camera-pipeline]]
- [[outputs-and-data-contract]]
- [[ball-tracker-and-game-analytics]]
