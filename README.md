# Skillytics

The canonical codebase entrypoint is:

- [product_pipeline](/Users/adityanair/Dev/skillytics/product_pipeline)

Start there first.

## What to open

- main product docs:
  [product_pipeline/README.md](/Users/adityanair/Dev/skillytics/product_pipeline/README.md)
- current ball-tracker baseline:
  [product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md](/Users/adityanair/Dev/skillytics/product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md)

## Current repo convention

- `product_pipeline/` is the canonical workspace to build from
- `./scripts/run_skillytics.sh` is the human-facing local launch command
- `brain/` is the canonical decision-memory layer and is readable directly in Obsidian
- `gBrain` is the main query surface over `brain/`
- `wiki/` is backup/explainer knowledge and audit context
- `evidence/` is the small tracked manifest seed set for canonical smoke and validation runs
- root `output/` is the canonical local destination for end-to-end product runs
- `product_pipeline/output/` remains the local QA/debug surface for calibration and projection tools
- `data_output/` remains the local research and benchmark surface for the ball program
- large raw videos, calibration captures, merged training assets, and archived legacy code now live under `~/Desktop/Footy-videos-Adi`
- full local data, output bundles, experiments, and archives are intentionally kept out of git
- older legacy folders may exist locally, but they are not the starting point
- gBrain can run without an API key, but embedding refreshes read `OPENAI_API_KEY` from `~/.config/skillytics/gbrain.env` or `.env.gbrain.local`

## Launch Locally

1. Copy [launch.local.example.yaml](/Users/adityanair/Dev/skillytics/product_pipeline/configs/local/launch.local.example.yaml) to `product_pipeline/configs/local/launch.local.yaml`
2. Fill in your current input video paths and this match's `team_seeds:` JSON.
   For the initial identity-discovery pass only, leave seeds empty and set
   `skip_team_detection: true`; the production launcher will otherwise refuse
   to export a map with non-team fallback colours.
   For the seeded pass, also set `reuse_detections_from:` to that discovery
   output so the launcher can verify and reproduce the seed identity map.
3. Run:

```bash
cd /Users/adityanair/Dev/skillytics
./scripts/run_skillytics.sh
```

If you return to this repo later, begin with [product_pipeline/README.md](/Users/adityanair/Dev/skillytics/product_pipeline/README.md).

## Validate Before a Pilot Run

Install the development quality tools once:

```bash
python -m pip install -r requirements-dev.txt
```

Then run the canonical read-only health gate:

```bash
./scripts/validate_pipeline_health.sh
```

The gate checks Ruff lint and formatting, the complete product-pipeline test
suite, and canonical launcher resolution. It does not run model inference or
overwrite prior outputs.

Seeded Team A / Team B identification is required by the human-facing product
launcher unless an identity-discovery/player-only pass is explicitly selected.
The low-level engine remains team-optional. The operator workflow and artifact
contract are documented in [product_pipeline/README.md](/Users/adityanair/Dev/skillytics/product_pipeline/README.md)
and [wiki/core/team-identification.md](/Users/adityanair/Dev/skillytics/wiki/core/team-identification.md).

If you want the long-lived "why did we choose this?" memory surface, start here:

- [brain/index.md](/Users/adityanair/Dev/skillytics/brain/index.md)
- [brain/decisions/index.md](/Users/adityanair/Dev/skillytics/brain/decisions/index.md)

## Codex Skill

This repo includes a visible top-level skill file here:

- `SKILLYTICS_PRODUCT_PIPELINE.skill.md`

The installable Codex skill bundle lives here:

- `skills/skillytics-product-pipeline`

Install it into your local Codex skills directory with:

```bash
cd /Users/adityanair/Dev/skillytics

./scripts/install_codex_skill.sh
```

Use `--copy` if you prefer a copied install instead of a symlink.
