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
- `wiki/` is the canonical human-maintained knowledge and audit layer
- `brain/` is generated memory derived from tracked manifests and selected wiki mirrors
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
2. Fill in your current input video paths
3. Run:

```bash
cd /Users/adityanair/Dev/skillytics
./scripts/run_skillytics.sh
```

If you return to this repo later, begin with [product_pipeline/README.md](/Users/adityanair/Dev/skillytics/product_pipeline/README.md).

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
