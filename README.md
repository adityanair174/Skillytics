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
- local data, outputs, experiments, and archives are intentionally kept out of git
- older legacy folders may exist locally, but they are not the starting point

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
