# Local Launch Config

Use this directory for machine-specific launch profiles that should not be committed.

Daily local workflow:

1. Copy `launch.local.example.yaml` to `launch.local.yaml` or another
   `launch.<match>.yaml` name
2. Fill in the video paths for your current run
3. Run `./scripts/run_skillytics.sh`

All `launch.*.yaml` files in this directory are ignored because they contain
machine-specific paths. The sole tracked exception is
`launch.local.example.yaml`.

Tracked profile overlays live in `product_pipeline/configs/profiles/` and are only used when selected explicitly, for example:

- `./scripts/run_skillytics.sh --profile calibration-b`

The tracked `launch.default.yaml` file holds the repo-wide defaults for calibration, field spec, output root, and post-run brain refresh. `launch.local.yaml` is only for local path overrides and optional run naming preferences.
