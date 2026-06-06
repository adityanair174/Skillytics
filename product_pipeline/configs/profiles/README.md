# Launch profile overlays

These YAML files are additive overlays for `product_pipeline.launch_local`.
They do not replace `product_pipeline/configs/local/launch.local.yaml`; they are merged on top only when selected explicitly.

Usage
- `./scripts/run_skillytics.sh --profile calibration-b`
- `./scripts/run_skillytics.sh --config path/to/other.launch.yaml --profile calibration-b`

Current tracked profile
- `calibration-b.yaml`: opt-in runtime wiring for the promoted fisheye manual candidate B calibration.
