# Output

This is the canonical local output surface for end-to-end Skillytics product runs.

Rules:

- `output/<run_slug>/` holds one complete product run bundle
- `run_manifest.json` inside each run directory is the stable handoff surface for `brain/` generation
- these large local artifacts are intentionally not versioned, except for this README

Use `./scripts/run_skillytics.sh` for normal local runs so new bundles land here consistently.
