# Repo Cleanup Log - 2026-06-07

## Context Read Report

Read before cleanup:

- `AGENTS.md`
- `skills/TOKEN_EFFICIENT_HERMES.skill.md`
- `AGENT_CONTEXT.md`
- `README.md`

No implementation files were changed.

## Dry-Run Summary

Branch at cleanup time:

- `fix/ball-fisheye-projection`

Pre-clean disk usage:

- `output/`: 1.9G
- `product_pipeline/output/`: 57M
- `data_output/`: 3.3G
- `.venv`: 359M
- `.vision`: 1.6G
- `.venv-detector`: 1.1G

Cleanup policy used:

- Delete only old generated, gitignored smoke artifacts under `output/`.
- Keep tracked files.
- Keep calibration-B/current game4 artifacts.
- Keep `product_pipeline/output/`.
- Keep `data_output/`.
- Keep all virtual environments.
- Keep all branches.

## Deleted Paths

Removed generated smoke output folders:

- `output/smoke_30s`
- `output/smoke_30s_fused`
- `output/smoke_30s_left_only`
- `output/smoke_30s_left_only_mapping_refresh`
- `output/smoke_30s_left_only_v2`
- `output/smoke_30s_support_aware`
- `output/smoke_30s_undistorted`

Removed duplicate generated smoke archives:

- `output/smoke_30s_left_only_v2.zip`
- `output/smoke_30s_undistorted.zip`

Removed empty generated folder:

- `output/game4_30s_ball_b`

## Post-Cleanup Summary

Post-clean disk usage:

- `output/`: 1.3G
- `product_pipeline/output/`: 57M
- `data_output/`: 3.3G
- `.venv`: 359M
- `.vision`: 1.6G
- `.venv-detector`: 1.1G

Approximate disk space recovered from `output/`: 0.6G.

Verification:

- No `output/smoke_*` artifacts remained after cleanup.
- `git status` still only showed pre-existing working tree changes plus this cleanup log.

## Intentionally Kept

- All tracked files.
- All calibration runtime, audit, and comparison artifacts outside the deleted smoke outputs.
- `output/game4_30s_ball_b_v2`
- `output/game4_prokick_90s`
- `output/game4_prokick_90s_trust_hardened`
- `output/calibration_b_profile_minimap`
- `product_pipeline/output/`
- `data_output/`
- `.venv`
- `.vision`
- `.venv-detector`
- All local branches.

## Follow-Up Candidates Requiring Explicit Approval

- Review whether older calibration comparison folders under `output/` can be regenerated and removed.
- Review whether `data_output/_archive/` contains obsolete benchmark exports.
- Review stale local branches separately.
- Decide whether `.venv-detector` should be kept, moved, or removed.
