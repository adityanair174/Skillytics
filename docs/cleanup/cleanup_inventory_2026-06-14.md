# Cleanup Inventory - 2026-06-14

## Scope

This inventory covers the repo cleanup requested on 2026-06-14, focused on reducing stale calibration/model/script clutter without losing evidence needed for the minimap calibration decision trail.

Initial inventory was followed by a conservative archive-only cleanup pass. No files were deleted. No weights, videos, data, outputs, brain files, wiki files, live calibration files, or current calibration candidates were moved.

## Executed Disk Reclaim — 2026-06-14 (Group A only)

After the archive-only pass, a targeted disk-reclaim was executed against `output/` (which is gitignored, so none of this touched git history or the working tree — `git status` was 37 untracked entries before and after). Only "Group A" was deleted: items with **no code references**, or referenced solely by the script that regenerates them. Group B (brain/wiki evidence renders) and Group C (catalogued `data_output/`) were left intact by user choice.

Deleted (all under `output/`, all regenerable):

| Path | Size | Why safe |
| --- | --- | --- |
| `game4_prokick_90s/game4_raw_left_right_plus_minimap.mp4` | 10.1 GB | Full-res 3-up raw composite. No references. Redundant with `..._90s.mp4` (18 MB) and `..._stabilized_90s.mp4` (19 MB), both kept. |
| `fisheye_candidate_diagnostic/` | 106 MB | Only ref is its generator script. |
| `projection_audit_8pt_vs_10pt/`, `projection_audit_8pt_space_aligned/` | 32 MB | Only ref is `run_lower_band_audit.py` (regenerates). |
| `lower_band_projection_audit_fisheye_candidate_paired_C12_C16/`, `lower_band_projection_audit_8pt_paired_C12_C16/` | 22 MB | Same generator. |
| `comparisons/`, `projection_baseline_8pt_check/`, `projection_baseline_10pt_check/`, `undistort_marker_clicks_debug/` | ~1.2 MB | Tiny stale debug. |

Result: `output/` 12.8 GB → 2.6 GB; whole repo (excl `.git`) 22 GB → 11.4 GB. Reclaimed ~10.25 GB. Nothing in git was modified.

Deferred by user choice (still on disk, available for a later pass):
- Group B evidence renders (~340 MB): `game4_prokick_90s_trust_hardened/`, `candidate_fisheye_runtime_support_*` ×4, `calibration_runtime_compare/`, `shared9_..._diagnostic_20260601/`.
- Group C `data_output/` (~1.6 GB, catalogued in `wiki/catalogs/benchmarks-and-gt.md`): `_archive/`, superseded `ball_track_v2_runs/` subdirs, `refined_run4/`, `refined_v2_latest/`. Removing these should be paired with a catalog note update.

## Current Ground Rules

- `product_pipeline/` is the canonical product workspace.
- Root `output/` is the canonical local destination for product runs.
- `product_pipeline/output/` is QA/debug surface area.
- `data_output/` is research and benchmark surface area.
- `brain/` and `wiki/` are evidence/memory surfaces and should not be cleaned mechanically.
- Calibration-space mismatch is a first-class failure mode; preserve artifacts that explain old-pose vs current-pose decisions.

## Model Weights

### Keep As Active / Useful

| Path | Role | Recommendation |
| --- | --- | --- |
| `models/rf-detr-large-2026.pth` | Active person detector weight | Keep in place. Referenced by product detection code/tests/docs. |
| `data/finetune/cam1_open_ground_v1/trained_artifacts/phase2d_anchor_pair_tinyfar_v1_run1/checkpoint_best_total.pth` | Latest ball tracker candidate | Keep. This is the current candidate, even if not yet canonical runtime default. |
| `data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth` | Frozen older ball baseline | Keep. Referenced by local launch config/docs/evidence and useful as rollback baseline. |

### Archive Candidate

| Path | Reason |
| --- | --- |
| `data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_regular.pth` | Appears to be a non-EMA companion checkpoint. It is large and referenced mainly by catalog/sha docs, not by current runtime config. Archive only after updating any docs/catalog references. |

## Calibration Folder

The calibration folder contains three different categories mixed together:

1. active path-sensitive baselines
2. promotion candidates from current minimap work
3. generated diagnostic/experiment artifacts

### Keep In Place For Now

These files are path-sensitive or still referenced by configs/tests/docs. Moving them now would require a coordinated config/doc/test patch.

| Path | Role |
| --- | --- |
| `product_pipeline/calibration/calibration_undistorted_8pt.yaml` | Current default launch calibration. |
| `product_pipeline/calibration/calibration_points.yaml` | Historical/current working baseline referenced by docs. |
| `product_pipeline/calibration/calibration_points_16pt.yaml` | Known degraded reference used for forensics. Keep as a negative example. |
| `product_pipeline/calibration/calibration_b_fisheye_10pt.yaml` | Opt-in calibration-b profile / old-pose profile. |
| `product_pipeline/calibration/camera_intrinsics.json` | Generic intrinsics baseline. |
| `product_pipeline/calibration/camera_intrinsics_fisheye_runtime_b.json` | Calibration-b runtime intrinsics. |
| `product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json` | Current checkerboard intrinsics candidate used in latest game4/new-pose experiments. |
| `product_pipeline/calibration/field_37_25x27_75.yaml` | Canonical measured field spec. |
| `product_pipeline/calibration/field_template.yaml` | Template used by calibration tooling/docs. |
| `product_pipeline/calibration/cone_layout.template.yaml` | Calibration browser/tooling template. |

### Keep As Current Promotion Candidates

These should not be archived until the minimap promotion decision is closed.

| Path | Role |
| --- | --- |
| `product_pipeline/calibration/calibration_game4_cam0.json` | Game4 old-pose candidate per-camera calibration. |
| `product_pipeline/calibration/calibration_game4_cam1.json` | Game4 old-pose candidate per-camera calibration. |
| `product_pipeline/calibration/game4_frame236_clicks.json` | Human-clicked old-pose anchor evidence. |
| `product_pipeline/calibration/field_profile_game4_pose_2026-06-14.json` | Game4 pose field profile. |
| `product_pipeline/calibration/FIELD_PROFILE_game4_pose_2026-06-14.md` | Human-readable field profile notes. |
| `product_pipeline/calibration/calibration_oldpose_rebuilt_fisheye_checkerboard.yaml` | Old-pose rebuilt candidate. |
| `product_pipeline/calibration/calibration_newpose_cam0.json` | Current-pose candidate, cam0. |
| `product_pipeline/calibration/calibration_newpose_cam1.json` | Current-pose candidate, cam1. |
| `product_pipeline/calibration/calibration_newpose_candidate.json` | Current-pose candidate bundle. |
| `product_pipeline/calibration/newpose_cam0_clicked_points.csv` | Current-pose click evidence. |
| `product_pipeline/calibration/newpose_cam0_world_points.csv` | Current-pose world-point evidence. |
| `product_pipeline/calibration/newpose_cam1_clicked_points.csv` | Current-pose click evidence. |
| `product_pipeline/calibration/newpose_cam1_world_points.csv` | Current-pose world-point evidence. |

### Review Before Archiving

These look like generated diagnostics, obsolete experiments, or scratch proof packs, but a dependency scan found that several are still referenced by tests, docs, or helper scripts. They should not be moved until the references are updated or deliberately retired.

| Path | Reason |
| --- | --- |
| `product_pipeline/calibration/generated_lower_anchor_guides/` | Generated candidate guides and reviews from lower-anchor experiments; still referenced by helper scripts and brain/wiki evidence. |
| `product_pipeline/calibration/intrinsics_diagnostics/` | Rendered diagnostic images; still referenced by diagnostic docs. |
| `product_pipeline/calibration/reclicks/` | Reclick experiment crops/tools; archive only with docs update. |
| `product_pipeline/calibration/reclicks_pgrid/` | Reclick experiment frames; archive only with docs update. |
| `product_pipeline/calibration/farfield_audit_cam*.png` | Generated audit images. |
| `product_pipeline/calibration/cam0_marking_frame.png` | Selected calibration frame; still referenced by tests, guidance JSON, README examples, and helper scripts. Keep in place for now. |
| `product_pipeline/calibration/cam1_marking_frame.png` | Selected calibration frame; still referenced by tests, guidance JSON, README examples, and helper scripts. Keep in place for now. |
| `product_pipeline/calibration/cam0_seeded_guide.png` | Generated guide image. |
| `product_pipeline/calibration/cam1_seeded_guide.png` | Generated guide image. |
| `product_pipeline/calibration/calibration_fisheye_candidate_visible_points_only.yaml` | Superseded candidate. |
| `product_pipeline/calibration/calibration_fisheye_candidate_with_lower_band.yaml` | Superseded candidate. |
| `product_pipeline/calibration/calibration_undistorted_8pt_plus_lower_band_candidate.yaml` | Superseded candidate. |
| `product_pipeline/calibration/calibration_solution.json` | Generated solve output. |
| `product_pipeline/calibration/grid_clicks_left.json` | Experiment click payload; still referenced by current old-pose rebuild/debug scripts and decision records. |
| `product_pipeline/calibration/grid_clicks_right.json` | Experiment click payload; still referenced by current old-pose rebuild/debug scripts and decision records. |
| `product_pipeline/calibration/lower_band_approved_raw_clicks.json` | Lower-band experiment payload. |
| `product_pipeline/calibration/lower_band_approved_undistorted_clicks.json` | Lower-band experiment payload. |
| `product_pipeline/calibration/markings_*` | Marking audit layouts/candidates; archive after confirming not used by current tool docs. |
| `product_pipeline/calibration/current_baseline_clicks*.json` | Derived baseline click payloads. |
| `product_pipeline/calibration/existing_clicks.json` | Keep until calibration guidance docs are updated, then consider archive/candidate placement. |
| `product_pipeline/calibration/.DS_Store` and nested `.DS_Store` | OS metadata. Safe to remove after approval. |

## Scripts

### Keep In Place

These are canonical or reusable operational scripts:

- `scripts/run_skillytics.sh`
- `scripts/validate_pipeline_health.sh`
- `scripts/sync_repo_memory.py`
- `scripts/sync_repo_memory.sh`
- `scripts/install_codex_skill.sh`
- `scripts/install_wiki_audit_hooks.sh`
- `scripts/generate_wiki_audit_draft.py`
- `scripts/verify_wiki_audit.py`
- `scripts/rerender_field_map.py`
- `scripts/calibration_audit.py`
- `scripts/process_checkerboard_calibration.py`
- `scripts/produce_undistorted_calibration.py`

Keep these current candidate/evaluation scripts until the promotion decision closes:

- `scripts/evaluate_game4_candidate_promotion.py`
- `scripts/prepare_edge_anchor_repair_pack.py`
- `scripts/audit_l7_oldpose_spacing.py`
- `scripts/overlay_game4_clicks.py`
- `scripts/rebuild_oldpose_calibration.py`
- `scripts/rebuild_oldpose_depth_corrected.py`
- `scripts/render_combo_with_ball.py`
- `scripts/test_game4_against_newpose.py`

### Archived In Phase 2

Moved these to `scripts/experiments/2026-06-game4-calibration/`:

- `scripts/_find_goal_cam1.py`
- `scripts/_goal_find2.py`
- `scripts/_goal_locate.py`
- `scripts/_zoom.py`
- `scripts/_zoom2.py`
- `scripts/_zoom3.py`
- `scripts/_zoom4.py`
- `scripts/_zoom5.py`
- `scripts/_zoomgoal.py`
- `scripts/_zoomgoal2.py`
- `scripts/_zoomgoal3.py`
Kept in place:

- `scripts/_game4_overlay/`, because reusable calibration scripts still write default visual outputs there.

Still cleanable later:

- `scripts/__pycache__/`
- `scripts/.DS_Store`

## Output Directories

The root `output/` directory is large and evidence-heavy. Do not delete it. The first pass should only archive older debug runs into `output/archive/2026-06-calibration-debug/`.

Keep current proof/evidence directories in place:

- `output/game4_candidate_promotion_eval/`
- `output/game4_edge_anchor_repair/`
- `output/game4_prokick_90s/`

Candidate archive groups after approval:

- one-off calibration render directories
- old fisheye/oldpose/newpose debug runs
- frame extraction/debug image directories
- side-by-side minimap experiments that have newer replacement evidence

Before moving output directories, run a shallow directory list and approve exact names, because several outputs may still be referenced by `brain/`, `wiki/`, or active reports.

## Top-Level Repo Areas

Do not move these in the first cleanup pass:

- `multi-cam-tracker/`
- `metric_conversion/`
- `pipelines/`
- `website_v1_backup/`
- `frontend/`
- `website/`
- `data/`
- `data_output/`
- `evidence/`
- `notebooks/`
- `brain/`
- `wiki/`

These may contain legacy or duplicate surfaces, but moving them is a separate architecture cleanup because it can break docs, historical references, or product context.

## Recommended Phase 2 Execution Plan

Phase 2 should remain archive-only:

1. Create archive folders:
   - `product_pipeline/calibration/archive/2026-06-calibration-debug/`
   - `scripts/experiments/2026-06-game4-calibration/`
   - `output/archive/2026-06-calibration-debug/`
2. Move scratch script files into the scripts experiment archive. Completed for one-off `_zoom*`, `_goal*`, and `_find_goal_cam1.py` scripts.
3. Keep generated calibration diagnostic folders/images/candidate YAMLs in place until their tests/docs/helper-script references are updated.
4. Move only explicitly approved output debug directories into the output archive.
5. Remove `.DS_Store` and `__pycache__` files/directories after approval.
6. Add/update local README files in archive folders explaining what was moved and why.
7. Run `git status --short` and a lightweight import/test check.

## Recommended Phase 3 Execution Plan

Phase 3 is optional and riskier:

1. Create a formal calibration layout:
   - `product_pipeline/calibration/live/`
   - `product_pipeline/calibration/candidates/`
   - `product_pipeline/calibration/archive/`
2. Update configs, tests, docs, and scripts to reference the new paths.
3. Add compatibility aliases or migration notes for any frequently used old paths.
4. Promote only after the candidate calibration passes review-combo visual evidence and fresh global association checks.

## Proposed Immediate Approval Question

Phase 2 safe cleanup has started: scratch scripts were archived only. The next cleanup decision should be whether to update calibration helper scripts/docs so generated diagnostic assets can be moved without breaking references.
