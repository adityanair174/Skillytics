# Skillytics

Two-camera football analytics for grassroots pitches. Batch pipeline: RF-DETR +
ByteTrack per camera, cross-camera player identity in shared field coordinates,
optional ball tracking and team identification, exported as JSON, CSV, analytics
images and overlay videos.

Start here: [product_pipeline/README.md](product_pipeline/README.md)

---

## Status: runs end to end, not yet shippable

The pipeline is healthy. The repository gate passes (539 tests), and a full run
completes and produces its whole artifact set.

**It withholds every customer-facing metric.** `production_readiness` passes
three of four gates — `presence`, `max_gap`, `teleports` — and fails only
`calibration_validated`. Because of that one gate, all nine metrics (distance,
work rate, speed zones, sustained speed, physical efforts, touches, possession,
passing, movement heatmap) come back `withheld` with the reason code
`calibration_accuracy_unvalidated`.

Nothing in detection, tracking, identity or the ball is responsible. No
calibration in this repo carries held-out validation evidence, and the evidence
contract fails closed by design.

The fix is a one-time field-data collection per ground, not a code change. What
is needed and why is measured in
[HELD_OUT_VALIDATION_PATH_2026_09_05.md](product_pipeline/calibration/HELD_OUT_VALIDATION_PATH_2026_09_05.md);
reproduce it with:

```bash
.vision/bin/python scripts/calibration_heldout_feasibility.py --verify
```

## Which branch

`feature/pilot-release-candidate` is authoritative. `main` is well behind it and
does not contain the calibration trust contract, the ball idle-throttle revert,
or artifact access gating.

```bash
git checkout feature/pilot-release-candidate && git pull
```

## Setup

Python 3.11 (3.14 is not supported by the pinned NumPy wheel set):

```bash
python3.11 -m venv .vision && source .vision/bin/activate
python -m pip install -U pip && python -m pip install -r requirements.txt
```

**Model weights are gitignored and are not in this repo.** A fresh clone cannot
ball-track or run ReID until they are provisioned. Locations, SHA-256 hashes and
restore commands are in [models/README.md](models/README.md). The person
detector auto-downloads; the promoted ball checkpoint cannot be re-downloaded
and must be restored from backup.

Then create your local launch profile:

```bash
cp product_pipeline/configs/local/launch.local.example.yaml product_pipeline/configs/local/launch.local.yaml
```

Fill in the video paths. That file is intentionally gitignored — it holds
machine-local paths and match-local team seeds.

## Running a match

A full team-coloured run is **three steps**, because a human has to decide which
global player IDs belong to which team.

**1. Identity-discovery pass.** Set `skip_team_detection: true`, leave
`team_seeds` empty, then:

```bash
./scripts/run_skillytics.sh
```

**2. Build the seed contact sheet** from that run:

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.seed_thumbnails --run output/<run_dir> --out output/<run_dir>/team_seed_helper
```

**3. Seeded product pass.** Write `team_seeds.json` from the contact sheet, then
set `skip_team_detection: false`, `team_seeds:`, and
`reuse_detections_from: output/<run_dir>` and run `./scripts/run_skillytics.sh`
again. This pass reuses the discovery run's detections and skips the detector,
so it is fast.

Seeds are match-local. Never reuse a seed file across matches.

Output lands in `output/<run_name_prefix>__<timestamp>/`.

## Validate before a pilot run

```bash
python -m pip install -r requirements-dev.txt
```

```bash
./scripts/validate_pipeline_health.sh
```

Read-only. Runs Ruff lint and format across the repo, the complete
product-pipeline test suite, canonical launcher dry-run resolution, and
whitespace validation. It does not run model inference or overwrite outputs.

## Repository map

**Product**

- `product_pipeline/` — the canonical workspace. `run_game` is the system of
  record; `./scripts/run_skillytics.sh` is the human-facing launcher.
- `product_pipeline/Dockerfile` — worker image. Note it does **not** copy
  `models/`, so the built container cannot ball-track or run ReID as-is.
- `website/` — marketing site. Every homepage direction lives in its own folder
  under [website/versions/](website/versions/README.md).

**Knowledge**

- `brain/` — canonical decision memory, readable in Obsidian. gBrain is the
  query surface over it.
- `wiki/` — explainer knowledge and the audit layer.
- `evidence/` — small tracked manifest seed set for canonical runs.

**Research, not product**

- Roughly 48 modules inside `product_pipeline/src/product_pipeline/` are
  research and evaluation tooling that no product entry point imports —
  `bootstrap_*`, `evaluate_*`, `export_*`, `sweep_*`, `mine_*`, `serve_*`,
  `compare_*`. They are how ball-tracker and player-identity changes get
  validated against GT packs, so they are deliberately kept, but they are not
  part of the shipped path.

**Legacy, kept for history only**

- `pipelines/`, `multi-cam-tracker/`, `metric_conversion/`, `notebooks/` — no
  product code references these and none has changed since early 2026. The
  stitching pipeline in particular is explicitly out of scope.

**Not in git**

- Model weights, raw video, output bundles, datasets and local launch profiles.
  Large captures and archived legacy code live under `~/Desktop/Footy-videos-Adi`.

## Decision history

- [brain/index.md](brain/index.md)
- [brain/decisions/index.md](brain/decisions/index.md)

## Codex skill

Top-level skill file: `SKILLYTICS_PRODUCT_PIPELINE.skill.md`. Installable bundle
in `skills/skillytics-product-pipeline`:

```bash
./scripts/install_codex_skill.sh
```

Use `--copy` for a copied install instead of a symlink.
