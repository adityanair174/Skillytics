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

`main` is current. PR #4 merged the pilot release candidate on 2026-09-05, so
`main` now carries the calibration trust contract, the ball idle-throttle
revert, artifact access gating, and the repository restructure.

```bash
git checkout main && git pull
```

Note for anyone maintaining the audit layer: `wiki/audit/drafts/` filenames
embed commit SHAs, and `wiki/audit/product-change-log.md` cites them in prose.
Merge pull requests with a **merge commit** — squashing or rebasing rewrites
those SHAs and orphans the drafts that name them.

## Mac or GPU machine

Two folders say what to run where: [deploy/mac/](deploy/mac/README.md) for your MacBook (the
validated reference path) and [deploy/gpu/](deploy/gpu/README.md) for the NVIDIA GPU machines in
production. Both run the same pipeline, `product_pipeline/`; one setting, the compute profile,
picks how its models run, and code only GPU production uses is in
`product_pipeline/src/product_pipeline/gpu/`. Status and what is still open:
[deploy/README.md](deploy/README.md).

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

## Running a practice

A kickabout without sides needs no seeds and runs in **one step**: set
`session_type: practice`, leave `team_seeds` empty, then
`./scripts/run_skillytics.sh`. Players are decided by presence on the pitch and
movement, so spectators and passers-by drop out; possession and passing are
marked not applicable.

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
- `product_pipeline/Dockerfile` — CPU worker image. Note it does **not** copy
  `models/`, so the built container cannot ball-track or run ReID as-is.
- `deploy/` — what to run where: `deploy/mac/` (the MacBook) and `deploy/gpu/`
  (NVIDIA GPU machines in production: the GPU image, splitting a match across
  GPUs, and the cloud test scripts). Code only GPU production uses is in
  `product_pipeline/src/product_pipeline/gpu/`.
- `website/` — marketing site. Every homepage direction lives in its own folder
  under [website/versions/](website/versions/README.md).
- `hardware/touchline-cam/` — the printable two-camera head (Pi 5, 2 × IMX708)
  and its rectangular-pole clamp: one spec, a CAD build that checks every fit,
  print-ready STL/STEP, print and assembly guide, and the design extrinsics
  (`rig_geometry.yaml`) as a calibration prior. See
  [hardware/touchline-cam/README.md](hardware/touchline-cam/README.md).

**Knowledge**

- `brain/` — canonical decision memory, readable in Obsidian. gBrain is the
  query surface over it.
- `wiki/` — explainer knowledge and the audit layer.
- `evidence/` — small tracked manifest seed set for canonical runs.

**Research, not product**

- `product_pipeline/src/product_pipeline/research/` — 43 modules that no
  product entry point imports: GT pack construction, benchmark evaluation,
  parameter sweeps, hard-negative mining, labelling servers, review/export
  helpers. Invoke as `python -m product_pipeline.research.<module>`.

  Kept deliberately. Ball-tracker and player-identity changes are only
  meaningful when measured against GT packs, so deleting this would leave the
  promoted checkpoints with no way to prove a successor is better.

  Note the boundary is import reachability, not naming. `calibration_debug`,
  `calibration_forensics`, `calibration_rebuild`, `calibration_from_clicks` and
  `projection_audit` sound like research but stay at top level because `cli.py`
  exposes them as product subcommands and `onboard_game` uses them.

**Not in git**

- Model weights, raw video, output bundles, datasets and local launch profiles.
  Large captures live under `~/Desktop/Footy-videos-Adi`.
- `pipelines/`, `multi-cam-tracker/`, `metric_conversion/` and `notebooks/`
  were removed from version control (recoverable from history at `de5bbc8`).
  Untracked local files under those paths survive on the original machine.
  `notebooks/` holds the Colab notebooks used to train the ball checkpoints.
  They have never been in git. Since 2026-11-29 they are also backed up in
  iCloud, next to the model weights (`Skillytics-Model-Weights/notebooks/`),
  with SHA-256 sums and restore steps in that folder's `RESTORE.md`.

## What each root file is

| File | Purpose |
|---|---|
| `README.md` | this page |
| `AGENTS.md`, `AGENT_CONTEXT.md` | conventions for AI agents working in the repo |
| `PROJECT_MAP.md` | detailed directory-by-directory map |
| `REPO_HEALTH_REPORT.md` | repo health notes; also the sentinel file `validate_pipeline_health.sh` checks to confirm it is running from the repo root |
| `SKILLYTICS_PRODUCT_PIPELINE.skill.md` | top-level Codex skill definition |
| `requirements.txt` / `requirements-dev.txt` | runtime and development pins |
| `ruff.toml` | lint and format contract enforced by the gate |
| `.env.gbrain.example` | template for gBrain embedding credentials |

Superseded planning documents live in [docs/archive/](docs/archive/README.md).

## Known gaps

Recorded so they are not rediscovered from scratch:

- **No CI.** There is no `.github/`. `validate_pipeline_health.sh` is a good
  gate that nothing runs automatically.
- **Docker image is incomplete.** It is the worker image and does not copy
  `models/`, so the container cannot ball-track or run ReID.
- **No GPU path.** Torch reports MPS available, but no device is selected, so
  inference runs on CPU and is far from realtime.
- **Cloud API is scaffolding.** `api_server` + `job_worker` need an S3 bucket,
  an SQS queue and AWS credentials. `product_pipeline/README.md` lists
  multi-tenant auth hardening as out of scope.
- **Ball training notebooks are unbacked-up** (see above).

## Decision history

- [brain/index.md](brain/index.md)
- [brain/decisions/index.md](brain/decisions/index.md)

## Codex skill

Skill definition: `SKILLYTICS_PRODUCT_PIPELINE.skill.md`. Installable bundle in
`skills/skillytics-product-pipeline`:

```bash
./scripts/install_codex_skill.sh
```

Use `--copy` for a copied install instead of a symlink.
