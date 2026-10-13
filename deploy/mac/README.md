# Running on your MacBook

This is the validated reference path: the compute profile `standard`, the default. The models run
one image at a time at full precision on the Mac's Apple GPU. Every number the product was tuned
on comes from this path. GPU machines are in [../gpu/](../gpu/README.md); what the two share is
explained in [../README.md](../README.md).

## Setup (once)

Follow the root README, section "Setup": Python 3.11, the `.vision` virtual environment, the model
weights (gitignored; restore them as `models/README.md` explains) and your local launch profile:

```bash
cp product_pipeline/configs/local/launch.local.example.yaml product_pipeline/configs/local/launch.local.yaml
```

Leave `compute_profile: standard` in it.

## A match

Three steps, because a person decides which players belong to which team (root README, "Running a
match"):

1. Set `skip_team_detection: true`, leave `team_seeds` empty, run `./scripts/run_skillytics.sh`.
2. Build the seed contact sheet from that run (`python -m product_pipeline.seed_thumbnails ...`).
3. Write `team_seeds.json`, set `skip_team_detection: false`, `team_seeds:` and
   `reuse_detections_from: output/<run_dir>`, and run `./scripts/run_skillytics.sh` again.

## A practice

Set `session_type: practice`, leave `team_seeds` empty, run `./scripts/run_skillytics.sh`.

## What to expect

- Speed: the 4.9-min Pro Kick practice took about 3.6 h for both cameras on the MacBook (about
  45 times real time); a 30-s slice took 1,000 s.
- `--compute-profile gpu` refuses to start here (no NVIDIA GPU), so the Mac always runs the
  reference path.
- Splitting a match across machines (`product_pipeline.gpu.match_chunks`) also works here, but on
  one machine it saves nothing; it is meant for several GPU machines.
