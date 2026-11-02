# QF-1 published to the player app without a deploy (2026-10-31)

Can a finished cloud match reach the app by itself? The publish step the finish now ends with
(`product_pipeline/app_publish.py`) was run on QF-1's finished outputs, on the Mac, into a folder
store with the R2 bucket's layout, and the app was run on that store. No R2 bucket, AWS run or deploy:
those need the one-time setup in `docs/launch/skillytics-pro.md` ("Matches without a deploy").

## What was run

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.app_publish publish \
  --store dir:player-app/.store \
  --outputs output/aws_pilot/qf1_heldout_validated \
  --footage output/aws_pilot/qf1_outputs/replay \
  --left-video output/aws_pilot/finish_profile/inputs/left.mp4 \
  --right-video output/aws_pilot/finish_profile/inputs/right.mp4 \
  --ground prokick-qf --match 2025-07-05_16-52-17_qf1 --venue "Pro Kick" \
  --run-name prokick-qf_2025-07-05_16-52-17_qf1
cd player-app && npm run dev   # /api/matches and /store/ from player-app/.store (scripts/local-store.ts)
```

- Outputs: `qf1_heldout_validated`, QF-1's finish with the signed-off held-out calibration
  (report 0.5.0, overall `directional`). Footage: the app footage the AWS slices encoded
  (`qf1_outputs/replay`, same recording, 43,969 frames per camera, 1280 px). Videos: the whole
  videos the finish ran on. The same inputs the cloud finish has on its disk when it publishes.
- Store: a folder (`DirStore`), the R2 bucket's layout; the app's dev server serves it with the code
  that runs on Cloudflare (`edge/store.ts`).

## Results

| | |
|---|---|
| App id | `prokick-qf-2025-07-05-16-52-17-qf1` (the id the tag store files QF-1's taps under) |
| Published | 300 files, 1,041 MB (1,000 MB of it the two footage files), `matches/<id>/runs/20261030222139/`, then `catalog/<id>.json` |
| Players the app can claim | 18; 239 tag moments (5 stretches, back-ups); 54 portrait moments |
| Statuses | as in the run's report: movement metrics `directional`, touches, possession and passing `withheld` with value null; `preview_assumptions` empty |
| Living Replay | included; left camera 1 frame behind the match clock (`frame_offsets`), within the 2-frame limit |
| Time (Mac, M-series) | 105 s from start to the catalog entry: timelines read a frame at a time, 284 frames cut from the whole videos (grabbed in between, both cameras at once), two passes over the 1.6 GB tracks timeline |
| Peak memory | 2.9 GB physical footprint (max RSS 2.2 GB); the finish itself peaks at 6.4 GB on QF-1 |

In the app (`npm run dev`, no sign-in locally): `/api/matches` lists Game 2, Game 4 (shipped) and
QF-1 (published, `Sat 5 Jul`), and makes QF-1 the starting match; a new visitor lands in Find
yourself on QF-1's claim frame. `/store/.../replay/left.mp4` answers a range request with 206.

**A 60-min match** (2.5 times QF-1): about 4-5 min on the Mac and, scaling the memory the same way,
about 7 GB, inside the r7i.xlarge's 32 GiB after run_game. Not run on AWS yet.

## The moved builder changes nothing for the shipped matches

The bundle builder moved from `player-app/scripts/export_match_bundle.py` into
`product_pipeline/app_bundle.py` (the worker image only has `product_pipeline/`). Game 4 and Game 2
exported with the old script and with the new one (same arguments, `--assume-calibration-validated`,
plus `export_replay.py --skip-video`) are byte-identical in every file (`match.json` apart from
`generated_at_utc`): tracks, claim frame, portraits, the 60 / 188 tag crops, `tag_moments.json`,
`replay.json`.
