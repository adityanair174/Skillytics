# Running Skillytics: your MacBook, GPU machines and the ground rig

Last updated 2026-10-13.

| Folder | For | What you run |
|---|---|---|
| [mac/](mac/README.md) | your MacBook: development and checking results. This is the validated reference path, the one you have called the CPU version. | `./scripts/run_skillytics.sh` |
| [gpu/](gpu/README.md) | NVIDIA GPU machines in the cloud: production | the Docker image in `gpu/`, one match on one GPU or split across several |
| [ground/](ground/README.md) | the Raspberry Pi camera rig at the ground | `record_match.py` and the uplink service: each camera's 60-s segments go to S3 during the match; the cloud ingest turns a finished match into a pipeline job |

## What is shared and what is not

The pipeline itself (`product_pipeline/`) is a single copy that both run. It is deliberately not
copied into each folder: every fix would have to be made twice, and two copies would drift until
the Mac and production gave different answers. What differs is how the models run, chosen by one
setting, the **compute profile**:

| | MacBook | NVIDIA GPU machine |
|---|---|---|
| Setting | `--compute-profile standard`, the default: nothing to set | `--compute-profile gpu`, set for you by the GPU image |
| How the models run | one image per call, full precision, on the Apple GPU | batched, half precision, traced; both cameras at once; identity model on the GPU |
| A long match | one machine | split across several GPUs |
| Results | the validated reference | close to the Mac's, not identical: NVIDIA and Apple chips round differently |

Code that only GPU production uses is in its own folder, `product_pipeline/src/product_pipeline/gpu/`
(splitting a match across machines). Everything else in `product_pipeline/` is shared.

You cannot pick the wrong profile by accident on the Mac: `gpu` refuses to start without an NVIDIA
GPU. `standard` does run on a GPU machine, but slowly (on a cloud T4, player detection about 70
times slower than `gpu`, ball tracking 1.6 times), so production must use the GPU image.

`product_pipeline/Dockerfile` is the older CPU worker image; nothing here uses it.

## Where the GPU work is

Until it merges, the GPU work lives on its own branch and pull request, stacked on the Pro Kick
calibration pull request (PR #13); see the root README, "Mac or GPU machine". It is **not** on
`feature/pilot-release-candidate` or `main` yet.

## Status

Done and measured (T4 GPUs with 4 CPUs, like an AWS g4dn.xlarge):

| Piece | What it gives | Record |
|---|---|---|
| GPU compute profile | about 3 times the MacBook's speed per GPU; the same answers as the Mac code run on the same NVIDIA machine | `product_pipeline/GPU_COMPUTE_PROFILE_2026_10_13.md` |
| Both cameras at once | 9-16% faster, byte-identical outputs, same GPU memory (10.1 GB) | same record |
| A match split across GPUs | 4.9-min practice: 47.5 min on one GPU, 24.6 min on four, the same players and stats | `product_pipeline/MATCH_CHUNKS_2026_10_13.md` |
| Identity features computed in the slices | the finish no longer reads video for identity; identical identity results | same record |
| Identity at full-match size | a 60-min match's identity stage in minutes instead of about 3 h, with identical results (goal-zone links without a time limit: a 5-min window regrouped a third of the boxes on QF-1, so it is off) | same record |
| A real match: QF-1, 24.4 min, 10 GPUs | 90.8 min after the upload: slices 37.5 min (ball tracking 80% of each), finish 50 min of which the review videos took 41.3 and identity 4.0; $5.92 on Modal | same record |
| Ball model fed without per-image waits | ball tracking 19% faster for one camera, 10% for both cameras at once; byte-identical ball output | `product_pipeline/GPU_COMPUTE_PROFILE_2026_10_13.md` |
| Ball searches in batches that fit (traces of 8-32 tiles) | ball tracking a further 7% faster for one camera, 18% for both; rounding-level differences, the same ball benchmark score on every clip | same record |
| TensorRT ball engines (opt-in `gpu-tensorrt`, on trial) | ball tracking a further 18% faster for one camera, 18% for both; ball benchmark level in total (396 / 66 / 106 against 396 / 64 / 105), noisier per clip; not in the GPU image yet | same record |
| No review videos in production | the app never used them (it draws its own overlays on the original footage); `run_game --videos none` skips them, every other output unchanged | `product_pipeline/README.md`, "Review videos" |
| Live split processing | slices queued while the match uploads, tail slices at the whistle, the finish queued once; the app's footage encoded inside the slices. Tested end to end on the Mac with real H.264 segments; first AWS run on QF-1 2026-10-29/30 (slices worked; the finish ran out of memory on a T4 machine) | [gpu/README.md](gpu/README.md), "Live"; [aws/pilot/README.md](aws/pilot/README.md) |
| Finish memory | QF-1's finish peaks at 6.4 GB instead of 16.2, byte-identical outputs; about 16 GB for a 60-min match. Runs from its own queue on a CPU machine with 32 GiB (r7i.xlarge) | [aws/pilot/README.md](aws/pilot/README.md), "Finish memory" |

Getting the video to the cloud is built and tested on the Mac, not yet on the Pi or AWS
([ground/](ground/README.md)): the Pi uploads 60-s segments while recording, and
`product-ground-ingest` checks them, rebuilds each camera's MP4 (byte-identical to the recorder's
own, checked on a real 27-min match) and queues a job. With an upload faster than both cameras
together (about 14 Mbit/s at 1080p), the video is in S3 within a minute of the final whistle.

Not done yet, in order:

1. **Run live processing on AWS**: deploy the template, publish Pro Kick with `--processing live`,
   start GPU workers, and time a real match from the final whistle (estimate for a 60-min match:
   about 43 min on 10 T4s, 52 on 8; [gpu/README.md](gpu/README.md), "Live").
2. **Ball tracking speed**: 80% of every slice; it sets how many GPUs a match needs (8-10 T4s for
   a 60-min match) and most of the cost. The 2026-10-15 changes make it about a quarter faster on
   a T4 (both cameras 205 -> 152 ms a frame pair, same benchmark score), so 2.5-min slices take
   about 30 min instead of 37; TensorRT (`gpu-tensorrt`, on trial) would bring that to about 26 min.
3. **Ball benchmark on the production GPU**: the current ball setting now has its benchmark of
   record on T4s (2026-10-15: 396 found / 64 position-checked / 105 false sightings, against the
   Mac's 403 / 71 / 107, as on the L4). Older and newer ball settings still need the same run
   before any switch.
4. **AWS GPU quota**: 8 vCPUs in ap-south-1 since 2026-10-30 (two T4 machines); live processing
   needs room for 8-10 T4 machines at once. The finish runs on a CPU machine, outside this quota.

Target: results within 60 min of the final whistle, ball tracking included (30-40 min until
2026-10-17). Measured on a real match (QF-1), a 60-min match needed about 15 GPU-hours: about $8.60
on on-demand T4 machines (g4dn.xlarge, AWS Mumbai, $0.579/h) with the review videos, about $7.50
without them. With the 2026-10-15 ball speed-ups the $8.60 becomes about 12.4 GPU-hours, about
$7.10, and about 11 GPU-hours, about $6.30, with TensorRT (estimates: slices are 85% of the GPU
time, ball tracking 80% of a slice). Uploading its videos takes about 17 min at the ~50 Mbps
measured from the MacBook, unless the cameras upload during the match.

Every change is logged in `wiki/audit/product-change-log.md` (and infrastructure changes in
`wiki/audit/infra-change-log.md`).
