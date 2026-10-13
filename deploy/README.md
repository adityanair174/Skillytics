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
| Identity at full-match size | a 60-min match's identity stage in about 6 min instead of about 3 h; identical identities on every clip we can check | same record |

Getting the video to the cloud is built and tested on the Mac, not yet on the Pi or AWS
([ground/](ground/README.md)): the Pi uploads 60-s segments while recording, and
`product-ground-ingest` checks them, rebuilds each camera's MP4 (byte-identical to the recorder's
own, checked on a real 27-min match) and queues a job. With an upload faster than both cameras
together (about 14 Mbit/s at 1080p), the video is in S3 within a minute of the final whistle.

Not done yet, in order:

1. **Videos**: split the rendering across machines and/or render only the videos the app uses.
2. **Production orchestration**: today the slices run from a Modal test script
   (`deploy/gpu/cloud_tests/chunked_match.py`), and the ground ingest queues one whole-match job
   for one worker. Production needs the AWS job queue to send slice jobs to several GPU workers,
   then the finish job; since the segments reach S3 during the match, slices could start before
   the final whistle.
3. **Ball benchmark on the production GPU**: every ball number so far was measured on the Mac (71
   position-checked hits there against 63-64 on NVIDIA). Re-run the benchmark of record on the
   production GPU, old and new ball settings alike, before switching.
4. **AWS GPU quota**: still 0 in ap-south-1 (support case open), so no AWS GPU machine can start yet.

Target: results within 30-40 min of the final whistle, at about $5-6 per 60-min match on on-demand
T4 machines or about $2 on spot machines.

Every change is logged in `wiki/audit/product-change-log.md` (and infrastructure changes in
`wiki/audit/infra-change-log.md`).
