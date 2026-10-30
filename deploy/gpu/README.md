# Deploying on NVIDIA GPU machines (production)

Production runs the same pipeline as the MacBook ([../mac/](../mac/README.md)) with the compute
profile `gpu`: player detection 8 frames per model call, ball search tiles 32 per call, both
detectors as half-precision TorchScript traces, the identity model on the GPU, and both cameras
tracked at the same time. Results are close to the Mac's but not identical (NVIDIA and Apple chips
round differently); see "Not done yet" before trusting ball numbers.

What is in this folder:

- `Dockerfile`: the GPU image (PyTorch 2.8 + CUDA 12.8, cv2 pinned to the Mac's 4.10; runs
  `run_game --compute-profile gpu` by default).
- `cloud_tests/`: the Modal scripts that produced every GPU measurement ([README](cloud_tests/README.md)).

GPU-only Python code lives in the package, in `product_pipeline/src/product_pipeline/gpu/`.

## Machines

A T4 machine with 4 vCPUs (AWS g4dn.xlarge, $0.579/h on demand in Mumbai, about $0.22/h spot on
2026-10-13). Measured: 8 vCPUs were no faster, and an L4 (g6.xlarge) only 4-10% faster. Peak GPU
memory was 10.1 GB, within a T4's 16 GB.

## Build the image

From the repo root:

```bash
docker build -f deploy/gpu/Dockerfile -t skillytics-gpu product_pipeline
```

Model weights are not baked in: mount them at `/models` (restore them as `models/README.md` explains).

## One match on one GPU

```bash
docker run --gpus all -v ~/skillytics/models:/models -v <data>:/data skillytics-gpu \
  <run_game inputs> --output-dir /data/out
```

About 9-10 h for a 60-min two-camera match on one T4; split it across GPUs instead.

## A match split across several GPUs

Same `run_game` inputs everywhere; `K` runs from 0 to `N-1`, one slice per GPU machine:

```bash
# on each GPU machine
docker run --gpus all --entrypoint python -v ~/skillytics/models:/models -v <data>:/data skillytics-gpu \
  -m product_pipeline.gpu.match_chunks chunk --chunk-index K --chunks N <run_game inputs> \
  --compute-profile gpu --output-dir /data/chunks/chunk_K
# once every slice is done, anywhere (CPU is enough)
python -m product_pipeline.gpu.match_chunks merge --chunks-dir chunks --output-dir bundle
# the whole-match stages, on one GPU machine; without --ball-weights (the bundle holds the ball tracks)
docker run --gpus all -v ~/skillytics/models:/models -v <data>:/data skillytics-gpu \
  <run_game inputs> --reuse-detections-from /data/bundle --output-dir /data/game
```

Each slice tracks players and the ball on both cameras over its stretch plus a warm-up, and stores
the identity appearance features of its player boxes; `merge` stitches the slices; the last command
runs identity, statistics and renders over the whole match. How it works and what it was checked
against: `product_pipeline/MATCH_CHUNKS_2026_10_13.md`.

A worker job takes `"settings": {"compute_profile": "gpu"}`.

## Live: a match processed while it is recorded

A ground published with `--processing live` ([../ground/README.md](../ground/README.md), section
6) is tracked in slices while the match is played (`product_pipeline/gpu/live_slices.py`):

1. The Pi uploads each camera's recording as 60-s segments. Every segment's sidecar sends an S3
   event; the ingest records the segment and queues a **slice job** as soon as both cameras cover
   a 2.5-min slice (4,440 frames).
2. A GPU worker runs the slice: it fetches only the segments the slice and its warm-up need,
   tracks players and the ball on both cameras (`match_chunks slice`), stores the identity
   features, and encodes its stretch of both cameras for the app (`gpu/app_replay.py`; it seeks
   to just before the stretch, so the warm-up frames are not decoded).
3. When the manifest lands (the match is over), the rest of the match becomes **tail slices** of
   40 s, which finish in minutes, and the ingest joins the whole videos meanwhile.
4. The last slice to finish queues the **finish job** (once: a conditional S3 write): it joins
   the slices, runs identity, statistics and reports over the whole match
   (`run_game --reuse-detections-from`), draws no review videos (`--videos none`, the ground
   default) and joins the app's footage pieces (`replay/left.mp4`, `replay/right.mp4`). It runs no
   model (the slices carry the identity features and the ball tracks), so it runs with the
   standard profile on a CPU machine with the memory, from its own queue (`skillytics-finish-jobs`,
   `product-ground-ingest run --finish-queue-url`): a T4 machine's 16 GB is not enough
   ([../aws/pilot/README.md](../aws/pilot/README.md), "Finish memory").

Expected time after the final whistle for a 60-min match, from the QF-1 run (1080p at 30 fps) with
the 2026-10-15 ball speed-ups, not yet measured live: about 43 min on 10 T4s (P95 48) and about 52
min on 8 (P95 58), so 8-10 T4s meet a 60-min target (the AWS GPU quota has to allow that many).
The last full slice sets it, not the 40-s tail slices: `plan_slices` queues a slice only once the
uploaded frames pass its end, so the slice that ends in the match's last 2.5 min is queued when the
segment after its end has uploaded (about 1 min), between about 1 min before and 1 min after the
whistle. It takes 20-30 min (QF-1's slices took 24-37 min before the speed-ups), then the finish
about 15 min (about 8 for a 24-min match): about 41 min after the whistle (P95 45) however many
GPUs run. The tail slices take about 8-11 min. During the match a slice arrives every 2.5 min and
takes about 25, so about 10 run at once; with fewer GPUs the slices wait for one, and the wait
grows through the match. More than 10 T4s barely help. The medians and P95s come from
[live_after_whistle.py](live_after_whistle.py) (the real `plan_slices` over match lengths of 57.5-62.5 min, segments
landing 1 min after they close, GPU workers already running).

**The Pi's format changes this** (estimated, not run on a T4:
[LIVE_12MP_COSTING_2026_10_17.md](../../product_pipeline/LIVE_12MP_COSTING_2026_10_17.md)). The Pi
records 12 MP at 15 fps, and LivePlan counts frames: a slice is 4.9 min of match, and a 12-MP frame
costs about 1.25-1.65 times a 1080p one on a T4 with 4 vCPUs. With LivePlan as it is, about 47 / 52
min after the whistle (median / P95) if the CPUs keep up and 58 / 65 if not, on 8-12 T4s alike;
with slices set to 2.5 min of match, 36 / 39 to 48 / 54 on 10 T4s. The 1080p numbers above also leave
out the app's footage each slice encodes: with it, 8 T4s give 55.5 / 61.0.

Run the GPU workers (and the finish worker) with `--visibility-timeout-seconds 900`: `job_worker`
extends a running job's message every 5 min, so a worker that dies hands its slice to another within
15 min. A worker that cannot extend it (the first AWS run's finish, thrashing for memory, stopped
extending it, and a second machine started the same finish) retries every 15 s and, a minute before
the message would become visible again, stops the job (`ABANDONED` in its log): it records no
failure, leaves the message for SQS to hand on, and clears the job's work directory.

A slice that fails 3 times (the queue's `maxReceiveCount`) goes to the dead-letter queue and its
match cannot finish. The worker records each attempt in the slice's `failed.json` (attempt,
`gave_up` on the last), the ingest marks the match stalled in its `ingest_status.json`, and a
CloudWatch alarm watches the dead-letter queue ([../ground/README.md](../ground/README.md),
section 6). Redriving the slice after a fix clears the stall. A failed slice or finish removes its
work directory, so failures do not fill the worker's disk.

Tested on the Mac (`product_pipeline/tests/test_live_slices.py`): a real 48-s two-camera H.264
recording, cut into Pi-style segments by the uplink's own code, goes through the ingest, slice
jobs and the finish; the result matches one run over the whole video, and the app's footage has
every frame. Not yet run on AWS.

## Measured

- `product_pipeline/GPU_COMPUTE_PROFILE_2026_10_13.md`: the gpu profile, both cameras at once,
  speed on T4 and L4, the ball benchmark on NVIDIA.
- `product_pipeline/MATCH_CHUNKS_2026_10_13.md`: splitting a match, identity in the slices,
  identity at full-match size.

## Not done yet

See [../README.md](../README.md), "Status": running live processing on AWS, the ball tracker's
speed, the ball benchmark on the production GPU, and the AWS GPU quota.
