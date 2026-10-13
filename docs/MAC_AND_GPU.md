# Mac or GPU machine: what to run where, and what is still open

Last updated 2026-10-13.

## One codebase, two ways to run it

There is no separate "Mac code" and "GPU code". The MacBook and an NVIDIA GPU machine run the
same pipeline; one setting, the **compute profile**, decides how the models run.

| | MacBook (development, checking results) | NVIDIA GPU machine (production) |
|---|---|---|
| Setting | `--compute-profile standard`: the default, nothing to set | `--compute-profile gpu` |
| How the models run | one image per call, full precision, on the Apple GPU | batched, half precision, traced; both cameras at once; identity model on the GPU |
| How to start it | `./scripts/run_skillytics.sh` (launch YAML `compute_profile: standard`) | the GPU Docker image `product_pipeline/Dockerfile.gpu`, which sets `--compute-profile gpu` for you; a worker job takes `"settings": {"compute_profile": "gpu"}` |
| A long match | one machine | split across several GPUs (commands below) |
| Results | the validated reference | close to the Mac's, not identical: NVIDIA and Apple chips round differently |

You cannot pick the wrong one by accident on the Mac: the gpu profile refuses to start without an
NVIDIA GPU. The standard profile does run on a GPU machine, but slowly (on a cloud T4, player
detection about 70 times slower than the gpu profile, ball tracking 1.6 times), so production must
use the GPU image.

## Where the GPU code is

Everything below is on branch `feature/prokick-marking3-calibration`
([PR #13](https://github.com/adityanair174/Skillytics/pull/13)), which is stacked on
`feature/calibration-pose-recovery`. It is **not** on `feature/pilot-release-candidate` or `main`
until those pull requests merge.

## Status

Done and measured (T4 GPUs with 4 CPUs, like an AWS g4dn.xlarge):

| Piece | What it gives | Record |
|---|---|---|
| GPU compute profile | about 3 times the MacBook's speed per GPU; the same answers as the Mac code run on the same NVIDIA machine | `product_pipeline/GPU_COMPUTE_PROFILE_2026_10_13.md` |
| Both cameras at once | 9-16% faster, byte-identical outputs, same GPU memory (10.1 GB) | same record |
| A match split across GPUs | 4.9-min practice: 47.5 min on one GPU, 24.6 min on four, the same players and stats | `product_pipeline/MATCH_CHUNKS_2026_10_13.md` |
| Identity features computed in the slices | the finish no longer reads video for identity; identical identity results | same record |

Not done yet, in order:

1. **Identity stage scaling** (mostly done). Its pairwise steps were rewritten with byte-identical
   output: a 60-min match now takes about 12 min instead of about 3 h. The rest is the goal-zone
   linker, whose output grows with the square of match length; bounding it changes identity
   results, so it needs validating on the identity GT first.
2. **Videos**: split the rendering across machines and/or render only the videos the app uses.
3. **Production orchestration**: today the slices run from a Modal test script
   (`product_pipeline/scripts/modal_gpu/chunked_match.py`). Production needs the AWS job queue to
   send slice jobs to several GPU workers, then the finish job.
4. **Ball benchmark on the production GPU**: every ball number so far was measured on the Mac
   (71 position-checked hits there against 63-64 on NVIDIA). Re-run the benchmark of record on the
   production GPU, old and new ball settings alike, before switching.
5. **AWS GPU quota**: still 0 in ap-south-1 (support case open), so no AWS GPU machine can start yet.

Target: results within 30-40 min of the final whistle, at about $5-6 per 60-min match on
on-demand T4 machines or about $2 on spot machines.

## Commands

On the Mac (the reference path):

```bash
./scripts/run_skillytics.sh
```

On one GPU machine, a whole match:

```bash
docker build -f Dockerfile.gpu -t skillytics-gpu product_pipeline
docker run --gpus all -v ~/skillytics/models:/models -v <data>:/data skillytics-gpu <run_game inputs> --output-dir /data/out
```

On several GPU machines, a match split into N slices (same run_game inputs everywhere):

```bash
# on each GPU, K = 0 .. N-1
python -m product_pipeline.match_chunks chunk --chunk-index K --chunks N <run_game inputs> --compute-profile gpu --output-dir chunks/chunk_K
# once all slices are done, anywhere
python -m product_pipeline.match_chunks merge --chunks-dir chunks --output-dir bundle
# the whole-match stages; without --ball-weights (the bundle already holds the ball tracks)
python -m product_pipeline.run_game <run_game inputs> --compute-profile gpu --reuse-detections-from bundle --output-dir game
```

In the GPU image, run the slice and merge commands with `--entrypoint python` and
`-m product_pipeline.match_chunks ...`.

More detail: `product_pipeline/README.md`, sections "GPU machines: the compute profile" and
"Splitting a match across GPUs"; every change is logged in `wiki/audit/product-change-log.md`.
