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

A worker job takes `"settings": {"compute_profile": "gpu"}`; the AWS job queue does not yet send
slices to several workers (below).

## Measured

- `product_pipeline/GPU_COMPUTE_PROFILE_2026_10_13.md`: the gpu profile, both cameras at once,
  speed on T4 and L4, the ball benchmark on NVIDIA.
- `product_pipeline/MATCH_CHUNKS_2026_10_13.md`: splitting a match, identity in the slices,
  identity at full-match size.

## Not done yet

See [../README.md](../README.md), "Status": the goal-zone linker, the videos, production
orchestration, the ball benchmark on the production GPU, and the AWS GPU quota.
