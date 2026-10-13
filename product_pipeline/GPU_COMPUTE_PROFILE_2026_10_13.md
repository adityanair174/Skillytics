# GPU compute profile: cloud GPU runtime and parity (2026-10-13)

The pipeline gains a `gpu` compute profile for NVIDIA machines (`run_game --compute-profile gpu`).
The default, `standard`, is the validated Mac path and is unchanged. The profile changes how the
models run, never what the pipeline decides: same frames, tiles, thresholds and tracking steps.

## Why

`run_game` already runs on an NVIDIA GPU as it is (RF-DETR picks CUDA itself), but the standard
profile drives the models one image at a time from Python. A cloud GPU machine has few, slow CPU
cores, and that launch overhead, not the GPU, then sets the speed: a T4 sat at 0% use and found
players at 0.55 frames/s against the MacBook's 8.7.

## What the gpu profile changes

| | `standard` (default) | `gpu` |
|---|---|---|
| Player detector | 1 frame per call | 8 frames per call (tracking still frame by frame) |
| Ball tracker broad search | 1 tile per call | 32 tiles per call (the local search stays 1 ROI per call) |
| Detector form | as before | half-precision TorchScript traces of that fixed batch size; short batches padded; image conversion on the GPU |
| ReID appearance model (OSNet) | CPU | GPU |

Without CUDA the gpu profile refuses to start. `tests/test_compute_profile.py` checks that batched
player frames and batched ball tiles give the same tracks as one-at-a-time.

Full precision was tried and dropped: on the 30-s slice an L4 took 394 s (half precision: 299 s),
a T4 ran out of its 16 GB, and the ball benchmark was no better (395 / 63 / 104 against 397 / 64 /
106, columns as in the parity table below).

## How to run it

- `python -m product_pipeline.run_game ... --compute-profile gpu`
- launcher: `compute_profile: gpu` in the launch YAML; worker job: `"settings": {"compute_profile": "gpu"}`
- image: `docker build -f Dockerfile.gpu -t skillytics-gpu .` (PyTorch 2.8 + CUDA 12.8, defaults
  to the gpu profile, cv2 pinned to the Mac's 4.10; mount the weights at `/models`)
- the cloud runs below: `scripts/modal_gpu/` (Modal, a separate tool, not a pipeline dependency)

## Speed: 30-s Pro Kick practice slice, both cameras

`prokick_practice_cam{0,1}_1790_30s.mp4`, practice session, ReID identity, production ball config.
GPU machines had 4 CPUs (like an AWS g4dn.xlarge / g6.xlarge). Seconds per stage, from each run's
manifest:

| Stage | MacBook, standard | T4, gpu | L4, gpu |
|---|---|---|---|
| Player detection + tracking | 222 | 54 | 48 |
| ReID identity | 68 | 36 | 40 |
| Ball tracking | 674 | 181 | 154 |
| Renders (overlay + field map videos) | 35 | 49 | 55 |
| **Total** | **1,000** | **321** | **299** |

About 3x the MacBook, which is still about 10-11x real time on one GPU: a 60-min two-camera match
would take 10-11 h on one T4 (about $6 at the on-demand g4dn.xlarge price, $0.579/h in Mumbai).
The renders run on the CPU and were slower on the 4-core GPU machines than on the MacBook.

## Parity: does the gpu profile give the same answers?

### The practice slice, full `run_game`

| | MacBook, standard | T4, gpu | L4, gpu |
|---|---|---|---|
| Confirmed players | 6 of 6 tracks | 6 of 7 | 6 of 7 |
| Distances (m) | 26, 26, 24, 23, 20, 17 | 26, 26, 24, 23, 20, 16 | 26, 26, 24, 23, 20, 16 |
| Frames with a ball shown (of 900) | 722 | 718 | 717 |

The extra GPU track is an unconfirmed fragment; it is left out of every chart and stat.

### Paired ball benchmark (paired_benchmark_v2, production post stack)

Production ball config on every clip. Columns: the validated MacBook run (standard profile; the
"promoted" column of `BALL_TRACKER_STATIC_SPOTS_PITCH_FILTER_2026_10_12.md`), then an L4 running
the unchanged standard profile, then an L4 running the gpu profile. Night clips without the pitch
filter, as on the Mac.

| Clip | Found (loose) | IoU >= 0.25 | False sightings |
|---|---|---|---|
| anchor_jan19_cam0 | 72 / 71 / 71 of 80 | 16 / 14 / 14 of 25 | 21 / 19 / 20 of 47 |
| anchor_jan19_cam1 | 56 / 54 / 54 of 58 | 12 / 11 / 12 of 17 | 17 / 17 / 16 of 54 |
| jan19_g2_cam0 | 30 / 31 / 31 of 34 | 4 / 3 / 4 of 7 | 6 / 8 / 9 of 56 |
| jan19_g2_cam1 | 54 / 53 / 54 of 63 | 12 / 11 / 11 of 18 | 2 / 2 / 2 of 18 |
| night_cam0 | 36 / 33 / 34 of 48 | 13 / 11 / 10 of 24 | 7 / 5 / 5 of 30 |
| night_cam1 | 13 / 13 / 14 of 26 | 9 / 9 / 9 of 21 | 32 / 29 / 30 of 132 |
| prokick_game1_cam0 | 35 / 34 / 35 of 41 | 2 / 2 / 2 of 7 | 0 / 2 / 2 of 29 |
| prokick_game1_cam1 | 17 / 17 / 17 of 18 | 0 / 0 / 0 of 3 | 17 / 18 / 18 of 80 |
| qf1_cam0 | 51 / 49 / 49 of 61 | 0 / 0 / 0 of 2 | 1 / 1 / 1 of 13 |
| qf1_cam1 | 39 / 38 / 38 of 45 | 3 / 2 / 2 of 9 | 4 / 3 / 3 of 53 |
| **Total** | **403 / 393 / 397 of 474** | **71 / 63 / 64 of 133** | **107 / 104 / 106 of 512** |

On the same L4 the gpu profile scores like the unchanged code (397 / 64 / 106 against
393 / 63 / 104), so it is faithful. The drop from the MacBook (71 -> 63 IoU hits, 403 -> 393
found, false sightings level) comes with the NVIDIA machine itself, gpu profile or not: the
tracker follows its own past detections, so small numeric differences in the detector's scores
grow into different tracks. Every Mac-tuned ball number is therefore a Mac number; before a GPU
machine becomes the production runner, the ball benchmark of record (ADR-0004) needs re-running
there, old and new configs alike.

On the L4 the gpu profile also took 1,804 s for the ten clips against the standard profile's
2,949 s (wall time per clip, including model loading and scoring).

## Next: making it fast enough to scale

Not done yet; each needs its own check that the answers do not change:

1. run the two cameras at the same time (they run one after the other today);
2. split a match into chunks across several GPUs;
3. skip the debug renders in production runs;
4. detect players at a lower frame rate;
5. compile the detectors with TensorRT.

## Reproduce

`scripts/modal_gpu/README.md` lists the volume inputs. Then:

```bash
modal run --detach product_pipeline/scripts/modal_gpu/slice_runtime.py
modal run --detach product_pipeline/scripts/modal_gpu/ball_parity.py
modal run --detach product_pipeline/scripts/modal_gpu/ball_parity.py --profile standard
```

The MacBook numbers are `output/gpu_bench_mac_30s/run_manifest.json` (same slice, standard
profile) and the validated Mac paired-benchmark run of the production config.
