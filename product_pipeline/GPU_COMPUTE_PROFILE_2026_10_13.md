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
| Detector form | as before | half-precision TorchScript traces of fixed batch sizes (ball searches: 8, 16, 24 or 32 tiles, the smallest that holds the search, padded up to it); image conversion on the GPU, with one wait for the GPU per ball model call (2026-10-15) |
| ReID appearance model (OSNet) | CPU | GPU |

Without CUDA the gpu profile refuses to start. `tests/test_compute_profile.py` checks that batched
player frames and batched ball tiles give the same tracks as one-at-a-time.

Full precision was tried and dropped: on the 30-s slice an L4 took 394 s (half precision: 299 s),
a T4 ran out of its 16 GB, and the ball benchmark was no better (395 / 63 / 104 against 397 / 64 /
106, columns as in the parity table below).

## How to run it

- `python -m product_pipeline.run_game ... --compute-profile gpu`
- launcher: `compute_profile: gpu` in the launch YAML; worker job: `"settings": {"compute_profile": "gpu"}`
- image: `docker build -f deploy/gpu/Dockerfile -t skillytics-gpu product_pipeline` (PyTorch 2.8 + CUDA 12.8, defaults
  to the gpu profile, cv2 pinned to the Mac's 4.10; mount the weights at `/models`)
- the cloud runs below: `deploy/gpu/cloud_tests/` (Modal, a separate tool, not a pipeline dependency)

## Speed: 30-s Pro Kick practice slice, both cameras

`prokick_practice_cam{0,1}_1790_30s.mp4`, practice session, ReID identity, production ball config.
The GPU containers reserved 4 CPUs but, as measured afterwards, could use up to 20: Modal's plain
`cpu=4.0` is a reservation, not a cap. "Both cameras at once" below re-measures with hard caps that
match AWS machines. Seconds per stage, from each run's manifest:

| Stage | MacBook, standard | T4, gpu | L4, gpu |
|---|---|---|---|
| Player detection + tracking | 222 | 54 | 48 |
| ReID identity | 68 | 36 | 40 |
| Ball tracking | 674 | 181 | 154 |
| Renders (overlay + field map videos) | 35 | 49 | 55 |
| **Total** | **1,000** | **321** | **299** |

About 3x the MacBook, which is still about 10-11x real time on one GPU: a 60-min two-camera match
would take 10-11 h on one T4 (about $6 at the on-demand g4dn.xlarge price, $0.579/h in Mumbai).
The renders run on the CPU and were slower on the GPU machines than on the MacBook.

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
2,949 s (wall time per clip, including model loading and scoring; uncapped CPUs, as above).

## Both cameras at once (added the same day)

Under the gpu profile the two cameras' player detection, identity split and ball tracking now run
at the same time, on two threads (`parallel_cameras.py`). They share each model, which serves one
call at a time, so GPU memory stays that of one camera, while one camera's video decoding and
tracking overlap the other's model calls. The tracking library numbers tracks from one
process-wide counter, so the player track ids are renumbered to what one camera after the other
gives, and each traced model is warmed up before the first frame, so that no camera's frames run on
the trace's unoptimised first calls. `--sequential-cameras` runs the cameras one after the other.

Same 30-s slice, one container per row running both modes on the same hardware, CPUs capped like
the AWS machine named. Seconds per stage, from each run's manifest (at once / one after the other):

| Machine | Player detection | Identity | Ball tracking | Renders | **Total** | Saved |
|---|---|---|---|---|---|---|
| T4, 4 vCPU (g4dn.xlarge) | 45 / 48 | 28 / 37 | 146 / 179 | 49 / 49 | **268 / 313** | 14% |
| T4, 8 vCPU (g4dn.2xlarge) | 48 / 48 | 30 / 31 | 147 / 175 | 48 / 45 | **273 / 299** | 9% |
| L4, 4 vCPU (g6.xlarge) | 42 / 42 | 40 / 43 | 120 / 163 | 55 / 59 | **256 / 307** | 16% |
| L4, 8 vCPU (g6.2xlarge) | 41 / 41 | 36 / 37 | 116 / 152 | 54 / 54 | **247 / 284** | 13% |

- **Same results.** In every container the two modes wrote the same output files byte for byte,
  apart from `post_game_report.json`, which differs only in run metadata (run id, timestamps,
  output folder). An earlier set of runs added a repeat of the one-after-the-other mode, which
  matched too. Once, on one L4 machine, 4 of 1,800 ball frames carried a slightly different
  confidence (0.375 against 0.379, say) with every position and every other output identical: the
  GPU's own rounding, not seen in the 16 comparisons of the final build.
- **Same GPU memory:** 10.1 GB peak in both modes (`runtime.cuda_peak_memory_gb`), within a T4's 16 GB.
- **Where the time goes.** Player detection does not speed up: the GPU is the limit there (a T4
  needs about 200 ms per 8-frame batch of the large player model). Ball tracking gains most, yet
  over a whole run the GPU is busy only about half the time on a T4 and a quarter on an L4. The
  likely reason is that each camera's per-frame tracking logic is Python, which runs one thread at
  a time, so the two cameras take turns at it. More CPUs do not help (8 vCPUs were within 4% of 4),
  and the GPU type matters little: an L4 is 4-10% faster than a T4 here.
- **Machines vary.** L4 containers took 190 s to 256 s at once on different hosts, so only
  same-container comparisons count.
- **Ball benchmark after the warm-up:** 396 found / 64 IoU>=0.25 / 106 false sightings, against
  397 / 64 / 106 before it.

For a 60-min two-camera match on one T4 with 4 vCPUs that is about 8.9 h instead of 10.4 h
(about $5.20 instead of $6 at $0.579/h).

## Next: making it fast enough to scale

Done: the two cameras at the same time (above, 9-16%). Not done yet; each needs its own check that
the answers do not change:

1. split a match into chunks across several GPUs: the only step that scales with the number of
   GPUs, since one GPU is held back by per-frame tracking logic, not by its own speed (started
   the same day: `MATCH_CHUNKS_2026_10_13.md`);
2. skip the debug renders in production runs (renders are 18-21% of a GPU run);
3. detect players at a lower frame rate, or compile the player detector with TensorRT (detection
   is limited by the GPU);
4. move the ball tracker's per-frame logic out of Python's single lane (separate processes per
   camera would load the models twice: about 20 GB, more than a T4 has). Superseded by the
   profile below: on a real match the ball tracker is held back by the GPU, not by Python.

## Where ball tracking's time goes on a real match (profile, 2026-10-14)

Ball tracking is about 80% of a slice's time on the 24-min QF-1 match
(`MATCH_CHUNKS_2026_10_13.md`). `deploy/gpu/cloud_tests/ball_profile.py` tracked the ball over 60 s
of QF-1 (frames 9000-10800, real play), production setting, gpu profile, on a T4 with 4 CPUs (an AWS
g4dn.xlarge), with stage timers, a sampling profile (pyinstrument), GPU utilisation (NVML every
100 ms) and CPU time. The tracker ran unchanged (the same ball frames in every run).

| | One camera | Both cameras at once (as slices run) |
|---|---|---|
| Time per frame | 120 ms | 217 ms per pair (one after the other would be about 240) |
| GPU busy | 73% (median 70%) | 87% (median 92%) |
| CPU cores busy (of 4) | 1.2 | 1.6 |

One camera, by stage (sampling profile, 222 s):

| Stage | Share |
|---|---|
| Model calls (RF-DETR forward, half-precision trace) | about 67% |
| `crop_up[:, :, ::-1].copy()` before each model call (BGR to RGB) | about 18% |
| RF-DETR `predict`'s per-image loop (a GPU sync per image, then normalise and resize each) | about 6% |
| Crop upscale (`cv2.resize`) | about 2% |
| Frame decoding | about 2% |
| The tracker's own logic, projection, motion scores | about 1-2% |

- **Where the model time goes:** the 32-tile broad search. It ran 467 times in 1,800 frames
  (whenever the local search loses the ball, plus the periodic sweeps), with 56 static-spot surveys
  and 53 full-frame searches: 576 batch calls of about 260 ms each, about 8 ms per tile. The local
  search (1,492 frames) costs about 11 ms a frame.
- **Corrections to this record:** on real match footage the ball tracker is held back by the GPU,
  not by per-frame Python logic. The earlier "GPU busy about half the time" was measured over the
  practice slice's whole run (player detection, identity and renders included), where the ball is
  followed locally far more of the time. Both cameras at once are limited by the shared GPU, not
  by Python's single lane (1.6 cores busy): separate processes per camera would not help.
- **What follows:** removing the copy (flip the channels on the GPU instead) and RF-DETR's
  per-image loop (batched preparation, one copy back per batch, the same filtering) give the same
  answers and save up to about a fifth of one camera's time, less with both cameras since the GPU
  is then nearly full. The big lever is the model call itself: a TensorRT half-precision engine
  (Roboflow lists RF-DETR-B at 6.0 ms per image on a T4 with TensorRT 10 FP16 at batch 1, rfdetr
  1.0.7 on PyPI; about 8 ms per tile here at batch 32), fewer tiles per sweep, or a faster GPU,
  which now matters for the ball tracker. Each changes the numbers slightly and needs the ball
  benchmark of record. (Done: the same-answer changes, next section.)

## Same answers, less waiting: how the ball model is fed (2026-10-15)

Two changes to the gpu profile's ball detector, from the profile above. Neither changes a number:

- each upscaled tile goes to the GPU as it is and its colour channels are swapped there, instead
  of being copied on the CPU first;
- in place of RF-DETR's `predict`, the same steps in the same order on the same tensors
  (normalise, resize, the trace, postprocess, the score threshold) without its waits for the GPU
  on every image (its pixel check, the normalisation's constants and check, three copies back per
  image): one copy back per model call, queued before the model is released and waited for on
  its own, so the other camera's call runs right behind it on the GPU.

`deploy/gpu/cloud_tests/ball_speed_ab.py`: the code before and after, taking turns on one T4 with
4 CPUs (an AWS g4dn.xlarge), the same 60 s of QF-1 (frames 9000-10800), production setting:

| | Before | After |
|---|---|---|
| One camera | 116 ms a frame, GPU 71% busy | **94 ms** (19% less), GPU 87% busy |
| Both cameras at once | 205 ms a frame pair, GPU 86% busy | **185 ms** (10% less), GPU 95% busy |
| Ball output, every frame of both cameras | | byte-identical to before |

`tests/test_compute_profile.py` checks the new path against rfdetr's own `predict` (run on the CPU:
the same boxes and scores, image by image) and that padded batches map back to their tiles. The
standard (Mac) profile is untouched: it still calls `predict` on the same RGB copies.

## Ball searches in batches that fit (2026-10-15)

A broad search skips the tiles wholly off the pitch: on QF-1 the left camera's sweeps have 28 real
tiles of 32, the right camera's 23, and full-frame searches 15. Every call still computed 32, so
28% of the tile model's work was padding, and a trace's time grows with its batch: 61 ms at 8
tiles, 118 at 16, 178 at 24, 236 at 32 on a T4 (`deploy/gpu/cloud_tests/ball_tensorrt.py`, on the
tracker's real inputs). The gpu profile now keeps traces of 8, 16, 24 and 32 tiles
(`TILE_BATCH_STEP`) and a search uses the smallest that holds its tiles, padded up to it.

| QF-1, 60 s, one T4 with 4 CPUs | Before (same-answer changes above) | After |
|---|---|---|
| One camera | 94 ms a frame | **87 ms** |
| Both cameras at once | 185 ms a frame pair | **152 ms** (18% less), GPU 95% busy |
| Detector start-up | 18 s | 35 s (more traces to warm up) |

**Not byte-identical.** Each batch size runs its own GPU kernels, which round differently in half
precision. On the ten benchmark clips four are identical; five differ only in rounding (scores by
up to 0.0005, boxes by up to 0.25 px, the ball shown on the same frames); on jan19_g2_cam0 the
tracker took another path for a few frames and 3 of its 1,350 frames change whether the ball is
shown. (QF-1's left camera above came out byte-identical: its sweeps, 28 tiles, still use the
32-tile trace.)

**Same benchmark score.** The ball benchmark of record on T4s (`ball_parity.py --gpu T4`, its first
run on the production GPU) scores exactly the same before and after, on every clip, and level with
the L4 run of 2026-10-13 (397 / 64 / 106). Columns: the validated MacBook run, then T4 gpu profile
before, then after, then the TensorRT engines (`gpu-tensorrt`, next section):

| Clip | Found (loose) | IoU >= 0.25 | False sightings |
|---|---|---|---|
| anchor_jan19_cam0 | 72 / 71 / 71 / 72 of 80 | 16 / 14 / 14 / 15 of 25 | 21 / 20 / 20 / 20 of 47 |
| anchor_jan19_cam1 | 56 / 53 / 53 / 53 of 58 | 12 / 12 / 12 / 11 of 17 | 17 / 16 / 16 / 18 of 54 |
| jan19_g2_cam0 | 30 / 31 / 31 / 31 of 34 | 4 / 4 / 4 / 4 of 7 | 6 / 9 / 9 / 9 of 56 |
| jan19_g2_cam1 | 54 / 55 / 55 / 57 of 63 | 12 / 11 / 11 / 12 of 18 | 2 / 2 / 2 / 2 of 18 |
| night_cam0 | 36 / 34 / 34 / 31 of 48 | 13 / 10 / 10 / 10 of 24 | 7 / 5 / 5 / 6 of 30 |
| night_cam1 | 13 / 14 / 14 / 14 of 26 | 9 / 9 / 9 / 10 of 21 | 32 / 29 / 29 / 28 of 132 |
| prokick_game1_cam0 | 35 / 35 / 35 / 35 of 41 | 2 / 2 / 2 / 2 of 7 | 0 / 2 / 2 / 1 of 29 |
| prokick_game1_cam1 | 17 / 17 / 17 / 17 of 18 | 0 / 0 / 0 / 0 of 3 | 17 / 18 / 18 / 17 of 80 |
| qf1_cam0 | 51 / 48 / 48 / 49 of 61 | 0 / 0 / 0 / 0 of 2 | 1 / 1 / 1 / 2 of 13 |
| qf1_cam1 | 39 / 38 / 38 / 37 of 45 | 3 / 2 / 2 / 2 of 9 | 4 / 3 / 3 / 3 of 53 |
| **Total** | **403 / 396 / 396 / 396 of 474** | **71 / 64 / 64 / 66 of 133** | **107 / 105 / 105 / 106 of 512** |

## TensorRT on trial: compute profile `gpu-tensorrt` (2026-10-15)

`deploy/gpu/cloud_tests/ball_tensorrt.py` on a T4 with 4 CPUs, on the tracker's real model inputs
from QF-1 (frames 9000-9300, both cameras; the model sees 560 x 560 pixels):

| Model call | Half-precision trace | TensorRT 10.13 engine, half precision |
|---|---|---|
| 32 tiles | 227-236 ms (7.4 ms a tile) | 186 ms (5.8 ms a tile) |
| 1 crop (local search) | 9.5-10.0 ms | 5.9 ms |

- **About a fifth of a broad search, two fifths of a local search.** Roboflow's 6.0 ms is one
  image at a time; at 32 tiles the trace already keeps the T4's half-precision units full.
- **Its numbers move more.** Against a full-precision run of the same weights (256 real images),
  the trace's scores move by at most 0.021 (mean 0.0008), TensorRT's by at most 0.026 (mean
  0.0017). At the raw threshold (0.06) 11 of about 200 detections land on the other side with
  TensorRT, 2 with the trace; at the local (0.18) and global (0.27) thresholds 1 and 0 with
  TensorRT, 0 and 0 with the trace; boxes move under 0.35 px.
- **Engines in the traces' sizes.** One engine for any number of images does not export (rfdetr's
  projector LayerNorm needs a fixed shape for ONNX), so there is one per batch size: 1, 8, 16, 24
  and 32 images, sharing one working memory since the detector runs one call at a time. They are
  built on first use for the GPU model and TensorRT version at hand and kept in a cache folder
  (`SKILLYTICS_TENSORRT_CACHE`, `gpu/ball_tensorrt.py`): 12.5 min for the five on a T4, then
  12 s to load.

`--compute-profile gpu-tensorrt` is `gpu` with these engines in place of the traces; `gpu` stays the
default. QF-1, 60 s, one T4 with 4 CPUs, the two taking turns on the same machine:

| | gpu (traces) | gpu-tensorrt |
|---|---|---|
| One camera | 93 ms a frame | **76 ms** (18% less) |
| Both cameras at once | 165 ms a frame pair | **135 ms** (18% less), GPU 94% busy |

On the ball benchmark of record on T4s (table above) it scores 396 found / 66 IoU >= 0.25 / 106
false sightings against the traces' 396 / 64 / 105: level in total, but it moves more per clip
than faithful runs do (found -3 to +2, against about +-1 between the traces on a T4 and an L4, or
between the gpu and standard profiles), in both directions.

Before it can be the default: TensorRT 10.13 in the GPU image (`tensorrt-cu12==10.13.3.9`, not
added yet), engines built once per GPU type and release and shipped with the workers (12.5 min is
too long to build at every worker start), and a decision to accept numbers that differ slightly
from the traces'. TensorRT 11 drops the half-precision switch used here (its networks are strongly
typed), so moving to it means exporting a half-precision ONNX model.

## Reproduce

The ball tracker's profile: `modal run deploy/gpu/cloud_tests/ball_profile.py` (outputs under
`/ball_profile/<tag>/` on the volume; the 2026-10-14 numbers were taken with the code before the
2026-10-15 changes, which timed `predict` instead of `_gpu_predict`). The before/after comparison:
the commit before and the commit with the change, each tarred as in `cloud_tests/README.md` and
uploaded as `/code_ab_before.tar.gz` and `/code_ab_after.tar.gz`, then
`modal run deploy/gpu/cloud_tests/ball_speed_ab.py --builds "before=code_ab_before.tar.gz,after=code_ab_after.tar.gz"`.

`deploy/gpu/cloud_tests/README.md` lists the volume inputs. Then:

```bash
modal run --detach deploy/gpu/cloud_tests/slice_runtime.py --variants "gpu,gpu --sequential-cameras" --cpus 4,8
modal run --detach deploy/gpu/cloud_tests/ball_parity.py
modal run --detach deploy/gpu/cloud_tests/ball_parity.py --profile standard
```

The 2026-10-15 runs (each code version tarred and uploaded under its own name):

```bash
modal run --detach deploy/gpu/cloud_tests/ball_tensorrt.py --code <tarball>
modal run --detach deploy/gpu/cloud_tests/ball_parity.py --gpu T4 --code <tarball> --tag <name>
modal run --detach deploy/gpu/cloud_tests/ball_parity.py --gpu T4 --profile gpu-tensorrt --code <tarball> --tag <name>
modal run --detach deploy/gpu/cloud_tests/ball_speed_ab.py --builds "sized=<tarball>,trt=<tarball>:BALL_COMPUTE_PROFILE=gpu-tensorrt:SKILLYTICS_TENSORRT_CACHE=/bench/tensorrt_cache"
```

The morning speed table predates the camera change and the CPU caps: `--variants "gpu
--sequential-cameras"` reproduces its runs (the hard-capped T4 took 313 s against 321 s then).

The MacBook numbers are `output/gpu_bench_mac_30s/run_manifest.json` (same slice, standard
profile) and the validated Mac paired-benchmark run of the production config.
