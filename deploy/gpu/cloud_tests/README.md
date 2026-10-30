# Cloud GPU runs on Modal

Used on 2026-10-13 to measure the pipeline on cloud GPUs and to check that the GPU compute profile
gives the same answers (results: `../../GPU_COMPUTE_PROFILE_2026_10_13.md`). Modal is a separate
tool, not a pipeline dependency.

## Setup (once)

```bash
python3.11 -m venv .modal && .modal/bin/pip install modal
.modal/bin/modal token new          # opens the browser to connect your Modal workspace
```

GPUs need a payment method on the Modal workspace (the monthly free credit still applies) and run at
most 10 at a time on the starter plan.

## Inputs on the `skillytics-bench` volume

```bash
git ls-files -co --exclude-standard product_pipeline scripts requirements.txt ruff.toml \
  | grep -v __pycache__ | tar -czf code_gpu.tar.gz -T -
modal volume put skillytics-bench code_gpu.tar.gz /code_gpu.tar.gz --force
modal volume put skillytics-bench models /payload/models          # the three .pth weights
modal volume put skillytics-bench data/test_clips/prokick_practice_cam0_1790_30s.mp4 /payload/data/test_clips/
modal volume put skillytics-bench data/test_clips/prokick_practice_cam1_1790_30s.mp4 /payload/data/test_clips/
modal volume put skillytics-bench output/pose_check_practice_1710_end_v2 /payload/output/pose_check_practice_1710_end_v2
# ball parity also needs the paired_benchmark_v2 clips (/pb/videos), GT labels (/pb/gt_labels),
# field-of-play masks (/pb/masks, from research.build_field_of_play_mask) and the Mac baseline
# detections (/pb_mac_baseline/<clip>/detections_{coco,meta}_baseline.json)
```

## Runs

- `slice_runtime.py`: full `run_game` on a 30-s two-camera slice, one container per GPU (T4, L4;
  `--gpus l4` for one) and CPU cap (`--cpus 4,8`; a hard cap, like an AWS machine's vCPUs: a plain
  Modal `cpu=4.0` only reserves 4 and may use up to 20). Each container runs the
  `--variants` one after the other on the same hardware; a variant is a compute profile plus
  run_game flags (default `"gpu,gpu --sequential-cameras"`: both cameras at once, then one after
  the other). Per-stage times and peak GPU memory come from the run manifest; every output JSON is
  fingerprinted and the script lists the files where variants differ. Outputs land in
  `/slice_results/` on the volume.
- `chunked_match.py`: the 4.9-min Pro Kick practice whole on one T4 and split into `--chunks N`
  on N T4s (4 CPUs capped each), then stitched and finished; outputs under `/chunked/<N>chunks/`
  (`../../MATCH_CHUNKS_2026_10_13.md`).
- `ball_parity.py`: the paired ball benchmark, one clip per GPU (L4 by default, `--gpu T4` for the
  production GPU), scored against the validated Mac run of the same production config. Default is
  the gpu profile; `--profile standard` runs the unchanged default path on the GPU, which separates
  NVIDIA-vs-Apple numerics from the gpu profile's batching; `--profile gpu-tensorrt` first builds the
  TensorRT engines once on that GPU type into `/tensorrt_cache` on the volume. `--code` picks the
  code tarball on the volume. Outputs land in `/pb_results_<tag>/` (`--tag`, default the profile
  name).
- `ball_profile.py`: where the ball tracker's time goes over 60 s of QF-1 on a T4 with 4 CPUs
  (stage timers, a sampling profile, GPU utilisation); outputs under `/ball_profile/<tag>/`.
- `ball_speed_ab.py`: builds of the code side by side on one T4 with 4 CPUs, over the same 60 s of
  QF-1, one camera and both cameras: time per frame, GPU use, and whether each build's ball output
  equals the first build's byte for byte. Upload each build's code tarball under its own name
  (e.g. `/code_ab_before.tar.gz`); a build can set `BALL_COMPUTE_PROFILE` (e.g. `gpu-tensorrt`);
  outputs under `/ball_speed_ab/<tag>/`.
- `ball_tensorrt.py`: the ball model's call on a T4, on the tracker's real inputs from QF-1: the
  half-precision traces at 1, 8, 16, 24 and 32 images, TensorRT half-precision engines, how many
  real tiles each search had, and how far scores and boxes move from a full-precision run;
  outputs under `/ball_tensorrt/<tag>/`.

The image pins the Mac's library versions (torch 2.8.0, rfdetr 1.4.3, cv2 4.10). Use
`modal run --detach ...` so a dropped laptop connection does not stop the run, and
`modal app stop <app-id> -y` to stop one.
