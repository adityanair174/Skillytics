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

- `slice_runtime.py`: full `run_game` on a 30-s two-camera slice, T4 and L4, standard and gpu
  profiles (`--profiles gpu` for one), 4 CPUs each (like a g4dn.xlarge / g6.xlarge). Per-stage
  times come from the run manifest; outputs land in `/slice_results/` on the volume.
- `ball_parity.py`: the paired ball benchmark, one clip per L4, scored against the validated Mac
  run of the same production config. Default is the gpu profile; `--profile standard` runs the
  unchanged default path on the GPU, which separates NVIDIA-vs-Apple numerics from the gpu
  profile's batching. Outputs land in `/pb_results_<profile>/`.

The image pins the Mac's library versions (torch 2.8.0, rfdetr 1.4.3, cv2 4.10). Use
`modal run --detach ...` so a dropped laptop connection does not stop the run, and
`modal app stop <app-id> -y` to stop one.
