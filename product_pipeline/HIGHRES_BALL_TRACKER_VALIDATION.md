# High-Res Ball Tracker Validation

This is the promotion path for the June 27 full-sensor high-res capture.

Blunt rule: do not call the high-res ball tracker "good" from crop demos. Promote it only after it passes a labeled high-res benchmark with false positives under control.

## Current Read After Resolution A/B

The June 28 pipeline A/B corrected the earlier crop-level interpretation:

- **4x8 tiling is the big lever.**
- **1080p + 4x8 + phase2g is the next candidate**, not a promoted default.
- **4K is not proven as the primary fix**; it can add recall in some far-ball scenes, but it also over-tracked out-of-frame on the smoke set.
- **Loose visible recall is not enough.** It only means the tracker emitted a ball on a visible labeled frame. Promotion now also requires IoU-qualified localization.

Smoke A/B artifact:
- `data_output/ball_track_v2_gt/highres_smoke_resolution_ab_phase2g_2026_06_28/resolution_ab_summary.md`

Best practical smoke candidate so far:

| Arm | Loose micro recall | IoU@0.25 recall | IoU@0.50 recall | OOF FP | Occluded FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1080p_4x8_phase2g` | 0.677 | 0.263 | 0.211 | 3 | 5 |

That is not production-grade yet. It is just the candidate to take to the full benchmark.

## What We Are Testing

Benchmark set:
- `highres_ball_benchmark_v1`

Source videos:
- `~/Desktop/Footy-videos-Adi/Hi-Res/cam0_2026-06-27_15-19-33.mp4`
- `~/Desktop/Footy-videos-Adi/Hi-Res/cam1_2026-06-27_15-19-33.mp4`

Tracker candidate:
- config: `configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.json`
- run tag: `highres_finer_tiling_4x8`
- default weights: `data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth`
- current candidate weights for A/B: `data/finetune/cam1_open_ground_v1/trained_artifacts/phase2g_diverse_v1/runs/phase2g-output/checkpoint_best_total.pth`

The benchmark deliberately includes:
- `3:11` cone-only/mostly-cone stress clips, to catch cone false positives
- `6:29` far clean ball clips
- `7:14` far clutter ball clips

## Run A Smoke Clip

Start with the known hard cam1 clip:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

./scripts/run_ball_track_v2_highres_benchmark_v1.sh \
  --clip-id highres_cam1_far_clutter_7m14
```

If this is too slow locally, run the same command on the GPU machine or Colab environment. The script auto-prepares the trimmed clip if it is missing.

## Run The Full High-Res Benchmark

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

./scripts/run_ball_track_v2_highres_benchmark_v1.sh
```

Outputs:
- `data_output/ball_track_v2_runs/highres_ball_benchmark_v1/<clip_id>/annotated_highres_finer_tiling_4x8.mp4`
- `data_output/ball_track_v2_runs/highres_ball_benchmark_v1/<clip_id>/detections_coco_highres_finer_tiling_4x8.json`
- `data_output/ball_track_v2_runs/highres_ball_benchmark_v1/<clip_id>/detections_meta_highres_finer_tiling_4x8.json`

## Bootstrap Labels

After tracker outputs exist:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

./scripts/bootstrap_ball_track_v2_highres_gt_pack.sh
```

This creates:
- `data_output/ball_track_v2_gt/highres_ball_benchmark_v1/gt_labels/*.gt.json`
- `data_output/ball_track_v2_gt/highres_ball_benchmark_v1/frame_exports/`
- `data_output/ball_track_v2_gt/highres_ball_benchmark_v1/manifest.json`

## Labeling Contract

Open the exported still frames and update each matching JSON frame entry:

- `visible`: ball is visible enough that a human can localize it
- `occluded`: ball exists but is hidden/ambiguous under a foot/player/object
- `out_of_frame`: ball is not visible in that camera frame

For visible frames, add `bbox_xyxy` when possible:

```json
{
  "frame_index": 123,
  "visibility": "visible",
  "bbox_xyxy": [100.0, 200.0, 118.0, 218.0],
  "notes": "far clutter ball near fence"
}
```

If the ball is genuinely visible but you cannot confidently box it, still mark it `visible`; recall is the first gate.

## Evaluate

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.evaluate_ball_track_v2_gt_pack \
  --manifest-json /Users/adityanair/Dev/skillytics/data_output/ball_track_v2_gt/highres_ball_benchmark_v1/manifest.json
```

Main summary:
- `data_output/ball_track_v2_gt/highres_ball_benchmark_v1/gt_pack_summary.json`

## Promotion Gate

For pilot-quality high-res ball tracking, require all of this before promotion:

- mean loose visible recall `>= 0.85`
- worst hard clip loose visible recall `>= 0.70`
- IoU@0.25 recall reported and materially improved vs baseline
- IoU@0.50 recall reported; do not promote from loose recall alone
- out-of-frame false positives split from occluded frames and kept low
- occluded-track frames visually reviewed before calling them acceptable
- cone stress clips do not create a stable false ball track
- annotated videos visually agree with the summary

If loose recall rises but IoU stays weak, the candidate is still not good enough for ball metrics. If recall rises but out-of-frame false positives explode, fix exit/edge logic rather than raising blanket score thresholds.

## What Aditya Should Do Right Now

1. Finish calibration clicks from the saved full-res frames:

```bash
cd ~/Desktop
DYLD_LIBRARY_PATH="" ~/Dev/skillytics/.vision/bin/python click_calib.py calib_cam0_3-11.png cam0_points.json
DYLD_LIBRARY_PATH="" ~/Dev/skillytics/.vision/bin/python click_calib.py calib_cam1_3-11.png cam1_points.json
```

2. Run the hard high-res smoke clip:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline
./scripts/run_ball_track_v2_highres_benchmark_v1.sh --clip-id highres_cam1_far_clutter_7m14
```

3. If the smoke output looks sane, run the full high-res benchmark and bootstrap labels:

```bash
./scripts/run_ball_track_v2_highres_benchmark_v1.sh
./scripts/bootstrap_ball_track_v2_highres_gt_pack.sh
```

4. Label the exported frames. That is the work that converts "Claude seems right" into a real recall/FP number.

## Capture Notes

The current full-res files are about `4608x2592`, `9.96fps`, and `10Mbps`. That is enough to test spatial resolution, but it is not a final production capture setting.

Next capture improvement:
- record to NVMe
- push bitrate upward if the Pi sustains it
- test a balanced mode such as `2560x1440` or `2304x1296` at higher fps
- keep fast daylight shutter
- remove yellow cones after calibration capture
