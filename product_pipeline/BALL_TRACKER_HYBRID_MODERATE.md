# Ball Tracker: Hybrid Moderate Baseline

This is the current frozen baseline for the single-camera ball tracker.

It packages the best-performing tracker behavior we validated so far:
- `hybrid_moderate` config
- clean overlays by default
- same core tracker code and outputs as the generic runner

## Where the code lives

- Core tracker/state machine:
  [ball_track_manager_v2.py](/Users/adityanair/Dev/skillytics/product_pipeline/src/product_pipeline/ball_track_manager_v2.py)
- Single-run entrypoint:
  [run_ball_track_v2.py](/Users/adityanair/Dev/skillytics/product_pipeline/src/product_pipeline/run_ball_track_v2.py)
- Preset sweep entrypoint:
  [sweep_ball_track_v2.py](/Users/adityanair/Dev/skillytics/product_pipeline/src/product_pipeline/sweep_ball_track_v2.py)
- Frozen baseline config:
  [ball_track_v2.hybrid_moderate.json](/Users/adityanair/Dev/skillytics/product_pipeline/configs/ball_track_v2.hybrid_moderate.json)
- Dedicated launcher:
  [run_ball_track_v2_hybrid_moderate.sh](/Users/adityanair/Dev/skillytics/product_pipeline/scripts/run_ball_track_v2_hybrid_moderate.sh)

## What `hybrid_moderate` is

`hybrid_moderate` is the current best tracker preset for general evaluation.

It keeps the continuity-style state machine, adds full-frame fallback for unfamiliar or out-of-ROI clips, and uses rejoin logic so recovered detections do not fragment the track as aggressively.

This is the path to use by default for normal testing right now.

## Run one clip

From the product workspace:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

./scripts/run_ball_track_v2_hybrid_moderate.sh \
  --input-video /abs/path/clip.mp4 \
  --weights /Users/adityanair/Dev/skillytics/data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth \
  --output-dir /abs/path/output
```

This launcher automatically applies:
- [ball_track_v2.hybrid_moderate.json](/Users/adityanair/Dev/skillytics/product_pipeline/configs/ball_track_v2.hybrid_moderate.json)
- `--no-draw-base-roi`
- `--no-draw-active-search`

So the large yellow and blue boxes are hidden by default. The ball trace is still drawn.

## Run the comparison sweep

Use the sweep runner when you want to compare `continuity` vs `hybrid_moderate` on the same clip:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

./scripts/run_ball_track_v2_sweep.sh \
  --input-video /abs/path/clip.mp4 \
  --weights /Users/adityanair/Dev/skillytics/data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth \
  --output-dir /abs/path/output_sweep \
  --preset continuity,hybrid_moderate \
  --no-draw-base-roi \
  --no-draw-active-search
```

## Outputs

Single run:
- `annotated_*.mp4`
- `detections_coco_*.json`
- `detections_meta_*.json`

Sweep run:
- all per-preset outputs above
- `detections_coco_*.benchmark_report.json`
- `ball_track_v2_sweep_report.json`

Current validated outputs are organized here:
- [ball_track_v2_runs](/Users/adityanair/Dev/skillytics/data_output/ball_track_v2_runs)

## Benchmark a saved run

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.benchmark_ball_track_v2 \
  --meta-json /abs/path/detections_meta_hybrid_moderate.json \
  --coco-json /abs/path/detections_coco_hybrid_moderate.json
```

## Evaluate against lightweight GT

Use this after labeling `visible`, `occluded`, and `out_of_frame` frames:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.evaluate_ball_track_v2_gt \
  --meta-json /abs/path/detections_meta_hybrid_moderate.json \
  --coco-json /abs/path/detections_coco_hybrid_moderate.json \
  --gt-json /abs/path/ball_track_gt.json
```

GT template:
- [ball_track_v2_gt_template.json](/Users/adityanair/Dev/skillytics/product_pipeline/samples/ball_track_v2_gt_template.json)

Evaluator:
- [evaluate_ball_track_v2_gt.py](/Users/adityanair/Dev/skillytics/product_pipeline/src/product_pipeline/evaluate_ball_track_v2_gt.py)

## Bootstrap the recommended GT pack

This creates a lightweight GT workspace for the current 3-clip validation set:
- cam1 canonical
- cam1 hard
- cam0 paired January 19

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.bootstrap_ball_track_v2_gt_pack \
  --out-dir /Users/adityanair/Dev/skillytics/data_output/ball_track_v2_gt/validated_set_v1
```

The generated GT files are seeded with:
- `sparse_sample` frames across the clip
- `focus_window_top_*` frames around the current longest tracker no-ball gaps

Bootstrapper:
- [bootstrap_ball_track_v2_gt_pack.py](/Users/adityanair/Dev/skillytics/product_pipeline/src/product_pipeline/bootstrap_ball_track_v2_gt_pack.py)

## Evaluate the whole GT pack

After replacing `todo` with real labels in the generated GT JSON files:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.evaluate_ball_track_v2_gt_pack \
  --manifest-json /Users/adityanair/Dev/skillytics/data_output/ball_track_v2_gt/validated_set_v1/manifest.json
```

This writes:
- per-clip GT eval reports under `reports/`
- one combined `gt_pack_summary.json`
- ranked visible-miss windows so miss mining is focused on the worst windows first

Pack evaluator:
- [evaluate_ball_track_v2_gt_pack.py](/Users/adityanair/Dev/skillytics/product_pipeline/src/product_pipeline/evaluate_ball_track_v2_gt_pack.py)

## When to use the generic runner

Use the generic runner when you want to:
- debug overlays
- test a different config
- pass custom `--config-override` values
- inspect the base ROI / active-search boxes on screen

Generic runner:
- [run_ball_track_v2.sh](/Users/adityanair/Dev/skillytics/product_pipeline/scripts/run_ball_track_v2.sh)

## Current validation snapshot

The current baseline was validated on:

- cam1 canonical clip:
  [cam1_2026-01-19_18-59-13_105_150_direction_sweep](/Users/adityanair/Dev/skillytics/data_output/ball_track_v2_runs/cam1/cam1_2026-01-19_18-59-13_105_150_direction_sweep)
- cam1 hard clip:
  [cam1_2026-01-30_12-53-15_trim_35m30s_36m15s_direction_sweep](/Users/adityanair/Dev/skillytics/data_output/ball_track_v2_runs/cam1/cam1_2026-01-30_12-53-15_trim_35m30s_36m15s_direction_sweep)
- cross-domain tricks clip:
  [tricks_direction_sweep](/Users/adityanair/Dev/skillytics/data_output/ball_track_v2_runs/cross_domain/tricks_direction_sweep)
- cam0 paired January 19 comparison:
  [cam0_vs_cam1_2026-01-19_105_150](/Users/adityanair/Dev/skillytics/data_output/ball_track_v2_runs/comparisons/cam0_vs_cam1_2026-01-19_105_150)

The current read is:
- `hybrid_moderate` is the best default preset for evaluation
- `continuity` is still the simplest comparison preset
- the stack transfers to cam0 better than expected on the paired January 19 clip

## Known limits

- The detector is still cam1-oriented.
- `tricks.mp4` has no paired cam0 clip.
- The January 30 cam0 hard-clip comparison is based on the available short clip unless the true long base recording is provided.
- We still do not have a dense visible-ball GT benchmark across the validated set.

## What to do next

Do not go straight back into detector retraining.

The next priority is lightweight GT + miss mining:
- use the frozen `hybrid_moderate` baseline
- bootstrap the recommended GT pack
- label the 3 seeded clips:
  - canonical cam1
  - hard cam1
  - one paired cam0 clip
- replace `todo` with:
  - `visible`
  - `occluded`
  - `out_of_frame`
- run the GT pack evaluator
- inspect the longest visible-miss windows in `gt_pack_summary.json`

Decision rule:
- if the ball is visible but repeatedly missed, that points to detector improvement
- if the ball is mostly found but fragmented or delayed, that points to tracker refinement
