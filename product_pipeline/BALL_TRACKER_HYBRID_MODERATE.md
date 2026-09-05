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

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.benchmark_ball_track_v2 \
  --meta-json /abs/path/detections_meta_hybrid_moderate.json \
  --coco-json /abs/path/detections_coco_hybrid_moderate.json
```

## Evaluate against lightweight GT

Use this after labeling `visible`, `occluded`, and `out_of_frame` frames:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.evaluate_ball_track_v2_gt \
  --meta-json /abs/path/detections_meta_hybrid_moderate.json \
  --coco-json /abs/path/detections_coco_hybrid_moderate.json \
  --gt-json /abs/path/ball_track_gt.json
```

GT template:
- [ball_track_v2_gt_template.json](/Users/adityanair/Dev/skillytics/product_pipeline/samples/ball_track_v2_gt_template.json)

Evaluator:
- [evaluate_ball_track_v2_gt.py](/Users/adityanair/Dev/skillytics/product_pipeline/src/product_pipeline/evaluate_ball_track_v2_gt.py)

## Export GT still frames for labeling

Instead of scrubbing the videos manually, export the seeded GT frames as still images.
Each export image shows:
- raw frame on the left
- tracker-annotated frame on the right when available
- frame index, current visibility label, and notes in the banner

Export the whole paired benchmark workspace with:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.export_ball_track_v2_gt_frames \
  --manifest-json /Users/adityanair/Dev/skillytics/data_output/ball_track_v2_gt/paired_benchmark_v2/manifest.json
```

That writes image folders here:
- [frame_exports](/Users/adityanair/Dev/skillytics/data_output/ball_track_v2_gt/paired_benchmark_v2/frame_exports)

Exporter:
- [export_ball_track_v2_gt_frames.py](/Users/adityanair/Dev/skillytics/product_pipeline/src/product_pipeline/export_ball_track_v2_gt_frames.py)

## Build the GT benchmark inputs

The primary GT benchmark is now `paired_benchmark_v2`, built from 5 paired `45s` clips:
- regression anchor: already-validated January 19 `105-150s` pair
- same-family holdout: January 19 Game 2, trimmed `0:35-1:20`
- daylight holdout: Pro Kick QF-1, trimmed `1:15-2:00`
- daylight holdout: Pro Kick Game1, trimmed `1:15-2:00`
- night domain: Night Game, trimmed `9:00-9:45`

The benchmark runner can auto-prepare those trimmed videos from
`~/Desktop/Footy-videos-Adi/Game Data`, stage the trimmed set under
`~/Desktop/Footy-videos-Adi/test_videos/paired_benchmark_v2`, then run the frozen `hybrid_moderate` preset across all 10 camera clips:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

./scripts/run_ball_track_v2_paired_benchmark_v2.sh \
  --weights /Users/adityanair/Dev/skillytics/data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth
```

Useful options:
- `--clip-id anchor_jan19_cam1` to run one clip
- `--clip-id night_cam0` to prepare or run just one trimmed pair member
- `--dry-run` to print the suite without executing it
- `--no-skip-existing` to force a rerun

This writes one run folder per clip under:
- [paired_benchmark_v2](/Users/adityanair/Dev/skillytics/data_output/ball_track_v2_runs/paired_benchmark_v2)

Runner:
- [run_ball_track_v2_paired_benchmark_v2.sh](/Users/adityanair/Dev/skillytics/product_pipeline/scripts/run_ball_track_v2_paired_benchmark_v2.sh)

If you want to prepare the trimmed benchmark clips without running the tracker yet:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

./scripts/prepare_ball_track_v2_paired_benchmark_v2.sh
```

Prepared benchmark clips land here:
- `~/Desktop/Footy-videos-Adi/test_videos/paired_benchmark_v2`

The paired benchmark scripts auto-resolve that Desktop archive by default. Set `SKILLYTICS_TEST_VIDEO_ROOT` if you need to point them somewhere else.

## Bootstrap the recommended GT pack

After the paired benchmark tracker runs exist, create the GT workspace:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.bootstrap_ball_track_v2_gt_pack \
  --benchmark-set paired_benchmark_v2 \
  --out-dir /Users/adityanair/Dev/skillytics/data_output/ball_track_v2_gt/paired_benchmark_v2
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

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.evaluate_ball_track_v2_gt_pack \
  --manifest-json /Users/adityanair/Dev/skillytics/data_output/ball_track_v2_gt/paired_benchmark_v2/manifest.json
```

This writes:
- per-clip GT eval reports under `reports/`
- one combined `gt_pack_summary.json`
- ranked visible-miss windows so miss mining is focused on the worst windows first
- grouped rollups by camera and scenario so `cam0 vs cam1` and regression vs holdout reads are explicit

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
- the next GT pass should use the 5 paired trimmed benchmark clips as the primary benchmark, not the older 3-clip pack

## Known limits

- The detector is still cam1-oriented.
- `tricks.mp4` has no paired cam0 clip.
- The January 30 hard clip and `tricks.mp4` are still useful diagnostics, but they are not part of the primary GT benchmark.
- We still do not have labels for the full paired benchmark until `paired_benchmark_v2` is labeled.

## What to do next

The paired GT benchmark is now in place, so the next step is the targeted anchor hard-example pass:
- keep the tracker frozen at `hybrid_moderate`
- mine the January 19 anchor miss-review packs
- build the anchor training pack
- label only the visible positives with boxes
- retrain one narrow detector candidate
- rerun the paired benchmark with the same GT labels

Runbook:
- [ANCHOR_HARDNEG_PASS.md](/Users/adityanair/Dev/skillytics/data/finetune/cam1_open_ground_v1/ANCHOR_HARDNEG_PASS.md)

Key commands:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

./scripts/prepare_anchor_ball_hard_mining_pass.sh
```

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

./scripts/evaluate_ball_track_v2_paired_benchmark_candidate.sh \
  --weights /abs/path/candidate_best_ema.pth \
  --run-id phase2d_anchor_pair_tinyfar_v1
```
