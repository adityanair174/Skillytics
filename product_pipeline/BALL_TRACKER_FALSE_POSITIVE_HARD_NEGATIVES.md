# Ball Tracker False Positive Hard Negatives

The production-grade path is:

1. Run the strict no-ball candidate on the GT pack.
2. Check `gt_pack_summary.promotion_gate.json`.
3. Mine its non-visible false positives.
4. Review the mined crops/frames.
5. Add confirmed non-ball examples as hard negatives for the next detector bakeoff.

The strict no-ball gate reduces bad tracker emissions, but the durable fix is still data: train against the exact objects the detector confuses for the ball.

## Package The Colab Repo Zip

Use the checked packaging script so stale zips fail before upload:

```bash
cd /Users/adityanair/Dev/skillytics

product_pipeline/scripts/package_ball_tracker_colab_upload.sh ~/Desktop/skillytics_repo.zip
```

Upload the generated `~/Desktop/skillytics_repo.zip` to Drive and set `FORCE_REFRESH_REPO = True` in Colab.

## Mine Out-of-Frame False Positives

```bash
cd /Users/adityanair/Dev/skillytics

PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.mine_ball_track_v2_hard_negatives \
  --manifest-json data_output/ball_track_v2_gt/paired_benchmark_v2_phase2g_finer_tiling_4x8_strict_no_ball_json_2026_06_28/manifest.json \
  --out-dir data_output/ball_track_v2_hard_negatives/phase2g_4x8_strict_no_ball_oof_2026_06_28 \
  --visibility out_of_frame \
  --crop-padding-px 32 \
  --min-score 0.0 \
  --export-frames
```

Outputs:

- `hard_negatives.jsonl` - one row per mined false positive.
- `hard_negative_coco.json` - COCO image list with zero annotations.
- `crops/out_of_frame/*.jpg` - cropped false-positive objects.
- `frames/out_of_frame/*.jpg` - annotated context frames when `--export-frames` is used.
- `contact_sheets/contact_sheet_*.jpg` - fast visual review sheets.
- `summary.json` - run summary and failures.

## Mine Both OOF And Occluded

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.mine_ball_track_v2_hard_negatives \
  --manifest-json data_output/ball_track_v2_gt/paired_benchmark_v2_phase2g_finer_tiling_4x8_strict_no_ball_json_2026_06_28/manifest.json \
  --out-dir data_output/ball_track_v2_hard_negatives/phase2g_4x8_strict_no_ball_non_visible_2026_06_28 \
  --visibility non_visible \
  --crop-padding-px 32 \
  --export-frames
```

By default the miner keeps only `source == "detection"` emissions — real detector hits on a confusable object. Coasted `prediction` boxes (the motion model guessing where the hidden ball is) are excluded, because they are not detector outputs and labeling them "not ball" would teach the detector nothing and can mislabel the real occluded ball as a negative. Pass `--include-source all` to override.

Use OOF as the hard failure set. Treat occluded frames separately: some occluded tracks may be product-acceptable if they are true under-foot continuity. With the default source filter, what survives on occluded frames is detector hits on boots/cones — exactly the useful hard negatives.

## Promotion Gate

The Colab benchmark writes `gt_eval/gt_pack_summary.promotion_gate.json` into the result zip. A candidate is not production-promotable unless all of these pass:

- micro visible recall >= `0.75`
- out-of-frame FP frames <= `50`
- out-of-frame FP rate <= `0.15`
- occluded FP rate <= `0.50`
- regressed clips <= `0`

This gate is intentionally strict. A high-recall model with many OOF false positives is not production-grade.
