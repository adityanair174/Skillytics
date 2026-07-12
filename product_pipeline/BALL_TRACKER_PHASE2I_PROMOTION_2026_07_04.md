# Ball tracker promotion: phase2i + post-filter stack (2026-07-04)

Decision: **promote phase2i weights with the 4x8+exit_gate config and the
static-object post-filter stack** as the production ball tracker. User-reviewed
on benchmark videos and a virgin holdout clip pair; approved 2026-07-04.

## Production stack

| Layer | Artifact |
|---|---|
| Detector weights | `data/finetune/cam1_open_ground_v1/trained_artifacts/phase2i_v1/runs/phase2i-output/checkpoint_best_total.pth` |
| Tracker config | `product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json` (4x8 global tiles, exit gate ON, full-frame fallback ON) |
| Post-filter 1 | `ball_static_object_filter.filter_coco_detections` — long-window static (dead-ball) suppression; spares resting match balls via the 50%-span fraction rule |
| Post-filter 2 | `filter_confirmed_static_locations` — human-verified sideline-ball spots (per ground/recording; see `product_pipeline/samples/static_object_classifications.paired_benchmark_v2.json`) |
| Post-filter 3 | `filter_track_excursions` — drops <=3-detection teleport segments (>180 px/frame jumps) |
| Display | fused-timeline sanitizer + field-map trail reset (committed with the shelved continuity-gate WIP) |

## Measured performance (paired_benchmark_v2, corrected GT, full post stack)

| Model | Loose recall | Non-visible FP frames |
|---|---|---|
| hybrid_moderate (old frozen baseline) | 0.598 | 27 |
| phase2g (+4x8 +exit_gate) | 0.651 | 124 |
| phase2h (+95 reviewed hard negatives) | 0.711 | 108 |
| **phase2i (+146 reviewed positives, +21 negs)** | **0.829** | **125** |

Position-aware (IoU>=0.25) on the 133 GT-boxed frames: 59/133. GT now carries
real ball boxes on those frames — future evals should prefer IoU metrics
(loose recall was inflated twice during this campaign by dead balls and
off-ball detections being credited as hits).

## Honesty section: leakage + holdout

phase2i's training set contains crops from the benchmark clips themselves
(the reviewed negatives and the boxed miss-frame positives). Split analysis:
of phase2i's hits, 94 land on frames present in training (64% of those
frames), 299 on never-trained frames. **The 0.829 benchmark number is
training-adjacent, not a generalization estimate.**

Holdout check (15 s x 2 cams from an unseen game, same ground family,
`data/test_videos/holdout_prokick_g5/`, no GT): phase2i tracked at 74-94%
frame coverage with 0.74-0.78 median confidence and near-zero teleports
(cam1: 2 jumps / 0 junk excursions vs phase2h's 25 / 21). No generalization
collapse; behavior is precision-first. User-reviewed and approved. For hard
holdout numbers, sparse-label these clips with
`serve_ball_track_v2_gt_labeler` and score both models.

## Negative results worth remembering

1. **Tracker-level FP gating is a dead end** (3rd confirmation:
   `strict_no_ball`, continuity-confirm gate): it trades ~3 real detections
   per FP suppressed. FP problems are solved at the detector (hard negatives)
   or post-hoc (static filters), never by online gating.
2. **Linear interpolation of flicker misses fails** (11/135 verified):
   footballs get kicked; brackets 0.5 s apart do not constrain position.
   Human box-clicks (146 in ~15 min) were cheaper and better.
3. **Loose (position-agnostic) recall is gameable**: dead balls inflated
   recall twice (0.84->0.61 phase2g-era; 0.87->0.83 phase2i-era). Keep GT
   boxes flowing; move to IoU recall.

## Residual work

- **night_cam1 FPs (42)**: round-3 hard negatives from the phase2i FP review
  pack when convenient.
- **Field-of-play filter**: generalizes sideline-ball suppression using
  per-ground calibration (fixed-mount plan); replaces the per-recording
  confirmed-locations list.
- **Holdout labeling**: sparse-label `holdout_prokick_g5` for real
  generalization numbers.
- **Colab retrain recipe** (for future rounds): RFDETRBase, pretrain
  `cam1_open_ground_v1_phase1_hardneg20_best_ema.pth`, epochs=6, batch=1,
  grad_accum=8, lr=2e-5, resolution=728; dataset lineage
  `ball_detector_diverse_v1` -> `_v2_fpneg` -> `_v3_phase2i` (960x960 crops;
  never emit a real ball as a zero-annotation negative — see
  `export_ball_track_v2_reviewed_hard_negatives.py` safety rules).

## Minimap continuity follow-up (2026-07-11)

The game4 90-second production review confirmed that the old fused-timeline
defaults contradicted the negative interpolation result above: gaps of up to
15 frames were still linearly bridged and rendered with the same 30-frame
trail used for players. This created authoritative-looking white ramps across
camera switches, tracker reacquisitions, and airborne-ball projection errors.

Promoted pilot display contract after a saved-track A/B (`gap=0/3/5`):

- interpolate at most 3 frames
- require real-detection endpoints from the same camera and same track id
- cap interpolated motion at 25 m/s
- use a separate 10-frame ball trail
- break the ball trail on any consecutive or multi-frame transition above 25 m/s
- show the dedicated phase2i ball boxes in the review combo camera panels

Evidence bundle:
`output/game4_prokick_90s_production_v3/ball_minimap_ab/selection_report.md`.
The selected variant preserved 2,004 detected/interpolated frames versus 2,232
in the old output, while cutting synthetic interpolation frames from 258 to 30.

## Reproduce

```bash
# benchmark a candidate (per clip; caffeinate or the Mac will sleep mid-run)
DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTORCH_ENABLE_MPS_FALLBACK=1 \
PYTHONPATH=product_pipeline/src caffeinate -i .vision/bin/python -m product_pipeline.run_ball_track_v2 \
  --input-video data/test_videos/paired_benchmark_v2/<clip>.mp4 \
  --weights <checkpoint> --config-json product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json \
  --output-dir <out> --run-tag <tag> --no-annotated-video

# score against corrected GT (apply post filters first, then)
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.evaluate_ball_track_v2_gt \
  --coco-json <filtered_coco> --meta-json <meta> --gt-json data_output/ball_track_v2_gt/paired_benchmark_v2/gt_labels/<clip>.gt.json

# render a watchable review video from saved detections (no GPU)
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.render_ball_track_v2_review \
  --input-video <clip.mp4> --coco-json <coco> --gt-json <gt> --out-video <out.mp4>
```
