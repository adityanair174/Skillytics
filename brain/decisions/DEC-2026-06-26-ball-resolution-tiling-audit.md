---
type: decision
title: Ball Resolution And Finer-Tiling Audit
slug: brain/decisions/dec-2026-06-26-ball-resolution-tiling-audit
tags:
- skillytics
- brain
- decision
- model
- ball-tracking
- proposed
decision_id: DEC-2026-06-26-BALL-RES-TILING
decision_type: model
decision_status: proposed
updated: 2026-06-28
summary: Pipeline A/B on the June 27 high-res smoke windows corrected the crop-level "4K is the lever" claim. Finer tiling is the big lever; 1080p+4x8+phase2g is the next candidate, not a promoted default. Loose recall is insufficient because IoU-qualified localization remains weak; require IoU recall, out-of-frame FP, occluded-track rate, and full paired_benchmark_v2 validation before promotion.
source_paths:
- product_pipeline/src/product_pipeline/ball_track_manager_v2.py
- product_pipeline/src/product_pipeline/detect_track.py
- product_pipeline/src/product_pipeline/run_ball_track_v2.py
- product_pipeline/src/product_pipeline/sweep_ball_track_v2.py
- product_pipeline/src/product_pipeline/scale_ball_track_v2_gt_pack_labels.py
- product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4k.json
- product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.json
- product_pipeline/configs/ball_track_v2.hybrid_moderate.json
- product_pipeline/scripts/run_highres_smoke_resolution_ab.sh
- product_pipeline/HIGHRES_BALL_TRACKER_VALIDATION.md
- wiki/audit/product-change-log.md
- wiki/research/ball-tracker-program.md
- docs/agent-playbooks/player-tracking-benchmark-v1.md
---

# Ball Resolution And Finer-Tiling Audit

## Context

Two accuracy questions kept coming up together: how good player tracking really is, and whether recording at 4K would help ball detection. An audit of resolution handling and tiling math was needed so a 4K capture experiment would not be misread if recall did not move.

The frozen ball baseline remains [[adr-0003-frozen-hybrid-moderate-ball-baseline]] on [[adr-0004-paired-benchmark-v2-benchmark-of-record]]. Config-only ball recall tuning on 1080p benchmark footage is already exhausted; hard-example retrain is the other lever (see product-change-log `ball-track-hard-mining`).

## Update 2026-06-28 — pipeline resolution A/B supersedes the high-res-primary claim

The June 27 crop-level test over-credited native resolution because it compared two variables at once: lower-res/default tiling vs full-res/finer tiling. A pipeline A/B on the same three labeled smoke windows separated the variables:

- weights: `phase2g_diverse_v1/runs/phase2g-output/checkpoint_best_total.pth`
- windows: `cam1_0440_0500`, `cam1_0625_0645`, `cam1_0710_0730`
- 1080p clips downscaled from the same 4608×2592 trims
- 1080p GT boxes scaled with `scale_ball_track_v2_gt_pack_labels.py`
- report: `data_output/ball_track_v2_gt/highres_smoke_resolution_ab_phase2g_2026_06_28/resolution_ab_summary.md`

| Arm | Loose micro recall | IoU@0.25 recall | IoU@0.50 recall | OOF FP | Occluded FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1080p + 2×3 + phase2g | 0.457 | 0.237 | 0.184 | 0 | 1 |
| **1080p + 4×8 + phase2g** | **0.677** | **0.263** | **0.211** | **3** | **5** |
| 4K + 4×8 + phase2g | 0.685 | 0.079 | 0.053 | 10 | 8 |

**Correction:** finer tiling is the big lever. Native 4K is **not** proven as the primary fix. On these three windows, 1080p+4×8 is the best practical candidate because it matches 4K loose recall while producing fewer out-of-frame false positives and better IoU-qualified localization.

**But this is not a promotion.** The earlier visible-recall number is a loose frame-level metric: it counts any tracker output on a visible labeled frame. For ball metrics, that is not enough. IoU@0.50 around 0.21 for the best arm means localization is still weak. Future claims must report both:

- loose visible recall: did the tracker emit a ball on a visible labeled frame?
- IoU-qualified recall: was the emitted box actually on the labeled ball?
- out-of-frame FP: hard failure, usually exit/over-track behavior
- occluded-track rate: product-specific; can be acceptable if the tracker is maintaining a true under-foot ball, but not if it is tracking a boot/cone

`cam1_0440_0500` remains a useful warning case. 1080p+4×8 beats 4K+4×8 on loose recall (0.769 vs 0.462), but its IoU@0.50 is only 0.143. Treat this as detector/tracker behavior to review visually, not as proof that 1080p solved localization.

**Decision update:** pursue `1080p + finer_tiling_4x8 + phase2g` as the next candidate on the full benchmark. Do not change the product default until it beats the frozen baseline on `paired_benchmark_v2` using loose recall, IoU-qualified recall, OOF FP, occluded-track split, and visual miss review.

## Update 2026-06-27 — higher-res capture VALIDATED (supersedes the "4K is optional/second-stage" framing below)

This section is now partially superseded by the 2026-06-28 pipeline A/B above. Its crop-level finding is still useful evidence that far cluttered balls can benefit from sharper source pixels, but it should no longer be read as "4K is the primary fix" or "higher-res capture is validated for promotion."

Three follow-ups closed the loop (full detail: [[2026-06-27-ball-highres-capture-validation]]):

1. **4×8 on existing 1080p does NOT beat 2×3** (Step B ran). Verified with FP on the anchor pair:
   4×8 is comparable-to-worse than phase2g's standard 2×3 (`anchor_jan19_cam1` recall 0.707 → 0.517).
   Finer tiling on 1080p is **pixel-starved** — the small tiles have too few native pixels. So finer
   tiling pays off only **with** higher-res capture, not on 1080p alone.
2. **Motion filtering is a dead-end** — track-level + per-detection mean/peak gates all drop recall
   and FP together; cannot break the 6px wall.
3. **Higher-res capture (4608×2592) + finer tiling is the validated lever.** On real game footage the
   ball is 2.4× bigger; the detector generalises to a new pitch/ball; and a faithful crop-level A/B
   at the 0.32 accept threshold shows a **clean detect/miss flip on the hard cluttered far ball**
   (1080p 0.20–0.29 → MISS; full-res 0.78–0.80 → DETECT). Clean isolated balls detect at both
   resolutions (full-res adds margin); the **hard, cluttered balls that drive the recall gap are what
   1080p drops and full-res recovers.**

**Old net, corrected 2026-06-28:** the crop-level detect/miss flip was real, but the pipeline A/B shows the larger deployed lever is finer tiling, not 4K alone. Higher-res capture remains a stress/capture-quality option, not a default requirement.

## Verified Findings (Accepted)

### Player accuracy — honest numbers

There is no validated “94%” product figure on record. The measured game4 benchmark numbers are:

| Layer | Metric | Value |
| --- | --- | --- |
| Player detection | Precision | **0.98** (almost no false-player boxes) |
| Player detection | Recall | **0.80** (~80% of players caught per labeled frame) |
| Player identity / tracking | Global IDF1 | **0.795** (cross-camera, no-swap, after de-crossing + OSNet ReID; up from **0.561** no-split baseline) |

Players are the strongest pipeline layer. Detection precision is excellent; recall and identity still have headroom before a validated ~95% product bar (identity oracle ceiling on game4 de-crossed tracks is **0.907**).

Evidence: [player-tracking-benchmark-v1.md](../../../docs/agent-playbooks/player-tracking-benchmark-v1.md), [product-change-log.md](../../../wiki/audit/product-change-log.md) entries `player-tracking-osnet-reid` and `player-tracking-identity`.

### Capture resolution is not thrown away

Both player and ball paths read frames at **native video resolution**. There is no front-door downscale to 1080p in `detect_track.py` or `ball_track_manager_v2.py`.

### Ball tiling math (corrected 2026-06-27)

The ball global sweep uses a **2×3 tile grid** (defaults in `BallTrackConfig`) with **2.0× crop upscale** before RF-DETR. Each tile covers a fixed **fraction of the field** regardless of capture resolution.

RF-DETR then resizes every crop to a **fixed square input**:

- **560px** for `rfdetr-base` (ball tracker default)
- **704px** for `rfdetr-large-2026` (pipeline player default)

(An earlier audit cited “728px”; that was imprecise — use the model-family values above.)

**Key identity:** `global_tile_upscale` cancels out. Crop is upscaled, then the whole crop is resized to the model input, so:

```text
ball_at_detector_px ≈ ball_in_full_frame_px × (model_input_px / tile_width_px)
```

Only **finer tiling** (smaller `tile_width_px`) or a **larger ball in the source frame with a grid that preserves ball/tile ratio** changes detector size. Doubling capture resolution with the **same grid** does **not** change `ball_at_detector_px`, because both ball size and tile width scale together.

Worked example at **1080p** (ROI ≈ 1690×778 px, overlaps as in `BallTrackConfig`), far-field ball ≈ **7px** in full frame:

| Grid | Approx tile width | Ball at detector (`rfdetr-base`, 560px) |
| --- | ---: | ---: |
| **2×3** (default) | ~670 px | **~6px** |
| **4×6** | ~352 px | **~11px** |
| **4×8** | ~267 px | **~15px** ← ~14px target |

So the earlier claim that **4×6 → ~14px** was **too optimistic**. **4×8** is the grid that hits the ~14px detector target on **existing 1080p** footage — **no 4K capture required** for the geometry experiment.

At **4K** with the **same grid**, ball and tile width both double → **same detector px** as 1080p. 4K can still help for **compression artifacts, motion blur, and exposure** — not for pure tiling geometry.

This explains prior 1080p benchmark results where config-only tuning added only ~**+0.05** visible recall (`anchor_jan19_cam0`: 0.272 → 0.321): misses were often true non-detections at ~6px effective size, not threshold problems.

### Retrain experiments — phase2e / phase2f / phase2g (`benchmark_misses`)

Three Colab fine-tunes completed 2026-06-26 on hard-example / benchmark-miss frames (6 epochs, `lr=2e-5`, `rfdetr-base`, ~31.8M params). Archives:

| Run | Archive | Best checkpoint | Valid mAP@50 | Valid recall | Test mAP@50 | Test recall |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **phase2e** | `~/Downloads/phase2e_benchmark_misses_runs.zip` | `checkpoint_best_total.pth` | **0.923** | 0.873 | 0.974 | 0.959 |
| **phase2f** | `~/Downloads/phase2f_benchmark_misses_runs.zip` | `checkpoint_best_total.pth` | 0.912 | 0.855 | 0.970 | **0.980** |
| **phase2g** | `~/Downloads/phase2g_benchmark_misses_runs.zip` | `checkpoint_best_total.pth` | 0.912 | 0.872 | 0.969 | **0.980** |

**Interpretation:** COCO-style val/test on **labeled training crops** looks excellent (recall ~87–98%). That is **not** the same as `paired_benchmark_v2` **runtime visible recall** (~**0.641** mean on frozen `phase1_hardneg20` + `hybrid_moderate`, worst `anchor_jan19_cam0` **0.272**).

The gap is expected:

1. **Tiled runtime inference** — model may never see the ball at training-like scale (~6px at detector on 2×3).
2. **Eval vs deploy mismatch** — COCO eval on full labeled frames ≠ 2×3 global sweep + temporal tracker on game video.
3. **phase2d precedent** — anchor-local retrain gains can regress the full 10-clip pack; promotion requires pack-wide GT, not val mAP alone.

**Historical note:** phase2e was the best valid-set candidate by COCO-style validation. The June 28 smoke A/B used phase2g because it already had high-res/finer-tiling runtime artifacts and stronger recall on the stress windows. Do not promote either from COCO val/test alone; use full GT-pack runtime evidence.

Journal: [phase2e/f/g training + tiling math](../journal/2026-06-27-ball-phase2efg-training-and-tiling-math.md)

## What We Decided (Proposed)

1. **Do not promote 4K as the default ball-tracking fix.** The high-res smoke pipeline A/B does not justify it.
2. **Do not ship 2×3 as the future ball default** if far/small-ball moments matter; 1080p+2×3 collapsed on the hard `7:10` window.
3. **Treat `1080p + 4×8 + phase2g` as the next candidate**, not a promoted default.
4. **Evaluate candidate promotion on the full `paired_benchmark_v2` pack** before changing runtime defaults.
5. **Use stricter metrics for promotion:** loose visible recall, IoU@0.25/0.50 recall, out-of-frame FP, occluded-track rate, longest miss window, and visual review.
6. **Fix out-of-frame exit behavior separately**; blanket score gating already hurt recall and is not the path to 80%+ useful tracking.

Pre-built tiling configs (2026-06-27):

| Config | Grid | Target detector ball | Global tiles / sweep |
| --- | --- | --- | --- |
| [finer_tiling_4k.json](../../../product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4k.json) | 4×6 | ~11px @ 1080p | 24 |
| [finer_tiling_4x8.json](../../../product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.json) | **4×8** | **~14–15px @ 1080p** | **32** |

Sweep presets: `hybrid_moderate_finer_tiling_4k`, `hybrid_moderate_finer_tiling_4x8` in [sweep_ball_track_v2.py](../../../product_pipeline/src/product_pipeline/sweep_ball_track_v2.py)

## Validation Plan (Updated 2026-06-28)

**Step A — Full benchmark candidate run:**

Run `phase2g + finer_tiling_4x8` on the full `paired_benchmark_v2` pack, reusing the GT labels and emitting both loose and IoU-qualified summary metrics.

```bash
cd product_pipeline

./scripts/evaluate_ball_track_v2_paired_benchmark_candidate.sh \
  --weights /Users/adityanair/Dev/skillytics/data/finetune/cam1_open_ground_v1/trained_artifacts/phase2g_diverse_v1/runs/phase2g-output/checkpoint_best_total.pth \
  --run-id phase2g_finer_tiling_4x8 \
  --config-json configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.json
```

Compare against the frozen baseline (`phase1_hardneg20` + `hybrid_moderate` 2×3). If the existing candidate helper does not summarize IoU@0.25/0.50, extend the report before using the result for promotion.

**Step B — Diagnose localization:** export miss/low-IoU review packs for the high-res smoke arms and the full benchmark candidate. The current failure is not just "no ball"; many loose hits have weak IoU.

**Step C — Exit logic:** add out-of-frame/edge-exit gating to stop reacquire/prediction after the ball likely leaves the FOV. Target the `7:10` 4K+4×8 case where OOF FP is 10/10.

**Step D — Capture policy:** keep 1080p capture viable for the pilot if 1080p+4×8 passes the full benchmark. Re-test 4K only after exit logic and localization review, or for specific far-ball stress cases.

## What We Rejected Or Deferred

- **“4×6 alone reaches ~14px at the detector.”** Rejected — math gives ~11px at 1080p; use **4×8** for ~14px.
- **“Must record 4K before any further progress.”** Rejected — 1080p + 4×8 + phase2g full-pack benchmark is first.
- **“High-res capture is validated as the primary fix.”** Rejected after the 2026-06-28 pipeline A/B — the crop-level result was useful but confounded resolution with tiling.
- **“Loose visible recall is enough for promotion.”** Rejected — IoU-qualified recall is currently too low, especially on 4K+4×8.
- **Promoting phase2e from COCO val/test alone.** Rejected — same failure mode as phase2d; require `paired_benchmark_v2` GT pack comparison.
- **Assuming retrain replaced the need for finer tiling.** Rejected — both levers address different parts of the gap; combine them in benchmark order above.

## Evidence And Anchors

- [BallTrackConfig defaults (2×3 tiles, 2.0 upscale)](../../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py)
- [Native-frame player detect path](../../../product_pipeline/src/product_pipeline/detect_track.py)
- [ROI crop + upscale + predict](../../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py) (`RFDETRRoiBallDetector.detect`)
- RF-DETR fixed resolutions: `560` (base), `704` (large-2026) in installed `rfdetr/config.py`
- Frozen ball baseline: [[adr-0003-frozen-hybrid-moderate-ball-baseline]]
- Ball program state: [ball-tracker-program.md](../../../wiki/research/ball-tracker-program.md) (mean visible recall **0.641**, worst `anchor_jan19_cam0` **0.272**)
- Journal: [2026-06-26 ball resolution tiling audit](../journal/2026-06-26-ball-resolution-tiling-audit.md)
- Journal: [2026-06-27 phase2e/f/g training and tiling math](../journal/2026-06-27-ball-phase2efg-training-and-tiling-math.md)
- phase2e archive: `~/Downloads/phase2e_benchmark_misses_runs.zip` → `runs/phase2e-ouput/checkpoint_best_total.pth`
- High-res smoke resolution A/B report: `data_output/ball_track_v2_gt/highres_smoke_resolution_ab_phase2g_2026_06_28/resolution_ab_summary.md`
- Resolution A/B runner: [run_highres_smoke_resolution_ab.sh](../../../product_pipeline/scripts/run_highres_smoke_resolution_ab.sh)
- 1080p GT scaling utility: [scale_ball_track_v2_gt_pack_labels.py](../../../product_pipeline/src/product_pipeline/scale_ball_track_v2_gt_pack_labels.py)

## Review Triggers

- Accept and update defaults only if high-res clip benchmark shows meaningful recall gain without FP regression on representative footage.
- Reopen if capture hardware standard changes (fixed mount 4K rollout) or if RF-DETR input resolution changes materially.
- Cross-link [[adr-0003]] if a finer-tiling candidate beats `hybrid_moderate` on `paired_benchmark_v2` or a successor pack.
