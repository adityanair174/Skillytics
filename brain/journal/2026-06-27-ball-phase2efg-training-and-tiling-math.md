---
type: journal
title: Phase2e/f/g Training And Corrected Tiling Math
slug: brain/journal/2026-06-27-ball-phase2efg-training-and-tiling-math
tags:
- skillytics
- brain
- journal
- ball-tracking
- training
- tiling
updated: 2026-06-27
decision_ref: DEC-2026-06-26-BALL-RES-TILING
summary: Synthesizes phase2e/f/g benchmark_misses Colab runs against Claude's 4K/14px advice; corrects tiling math (4x8 not 4x6 for ~14px at detector); COCO val/test looks strong but paired_benchmark_v2 runtime not yet run.
---

# 2026-06-27 — Phase2e/f/g training and corrected tiling math

## Why this entry exists

Adi ran substantial ball-detector retrain work (phase2e, phase2f, phase2g) following Claude's guidance that ~14px ball size and 4K capture were the path to ~85% ball recall. This entry reconciles those experiments with the repo's **runtime** benchmark truth and corrects the tiling arithmetic documented in [[dec-2026-06-26-ball-resolution-tiling-audit]].

Source conversation export: `~/Desktop/c.rtf` (Claude thread on 4K, NVMe, Pi 5 encode, and 14px target).

## Claude advice — what still holds vs what to correct

| Claude claim | Verdict |
| --- | --- |
| Pipeline reads native resolution (no front-door 1080p downscale) | **Correct** |
| Fixed model input + tiling can cancel 4K-only gains | **Correct direction** |
| Need ~12–14px for detection to work | **Plausible as detector-input target** |
| 4×6 tiling + 4K → ~14px at detector | **Incorrect** — 4×6 @ 1080p ≈ **11px**; need **4×8** for ~14px |
| Must record 4K @ ~15fps before progress | **Too strong** — test **1080p + 4×8 + retrained weights** on existing `paired_benchmark_v2` first |
| Pi 5 dual 4K @ 30fps is hard; ~15fps or native sensor mode more realistic | **Reasonable hardware caution** |
| High bitrate / light compression matters for tiny ball | **Correct** — relevant to capture script tuning |
| "728px" normalization | **Imprecise** — `rfdetr-base` uses **560px**, `rfdetr-large-2026` uses **704px** |

## Corrected tiling formula

```text
ball_at_detector ≈ ball_full_frame_px × (model_input_px / tile_width_px)
```

`global_tile_upscale` (default 2.0) **cancels** — do not count it as an extra multiplier.

At 1080p with ~7px far-field ball:

- **2×3** → ~6px at detector (today's default)
- **4×6** → ~11px
- **4×8** → ~14–15px ← matches the stated detection target

Doubling capture resolution with the **same grid** does **not** change detector ball size (ball and tile width scale together).

## phase2e / phase2f / phase2g — training results

All three archives are structurally identical (6 epochs, JSONL `log.txt`, `checkpoint_best_total.pth` ~122MB).

| Run | Zip path | Valid mAP@50 | Valid recall | Test recall | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| **phase2e** | `~/Downloads/phase2e_benchmark_misses_runs.zip` | **0.923** | 0.873 | 0.959 | Best valid; **benchmark this first** |
| phase2f | `~/Downloads/phase2f_benchmark_misses_runs.zip` | 0.912 | 0.855 | **0.980** | Slightly weaker valid |
| phase2g | `~/Downloads/phase2g_benchmark_misses_runs.zip` | 0.912 | 0.872 | **0.980** | Lowest ema_best_res on train log |

Checkpoint to extract for inference:

```text
runs/phase2e-ouput/checkpoint_best_total.pth   # note typo "ouput" in archive
runs/phase2f-output/checkpoint_best_total.pth
runs/phase2g-output/checkpoint_best_total.pth
```

## The critical gap — COCO train metrics ≠ runtime benchmark

Frozen production line today:

- Weights: `cam1_open_ground_v1_phase1_hardneg20_best_ema.pth`
- Tracker: `hybrid_moderate`
- `paired_benchmark_v2` mean **visible recall ~0.641**, worst clip **0.272**

phase2e COCO **test recall ~0.96** measures labeled crops in the **training/eval split**, not tiled global-sweep inference on full game videos with temporal tracking.

This is the same class of mistake as **phase2d** (anchor recall up, full pack down). Promotion still requires:

1. Run candidate weights through `paired_benchmark_v2` with frozen `hybrid_moderate`
2. Compare GT-pack visible recall + FP on all 10 clips
3. Only advance if pack-wide, not just anchor-local

**Retrain was not wasted** — it likely improved the model's ability to recognize small balls **when they are presented at training scale**. The missing piece is **runtime geometry** (finer tiles) so deploy actually presents the ball that large.

## Recommended experiment order (no new footage required)

1. **Extract** `phase2e` `checkpoint_best_total.pth` into `data/finetune/.../trained_artifacts/phase2e_benchmark_misses_run1/` (or point benchmark script directly).
2. **Benchmark** on `paired_benchmark_v2`:
   - Baseline: frozen phase1 + `hybrid_moderate` 2×3
   - Candidate A: phase2e + `hybrid_moderate` 2×3
   - Candidate B: phase2e + `hybrid_moderate_finer_tiling_4x8`
   - Candidate C (optional): phase2e + `hybrid_moderate_finer_tiling_4k` (4×6, ~11px)
3. **Read GT pack** `gt_pack_summary.compare_vs_baseline.json` — only promotion lever that matters.
4. **If still short:** then record high-res test clip (4K or IMX708 native mode @ ~15fps, high bitrate) and repeat step 2 — for compression/sharpness, not because geometry requires 4K.

## Config artifacts added 2026-06-27

- `product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.json` — **4×8** grid, ~32 global tiles/sweep
- Sweep preset `hybrid_moderate_finer_tiling_4x8`

## Early benchmark result (phase2g + 4×8, anchor_jan19_cam0)

Ran 2026-06-27 on worst clip before full pack completes (~35 min/clip on MPS):

| Config | Weights | anchor_jan19_cam0 visible recall | vs frozen baseline (0.272) |
| --- | --- | ---: | ---: |
| hybrid_moderate 2×3 | phase1_hardneg20 | **0.272** | — |
| **finer_tiling_4×8** | **phase2g** | **0.531** | **+0.259** |

Tradeoff on anchor: non-visible FP frames 11 vs 5 baseline. Full 10-clip pack running in background.

Log: `data_output/ball_track_v2_runs/phase2g_finer_tiling_4x8_benchmark.log`

**Why phase2e was mentioned earlier:** phase2e had marginally higher COCO *valid* mAP during Colab training (0.923 vs 0.912). That is not runtime proof. **phase2g is the latest run and is the primary benchmark candidate**; phase2e can be compared later if pack-wide results are borderline.

Adi's Pi recorder at 1920×1080 is **correct for today's calibration and benchmark**. It does not block the phase2e + 4×8 experiment. Consider before any 4K test: higher H264 bitrate, metadata sidecar, longer drift logging — but **do not wait on 4K to run the benchmark above**.
