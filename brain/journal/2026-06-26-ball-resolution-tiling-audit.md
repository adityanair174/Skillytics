---
type: journal
title: Ball Resolution And Tiling Audit
slug: brain/journal/2026-06-26-ball-resolution-tiling-audit
tags:
- skillytics
- brain
- journal
- ball-tracking
- resolution
- audit
updated: 2026-06-26
decision_ref: DEC-2026-06-26-BALL-RES-TILING
summary: Audit session clarifying player vs ball accuracy, why 4K alone won't help ball recall, and pre-building a 4x6 finer-tiling config for the pending high-res test clip.
---

# 2026-06-26 — Ball resolution and tiling audit

## Why this session happened

We needed an honest accuracy picture before investing in higher-res capture. The risk was recording 4K, seeing no ball improvement, and wrongly concluding resolution does not matter.

## Player side — what actually works

The strong part of the pipeline is **players**, not ball:

- Detection **precision ~0.98** — almost never hallucinates a player.
- Detection **recall ~0.80** — misses roughly one in five players per frame on labeled benchmark frames.
- Global **IDF1 ~0.795** after de-crossing impure tracks and OSNet ReID merge (was **0.56** before that work).

There is no “94%” figure in the benchmark record; those three numbers are the honest anchors.

## Ball side — the resolution catch

Good news: the pipeline reads **native resolution**; nothing downscales 4K to 1080p at ingest.

The catch is downstream:

1. Ball detection runs on **2×3 tiles** over the pitch ROI, each crop **upscaled 2×**, then fed to RF-DETR.
2. RF-DETR normalizes every crop to a **fixed square** (**560px** for base, **704px** for large-2026).
3. So at 4K with the **same tile grid**, each tile covers the same field fraction — you get more pixels, then throw them away in normalization. Ball effective size at the detector stays **~6–7px**.

**Implication:** 4K only helps if paired with **finer tiling** (target **4×6** global, **4×4** full-frame fallback), which should land the ball at **~2×** size (~**12–14px**) at inference.

This matches why 1080p config sweeps plateaued: threshold tuning cannot fix true non-detections when the ball is too small in model space. Hard-example retrain remains the other lever; finer tiling tests the geometry/resolution hypothesis first.

## What we did in-repo

Pre-built (no footage required):

- `product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4k.json`
- Sweep preset `hybrid_moderate_finer_tiling_4k`
- Config load test in `test_run_ball_track_v2.py`

Canonical decision page: [[dec-2026-06-26-ball-resolution-tiling-audit]]

## Where the loop pauses

Next step needs a **30–60s two-camera high-res clip** only the operator can record. Until then:

- Frozen runtime default stays `hybrid_moderate` ([[adr-0003]]).
- Finer-tiling config is staged, not promoted.

When the clip lands: run benchmark, check recall toward **~85%** with FP controlled, then decide whether to extend to `paired_benchmark_v2` labeling.

## Cost note

4×6 global tiling ≈ **4×** global-sweep detector cost (24 vs 6 tiles). Acceptable for a validation pass; not assumed for production until measured.
