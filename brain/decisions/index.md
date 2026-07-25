---
type: concept
title: Skillytics Decision Index
slug: brain/decisions/index
tags:
- skillytics
- brain
- decisions
- index
decision_page_count: 14
---

# Skillytics Decision Memory

- This directory is the canonical decision surface for the repo.
- When a decision page here conflicts with a wiki explainer, trust the decision page here.
- Use wiki pages as secondary explanation and backup context.

## Counts

- `decision_pages`: `14`
- `status:accepted`: `12`
- `status:proposed`: `2`
- `type:benchmark`: `1`
- `type:infra`: `1`
- `type:model`: `3`
- `type:process`: `4`
- `type:product`: `5`

## Decision Pages

| ID | Title | Type | Status | Updated | Summary |
| --- | --- | --- | --- | --- | --- |
| `ADR-0001` | [Canonical Two-Camera Batch With No Stitching](ADR-0001-canonical-two-camera-batch-no-stitching.md) | `product` | `accepted` | `2026-04-20` | The canonical product path stays raw left/right cameras to metric field space, and stitched video is not the runtime truth surface. |
| `ADR-0002` | [Thin S3 API SQS Worker Backend](ADR-0002-thin-s3-api-sqs-worker-backend.md) | `infra` | `accepted` | `2026-04-20` | The cloud/backend layer stays thin and wraps the canonical batch pipeline instead of replacing it. |
| `ADR-0003` | [Frozen Hybrid Moderate Ball Baseline](ADR-0003-frozen-hybrid-moderate-ball-baseline.md) | `model` | `accepted` | `2026-04-20` | The ball-tracker program treats hybrid_moderate as the frozen baseline that candidates must beat before promotion. |
| `ADR-0004` | [Paired Benchmark V2 As Benchmark Of Record](ADR-0004-paired-benchmark-v2-benchmark-of-record.md) | `benchmark` | `accepted` | `2026-04-20` | Ball-tracker promotion decisions are judged on paired_benchmark_v2, not on isolated wins or intuition. |
| `ADR-0005` | [Seeded Guidance Calibration Workflow](ADR-0005-seeded-guidance-calibration-workflow.md) | `process` | `accepted` | `2026-04-20` | Calibration uses seeded guidance and validation instead of broad unguided clicking. |
| `ADR-0006` | [Review-Gated Auto Audit Drafts](ADR-0006-review-gated-auto-audit-drafts.md) | `process` | `accepted` | `2026-04-20` | Automation can draft audit notes, but authoritative knowledge remains review-gated. |
| `ADR-0007` | [Validated Opt-In ReID Recipe](ADR-0007-validated-opt-in-reid-recipe.md) | `model` | `accepted` | `2026-07-19` | Explicit ReID runs use OSNet de-crossing at 0.20 with guarded handoff refinement; geometry remains the overall identity default. |
| `DEC-2026-04-17-TEAM-ID-V1` | [Seeded Team Identification V1](DEC-2026-04-17-seeded-team-identification-v1.md) | `product` | `accepted` | `2026-04-20` | Team identification moved from unsupervised jersey-color clustering to seeded Team A / Team B assignment with goalkeeper and non-player exclusions. |
| `DEC-2026-04-20-BRAIN-FIRST` | [Brain-First Decision Memory Contract](DEC-2026-04-20-brain-first-decision-memory.md) | `process` | `accepted` | `2026-04-20` | Brain plus gBrain is now the main decision-memory system, while wiki remains backup and explainer documentation. |
| `DEC-2026-06-13-CHECKERBOARD-INTRINSICS` | [Checkerboard Fisheye Intrinsics And Near-Touchline Capture Gap](DEC-2026-06-13-checkerboard-intrinsics-and-touchline-capture-gap.md) | `process` | `accepted` | `2026-06-13` | Adopt full-frame checkerboard-derived fisheye intrinsics as the lens foundation, and recognize the near-touchline minimap error as a cone-capture gap (no ground truth at the touchline), not a lens-model or re-click problem. |
| `DEC-2026-06-14-MINIMAP-REVIEW-OUTPUT` | [Minimap Review Output And Promotion Gates](DEC-2026-06-14-minimap-review-output-and-promotion-gates.md) | `product` | `accepted` | `2026-06-14` | Every pipeline run must produce a review combo video with left raw detections, right raw detections, and the minimap below; calibration promotion remains gated by fresh projection, fresh global association, active-player filtering, edge-anchor checks, and raw ball pixel evidence. |
| `DEC-2026-06-20-FIXED-MOUNT-ARCH` | [Fixed-Mount Deployment Architecture And Per-Game Drift Gate](DEC-2026-06-20-fixed-mount-architecture.md) | `product` | `proposed` | `2026-06-20` | Cameras are permanently mounted per ground, so calibration is a once-per-ground manual-click setup whose output is stored in a ground registry and reused every game, guarded by a per-game drift gate that reuses, auto-corrects, or flags-for-re-click. The drift gate, ground registry, cloud ingest, GPU throughput, and stats delivery are not yet built. |
| `DEC-2026-06-26-BALL-RES-TILING` | [Ball Resolution And Finer-Tiling Audit](DEC-2026-06-26-ball-resolution-tiling-audit.md) | `model` | `proposed` | `2026-06-28` | Pipeline A/B on the June 27 high-res smoke windows corrected the crop-level "4K is the lever" claim. Finer tiling is the big lever; 1080p+4x8+phase2g is the next candidate, not a promoted default. Loose recall is insufficient because IoU-qualified localization remains weak; require IoU recall, out-of-frame FP, occluded-track rate, and full paired_benchmark_v2 validation before promotion. |
| `DEC-2026-07-18-BALL-MINIMAP-DISPLAY` | [Trust-Aware Ball Minimap Display Default](DEC-2026-07-18-ball-minimap-display-default.md) | `product` | `accepted` | `2026-07-18` | Promote the trust-aware, zero-lag ball display timeline as the default product minimap path while preserving the sanitized raw timeline for analytics and audit. |

## Operating Rule

- Add or update a page under `brain/decisions/` whenever the project chooses a new default, rejects a path, or promotes a benchmark/model/workflow.
- Link to evidence and code in the decision page itself so future model queries can answer from one place.
- Refresh gBrain after decision changes so GPT, Claude, and Codex can retrieve the updated memory.

---

## 2026-06-28 | decision-index-refresh

- Indexed `12` canonical decision pages.
- Decision types tracked: `5`.

---

## 2026-07-18 | ball-minimap-display-default

- Indexed `13` canonical decision pages.
- Promoted the trust-aware ball display timeline as the normal product minimap
  path without changing the frozen detector baseline.

---

## 2026-07-19 | validated-opt-in-reid-recipe

- Indexed `14` canonical decision pages.
- Promoted OSNet `0.20` plus guarded handoff refinement inside explicit ReID
  mode while retaining geometry as the overall identity default.
