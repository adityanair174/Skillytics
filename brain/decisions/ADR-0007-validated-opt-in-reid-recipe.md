---
type: decision
title: Validated Opt-In ReID Recipe
slug: brain/decisions/adr-0007-validated-opt-in-reid-recipe
tags:
- skillytics
- brain
- decision
- model
- accepted
decision_id: ADR-0007
decision_type: model
decision_status: accepted
updated: 2026-07-19
summary: Explicit ReID runs use OSNet de-crossing at 0.20 with guarded handoff refinement; geometry remains the overall identity default.
backup_wiki_path: wiki/audit/decisions/ADR-0007-validated-opt-in-reid-recipe.md
source_paths:
- product_pipeline/src/product_pipeline/associate_global_reid.py
- product_pipeline/configs/pipeline.default.yaml
- docs/agent-playbooks/global-reid-v2-2026-07-12.md
- evidence/benchmarks/reid-osnet-default-promotion-2026-07-19.json
---

# Validated Opt-In ReID Recipe

## What We Decided

Geometry stays the overall `run_game` identity default. An explicitly selected ReID run now
defaults to OSNet de-crossing at `0.20` with persistence `2`, window `8`, and guarded handoff
overlap refinement enabled.

## Why This Won

- Game4 improves from IDF1 `0.896` at OSNet `0.30` to `0.930`, with 28 switches and one of
  165 shared-frame conflicts
- candidate-blind high-confidence provisional QF2 improves from `0.922` to `0.959`, with 22
  switches and three of 361 conflicts
- disabling handoff at the selected threshold reduces IDF1 on both games (`0.913` Game4,
  `0.936` QF2), so the guarded refinement earns its default
- both games pass the `0.90` IDF1, 30-switch, and `0.02` conflict-rate gate

## What We Rejected Or Deferred

- QF2-only promotion of `0.22`: it scores well on QF2 but regresses on exact-anchor Game4
- treating QF1 as scored evidence: its GT files contain zero labeled boxes
- making ReID the overall identity default before a third fully labeled game and full-match
  portrait review
- detector or ball-model claims from identity-only GT

## Consequences

- plain `--identity-mode reid` resolves to the validated OSNet/handoff recipe
- most added raw IDs are sub-15-frame leftovers filtered by active-minimap and core-player
  eligibility gates
- explicit feature/threshold overrides and the negative handoff flag remain available

## Evidence And Anchors

- [Promotion evidence](../../evidence/benchmarks/reid-osnet-default-promotion-2026-07-19.json)
- [Global ReID A/B](../../docs/agent-playbooks/global-reid-v2-2026-07-12.md)
- [ReID implementation](../../product_pipeline/src/product_pipeline/associate_global_reid.py)

## Review Triggers

- a third labeled game fails the accepted identity gate
- full-match QA exposes sustained duplicate core-player portraits
- calibration or person tracking changes materially
