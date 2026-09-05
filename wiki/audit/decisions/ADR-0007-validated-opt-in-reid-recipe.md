---
title: ADR-0007 Validated Opt-In ReID Recipe
page_type: decision
status: canonical
updated: 2026-07-19
summary: Explicit ReID runs use OSNet de-crossing at 0.20 with guarded handoff refinement, while geometry remains the overall identity default.
decision_id: ADR-0007
decision_date: 2026-07-19
decision_type: model
decision_status: accepted
supersedes:
superseded_by:
related_pages:
  - wiki/core/canonical-two-camera-pipeline.md
  - wiki/catalogs/benchmarks-and-gt.md
  - wiki/research/experiment-history.md
source_paths:
  - product_pipeline/src/product_pipeline/associate_global_reid.py
  - product_pipeline/configs/pipeline.default.yaml
  - docs/agent-playbooks/global-reid-v2-2026-07-12.md
artifact_paths:
  - evidence/benchmarks/reid-osnet-default-promotion-2026-07-19.json
---

# ADR-0007 Validated Opt-In ReID Recipe

## Context

The opt-in ReID path originally retained torso-color de-crossing at `0.35`, while the better
OSNet recipe required manual flags. QF2 exposed same-team local-track swaps that survived the
less sensitive splitter. Promoting a QF2-only threshold would be unsafe because QF2 became
tuning data and its high-confidence identity pack remains provisional.

## Decision

Keep geometry as the overall `run_game` identity default. When ReID is explicitly selected,
use OSNet de-crossing at threshold `0.20`, persistence `2`, and window `8`, with guarded
handoff overlap refinement enabled. Keep duplicate suppression, cluster consistency, the
sustained-tail guard, and all detector/ball weights unchanged.

## Consequences

- explicit ReID runs no longer require extra feature, threshold, or handoff flags to use the
  validated recipe
- the recipe passes the global identity gate on existing labeled Game4 and candidate-blind
  high-confidence provisional QF2 GT
- lower-threshold splitting creates extra sub-15-frame leftovers, but active-minimap and
  core-player gates filter them before they become meaningful player trails or portraits
- CLI overrides and `--no-identity-handoff-overlap-trim` remain available for controlled
  rollback
- this decision does not claim detector accuracy and does not promote ReID over geometry
  globally

## Review Triggers

- reopen if a third fully labeled game regresses below IDF1 `0.90`, exceeds 30 switches, or
  exceeds a `0.02` cross-camera conflict rate
- reopen if full-match portrait review shows sustained duplicate core-player identities
- reconsider the overall geometry default only after third-game GT and full-match product QA
- repeat the benchmark when calibration or the underlying person tracker changes materially

## Read Next

- [[wiki/audit/decision-register]]
- [[wiki/audit/product-change-log]]
- [[wiki/core/canonical-two-camera-pipeline]]
