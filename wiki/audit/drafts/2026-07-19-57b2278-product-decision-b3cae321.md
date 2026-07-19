---
title: Auto Audit Draft For Product + Decision Change
page_type: overview
status: local-only
updated: 2026-07-19
summary: Auto-generated audit draft for product, decision changes, pending review before promotion into the official record.
source_paths:
  - scripts/generate_wiki_audit_draft.py
  - product_pipeline/src/product_pipeline/wiki_audit_autodraft.py
  - wiki/maintenance/change-classification.md
artifact_paths:
---

# Auto Audit Draft For Product + Decision Change

## Current Truth

This note was auto-generated from `57b2278`. It is a draft helper, not an authoritative record. Promote only the reviewed parts into the official changelogs, ADRs, and knowledge pages.

## Classification

- change_kind: `product, decision`
- major_change: `true`
- requires_adr: `true`
- target_logs:
- [[wiki/audit/product-change-log]]

## Changed Paths

- [brain/decisions/ADR-0007-validated-opt-in-reid-recipe.md](../../brain/decisions/ADR-0007-validated-opt-in-reid-recipe.md)
- [brain/decisions/index.md](../../brain/decisions/index.md)
- [docs/agent-playbooks/global-reid-v2-2026-07-12.md](../../docs/agent-playbooks/global-reid-v2-2026-07-12.md)
- [evidence/benchmarks/reid-osnet-default-promotion-2026-07-19.json](../../evidence/benchmarks/reid-osnet-default-promotion-2026-07-19.json)
- [product_pipeline/PRODUCT_DECISIONS.md](../../product_pipeline/PRODUCT_DECISIONS.md)
- [product_pipeline/README.md](../../product_pipeline/README.md)
- [product_pipeline/configs/pipeline.default.yaml](../../product_pipeline/configs/pipeline.default.yaml)
- [product_pipeline/src/product_pipeline/associate_global_reid.py](../../product_pipeline/src/product_pipeline/associate_global_reid.py)
- [product_pipeline/src/product_pipeline/run_game.py](../../product_pipeline/src/product_pipeline/run_game.py)
- [product_pipeline/tests/test_associate_global_reid.py](../../product_pipeline/tests/test_associate_global_reid.py)
- [wiki/audit/decision-register.md](../../wiki/audit/decision-register.md)
- [wiki/audit/decisions/ADR-0007-validated-opt-in-reid-recipe.md](../../wiki/audit/decisions/ADR-0007-validated-opt-in-reid-recipe.md)
- [wiki/audit/product-change-log.md](../../wiki/audit/product-change-log.md)
- [wiki/catalogs/benchmarks-and-gt.md](../../wiki/catalogs/benchmarks-and-gt.md)
- [wiki/core/canonical-two-camera-pipeline.md](../../wiki/core/canonical-two-camera-pipeline.md)
- [wiki/core/outputs-and-data-contract.md](../../wiki/core/outputs-and-data-contract.md)
- [wiki/current-state.md](../../wiki/current-state.md)

## Suggested Knowledge Pages

- [[wiki/core/architecture-and-finalized-approach]]
- [[wiki/current-state]]
- [[wiki/audit/decision-register]]
- [[wiki/core/canonical-two-camera-pipeline]]
- [[wiki/core/outputs-and-data-contract]]
- [[wiki/audit/index]]

## Suggested Audit Actions

- review the changed paths and refine the actual summary before copying anything into the official record
- append a reviewed entry to the correct changelog(s)
- write or update an ADR under [[wiki/audit/decisions]]
- update [[wiki/current-state]] if the active truth changed
- run `python3 scripts/verify_wiki_audit.py --base-ref HEAD`

## Suggested Changelog Seed

- summary seed: replace this with a reviewed one-sentence explanation of what materially changed
- affected areas seed: start from the suggested knowledge pages above
- evidence seed: use the changed paths list above and add the strongest code, docs, or artifact anchors

## Review Checklist

- confirm the change is actually major
- confirm whether it is product, infra, or both
- confirm whether a new ADR is required
- remove any incorrect suggested pages before promoting the update

## Review Outcome

- reviewed on `2026-07-19`
- classification as a major product/model decision is correct
- authoritative content was already written to ADR-0007, the decision register,
  product change log, current-state page, ReID runbook, and durable benchmark evidence
- this file remains a non-authoritative trace of the post-commit hook; no draft text was
  copied blindly into the canonical record

## Read Next

- [[wiki/audit/index]]
- [[wiki/maintenance/change-classification]]
- [[wiki/maintenance/definition-of-done]]
