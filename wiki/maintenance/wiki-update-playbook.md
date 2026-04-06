---
title: Wiki Update Playbook
page_type: schema
status: canonical
updated: 2026-04-06
summary: Concrete workflow for refreshing the wiki and audit layer after meaningful repo or local-artifact changes.
source_paths:
  - wiki/maintenance/wiki-maintainer-schema.md
  - product_pipeline/README.md
  - product_pipeline/PRODUCT_DECISIONS.md
---

# Wiki Update Playbook

## When To Run This

Run this playbook after any meaningful change in:

- canonical product behavior
- major process or decision logic
- calibration workflow
- ball-tracker baseline or benchmark status
- dataset/weight lineage that affects current decisions
- cloud API/worker flow
- notable local artifact evidence that changes what a new agent should know

## Refresh Workflow

1. Start at `wiki/index.md`, `wiki/current-state.md`, and `wiki/audit/index.md`.
2. Classify the change using `wiki/maintenance/change-classification.md`.
3. Identify the source cluster that changed:
   - product docs and code
   - tests
   - calibration assets
   - ball-tracker artifacts
   - datasets and weights
   - infra and deployment code or docs
4. Re-read the relevant source files and local summaries.
5. Update the smallest complete set of knowledge pages that fully captures the change.
6. Review any auto-generated drafts under `wiki/audit/drafts/` and promote only the correct parts.
7. Append to the relevant change log under `wiki/audit/`.
8. Create or update an ADR if the change resets current truth instead of only implementation detail.
9. Refresh `current-state.md` if the change affects what is true right now.
10. Refresh section hubs or `index.md` if navigation changed.
11. Append a dated entry to `maintenance/log.md` only if the wiki system itself changed.
12. Run `python3 scripts/verify_wiki_audit.py --base-ref HEAD`.

## Verification Checklist

- every page is reachable from `wiki/index.md` or a section hub
- every `source_paths` entry exists
- every `artifact_paths` entry exists or is clearly described as local-only context
- repo-root `.obsidian/` points templates to `wiki/templates/` and daily notes to `wiki/audit/daily/`
- current canonical truths still match:
  - two-camera batch product
  - no stitching as canonical
  - `hybrid_moderate` as ball baseline
  - `paired_benchmark_v2` as ball benchmark of record
- candidate pages still describe non-promotion accurately
- major product changes touch `wiki/audit/product-change-log.md`
- major infra changes touch `wiki/audit/infra-change-log.md`

## Writing Checklist

- say what the page answers
- state current truth early
- explain the decision logic, not only the mechanics
- include high-value file and artifact anchors
- end with `Read Next`
- keep audit records append-only
- keep daily notes capture-only until distilled
- treat auto-generated drafts as starting points, not final text

## Read Next

- [[wiki/audit/index|Audit And Traceability]]
- [[wiki/maintenance/change-classification]]
- [[wiki/maintenance/definition-of-done]]
- [[wiki/maintenance/wiki-maintainer-schema]]
- [[wiki/maintenance/log]]
