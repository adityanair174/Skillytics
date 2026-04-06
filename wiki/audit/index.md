---
title: Audit And Traceability
page_type: moc
status: canonical
updated: 2026-04-06
summary: Official audit hub for major product, infra, model, benchmark, and process decisions in Skillytics.
source_paths:
  - wiki/maintenance/wiki-maintainer-schema.md
  - wiki/maintenance/wiki-update-playbook.md
  - wiki/maintenance/change-classification.md
  - product_pipeline/PRODUCT_DECISIONS.md
  - product_pipeline/README.md
artifact_paths:

aliases:
  - Audit
  - Traceability
---

# Audit And Traceability

## What This Page Answers

This page answers where major decisions live, where major changes are logged, and how to keep the wiki auditable as Skillytics evolves.

## Current Truth

`wiki/` is now the official, repo-versioned operating record for major product and infra decisions. The wiki maintenance log records wiki upkeep only. Product, infra, model, benchmark, and process history now belongs in the audit layer below.

## Official Record Types

- `decision-register.md`: master index of accepted, superseded, rejected, and draft ADRs
- `product-change-log.md`: append-only log of product, pipeline, calibration, model, and benchmark changes
- `infra-change-log.md`: append-only log of backend, storage, queue, worker, deployment, and operational changes
- `decisions/ADR-*.md`: durable decision records
- `daily/`: Obsidian capture inbox only; entries here are not authoritative until distilled
- `drafts/`: auto-generated review queue for major-change suggestions; drafts are not authoritative

## Working Loop

1. Capture raw observations in `wiki/audit/daily/` if needed.
2. Let hooks or manual commands generate review drafts in `wiki/audit/drafts/` when major code changes land.
3. Distill durable changes into the relevant change log.
4. Write or update an ADR when the change is a decision, not only implementation work.
5. Update the relevant knowledge pages and `current-state.md` when the active truth changed.
6. Run `python3 scripts/verify_wiki_audit.py --base-ref HEAD`.

## Pages

- [[wiki/audit/decision-register]]
- [[wiki/audit/product-change-log]]
- [[wiki/audit/infra-change-log]]
- [[wiki/audit/daily/README|Daily Capture Inbox]]
- [[wiki/audit/drafts/index|Auto Draft Inbox]]
- [[wiki/templates/index|Template Library]]

## Read Next

- [[wiki/audit/decision-register]]
- [[wiki/maintenance/change-classification]]
- [[wiki/maintenance/definition-of-done]]
