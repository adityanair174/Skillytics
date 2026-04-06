---
title: ADR-0006 Review Gated Auto Audit Drafts
page_type: decision
status: canonical
updated: 2026-04-06
summary: Skillytics auto-generates review drafts for major changes, but keeps authoritative wiki and audit pages review-gated.
decision_id: ADR-0006
decision_date: 2026-04-06
decision_type: process
decision_status: accepted
supersedes:
superseded_by:
related_pages:
  - wiki/audit/index.md
  - wiki/audit/drafts/index.md
  - wiki/maintenance/change-classification.md
  - wiki/maintenance/definition-of-done.md
source_paths:
  - scripts/generate_wiki_audit_draft.py
  - scripts/install_wiki_audit_hooks.sh
  - product_pipeline/src/product_pipeline/wiki_audit_autodraft.py
  - product_pipeline/src/product_pipeline/wiki_audit_verify.py
artifact_paths:
---

# ADR-0006 Review Gated Auto Audit Drafts

## Context

Skillytics needs the knowledge base to stay current without letting automated systems silently rewrite the authoritative record.

## Decision

Major changes may auto-generate draft audit notes under `wiki/audit/drafts/`, but the authoritative knowledge pages, changelogs, decision register, and ADRs remain review-gated. Auto-generated drafts are helpers, not truth.

## Consequences

- the knowledge base gains immediate capture for major changes without auto-promoting that text into official records
- authoritative audit surfaces stay human or agent reviewed
- local git hooks may generate draft notes and block pushes when the official wiki/audit contract is missing

## Review Triggers

- revisit if Skillytics adopts fully autonomous wiki maintenance
- revisit if the draft workflow becomes too noisy or blocks desired development flow

## Read Next

- [[wiki/audit/drafts/index]]
- [[wiki/maintenance/definition-of-done]]
- [[wiki/audit/product-change-log]]
