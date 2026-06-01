---
type: decision
title: Review-Gated Auto Audit Drafts
slug: brain/decisions/adr-0006-review-gated-auto-audit-drafts
tags:
- skillytics
- brain
- decision
- process
- accepted
decision_id: ADR-0006
decision_type: process
decision_status: accepted
updated: 2026-04-20
summary: Automation can draft audit notes, but authoritative knowledge remains review-gated.
backup_wiki_path: wiki/audit/decisions/ADR-0006-review-gated-auto-audit-drafts.md
source_paths:
- scripts/generate_wiki_audit_draft.py
- scripts/install_wiki_audit_hooks.sh
- product_pipeline/src/product_pipeline/wiki_audit_autodraft.py
---

# Review-Gated Auto Audit Drafts

## What We Decided

Automation may generate draft audit notes, but authoritative knowledge pages and decision records remain review-gated.

## Why This Won

- the repo needs faster capture of major changes without letting automation silently rewrite the record
- review gating keeps durable truth pages trustworthy
- draft generation is useful as a memory aid, but not as the authority

## What We Rejected Or Deferred

- fully autonomous promotion of draft notes into official records
- letting helper scripts overwrite decision memory without review
- treating generated changelog text as a substitute for explicit decisions

## Consequences

- auto-generated drafts are helpers, not truth
- durable decision memory still requires human or agent review
- hooks may generate drafts and enforce the contract, but they do not replace decision pages

## Evidence And Anchors

- [Audit draft generator](../../../scripts/generate_wiki_audit_draft.py)
- [Hook installer](../../../scripts/install_wiki_audit_hooks.sh)
- [Audit backup index](../../../wiki/audit/index.md)

## Review Triggers

- reopen if Skillytics intentionally adopts fully autonomous knowledge maintenance
- update this page if the draft workflow becomes too noisy or if review gates change materially
