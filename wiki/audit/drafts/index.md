---
title: Auto Draft Inbox
page_type: moc
status: local-only
updated: 2026-04-06
summary: Review queue for auto-generated audit drafts created from major code and infra changes.
source_paths:
  - scripts/generate_wiki_audit_draft.py
  - scripts/install_wiki_audit_hooks.sh
  - product_pipeline/src/product_pipeline/wiki_audit_autodraft.py
---

# Auto Draft Inbox

## What This Page Answers

This page answers where the auto-generated audit drafts land and how they should be used safely.

## Current Truth

Auto-generated drafts are helpers, not authoritative records. They exist so major changes can leave a trace in the vault immediately, while still requiring human or agent review before promotion into official changelogs, ADRs, or current-state pages.

## Workflow

1. hooks or manual commands create drafts in this folder
2. review the draft for correctness
3. copy only the durable, accurate parts into the official audit and knowledge pages
4. delete or archive stale drafts once the authoritative update is complete

## Commands

- generate from working-tree diff: `python3 scripts/generate_wiki_audit_draft.py --base-ref HEAD`
- generate from staged changes: `python3 scripts/generate_wiki_audit_draft.py --staged`
- generate from last commit: `python3 scripts/generate_wiki_audit_draft.py --last-commit`
- install local git hooks: `./scripts/install_wiki_audit_hooks.sh`

## Read Next

- [[wiki/audit/index]]
- [[wiki/maintenance/definition-of-done]]
- [[wiki/maintenance/change-classification]]
