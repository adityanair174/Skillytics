---
title: Definition Of Done
page_type: schema
status: canonical
updated: 2026-04-06
summary: Completion checklist for major changes that affect product or infra truth in Skillytics.
source_paths:
  - wiki/maintenance/change-classification.md
  - wiki/maintenance/wiki-update-playbook.md
  - wiki/audit/index.md
  - scripts/verify_wiki_audit.py
---

# Definition Of Done

## What This Page Answers

This page answers what must be updated before a major change is considered complete.

## Major Product Change

A major product change is done only when all of the following are true:

1. the relevant knowledge pages under `wiki/core/`, `wiki/research/`, or `wiki/catalogs/` are updated
2. `wiki/audit/product-change-log.md` has a new append-only entry
3. an ADR exists or is updated if the change resets product truth rather than only implementation detail
4. any auto-generated draft under `wiki/audit/drafts/` has been reviewed rather than copied blindly
5. `wiki/current-state.md` is updated if the active default or current workspace truth changed
6. `python3 scripts/verify_wiki_audit.py --base-ref HEAD` passes

## Major Infra Change

A major infra change is done only when all of the following are true:

1. the relevant infra knowledge pages are updated, especially `wiki/core/api-and-worker-flow.md` and related contracts
2. `wiki/audit/infra-change-log.md` has a new append-only entry
3. an ADR exists or is updated if the infra change resets system truth rather than only implementation detail
4. any auto-generated draft under `wiki/audit/drafts/` has been reviewed rather than copied blindly
5. `wiki/current-state.md` is updated if the live operating model changed
6. `python3 scripts/verify_wiki_audit.py --base-ref HEAD` passes

## Minor Change

Minor refactors, local cleanups, and non-behavioral edits do not require ADRs or changelog entries. If the change does not alter product or infra truth, keep the audit layer untouched.

## Read Next

- [[wiki/maintenance/change-classification]]
- [[wiki/maintenance/wiki-update-playbook]]
- [[wiki/audit/index]]
