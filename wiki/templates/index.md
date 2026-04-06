---
title: Template Library
page_type: template
status: canonical
updated: 2026-04-06
summary: Obsidian template library for ADRs, change-log entries, and daily capture notes.
source_paths:
  - wiki/audit/index.md
  - wiki/maintenance/wiki-maintainer-schema.md
  - wiki/maintenance/definition-of-done.md
---

# Template Library

## What This Page Answers

This page answers which Obsidian templates exist and when to use each one.

## Templates

- `adr-note-template.md`: start a new ADR under `wiki/audit/decisions/`
- `product-change-log-entry-template.md`: append a durable entry to `wiki/audit/product-change-log.md`
- `infra-change-log-entry-template.md`: append a durable entry to `wiki/audit/infra-change-log.md`
- `daily-capture-template.md`: create a capture note in `wiki/audit/daily/`

## Usage Rules

- use ADRs for durable decisions
- use changelog templates for append-only audit history
- use the daily template only for capture, not as the final record

## Read Next

- [[wiki/audit/index]]
- [[wiki/maintenance/change-classification]]
- [[wiki/maintenance/definition-of-done]]
