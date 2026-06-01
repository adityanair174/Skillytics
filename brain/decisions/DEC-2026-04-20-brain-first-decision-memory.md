---
type: decision
title: Brain-First Decision Memory Contract
slug: brain/decisions/dec-2026-04-20-brain-first-decision-memory
tags:
- skillytics
- brain
- decision
- process
- accepted
decision_id: DEC-2026-04-20-BRAIN-FIRST
decision_type: process
decision_status: accepted
updated: 2026-04-20
summary: Brain plus gBrain is now the main decision-memory system, while wiki remains backup and explainer documentation.
source_paths:
- product_pipeline/src/product_pipeline/brain_writer.py
- scripts/sync_repo_memory.py
- scripts/sync_repo_memory.sh
- scripts/install_wiki_audit_hooks.sh
- brain/RESOLVER.md
- brain/schema.md
---

# Brain-First Decision Memory Contract

## What We Decided

`brain/` is now the canonical decision-memory surface for the repo, and `gBrain` is the primary query layer over that memory. `wiki/` stays valuable, but only as backup and explainer documentation.

## Why This Won

- one versioned markdown memory surface is easier to query consistently six months later than reconstructing history from multiple documentation layers
- Obsidian can open `brain/` directly, so the same files work for human browsing, graph inspection, and model retrieval
- gBrain becomes more trustworthy when its primary indexed content is stable decision memory rather than only generated run pages and mirrored docs

## What We Rejected Or Deferred

- treating gBrain's local database alone as the source of truth
- keeping wiki as the primary authority while expecting models to answer from brain memory
- relying on recollection or chat transcripts instead of durable decision notes

## Consequences

- if a change resets project truth, add or update a page in `brain/decisions/` first
- generated run pages and rollups continue to live in `brain/`, but they now support the decision layer instead of replacing it
- wiki pages can mirror, summarize, or explain brain decisions, but they should not outrank them

## Evidence And Anchors

- [Brain resolver](../RESOLVER.md)
- [Brain schema](../schema.md)
- [Brain writer](../../../product_pipeline/src/product_pipeline/brain_writer.py)
- [Repo sync entrypoint](../../../scripts/sync_repo_memory.py)
- [Hook sync wrapper](../../../scripts/sync_repo_memory.sh)

## Review Triggers

- reopen if the team intentionally moves durable decision memory to a different versioned surface
- update this page if the brain refresh or query contract changes materially
