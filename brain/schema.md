---
type: concept
title: Skillytics Brain Schema
slug: brain/schema
tags:
- skillytics
- brain
- schema
---

# Skillytics Brain Schema

## Page Families

- Decision pages use `type: decision` and live under `brain/decisions/`.
- Run pages use `type: source` and one stable slug per output directory.
- Generated rollups, indexes, and wiki mirrors use `type: concept`.

## Decision Page Contract

Each canonical decision page should include:

- the winning choice
- the problem or context that forced the decision
- why this option beat the alternatives
- the options rejected, deferred, or explicitly kept non-canonical
- evidence anchors such as code, manifests, benchmarks, or run pages
- review triggers for reopening the choice

Decision pages are human-authored and should never be overwritten by `product-brain` refreshes.

## Run Page Contract

Each generated run page includes:

- an executive summary of the run outcome
- inputs and settings summary
- calibration quality summary
- model and config summary
- counts and analytics summary
- one canonical manifest link into `evidence/pipeline-runs/` when tracked
- optional links back to local exported outputs when those files exist in the workspace
- one deterministic evidence entry in the timeline

## Wiki Mirror Contract

Each mirrored wiki page:

- keeps the original page title
- uses `type: concept`
- carries normalized `tags`
- preserves original frontmatter as `wiki_*` keys
- rewrites standalone body `---` separators to `***` so gBrain does not treat them as timeline splits

## Refresh Commands

- `product-brain bootstrap`
- `product-brain record-run --manifest <path>`
- `product-brain import-gbrain [--embed-stale]`
- `product-brain sync-memory [--embed-stale]`
