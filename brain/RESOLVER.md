---
type: concept
title: Skillytics Brain Resolver
slug: brain/resolver
tags:
- skillytics
- brain
- resolver
---

# Skillytics Brain Resolver

## Purpose

This brain is the canonical decision-memory layer for Skillytics. It is the surface that GPT, Claude, Codex, and Obsidian should read first when the question is "what did we decide, why did we decide it, and what evidence supported it?"

## Filing Rules

1. `brain/decisions/`
   Store human-authored canonical decision pages. Every major product, infra, model, benchmark, or workflow decision should land here first, with the winning choice, rejected alternatives, and evidence links.
2. `brain/sources/pipeline-runs/`
   Store one generated page per run manifest. These pages are the searchable record of what a run did, which calibration it used, and what quality signals it produced.
3. `brain/concepts/`
   Store generated rollups that summarize trends across runs, models, calibrations, and benchmarks.
4. `brain/concepts/wiki/`
   Store normalized mirrors of selected wiki pages as backup/reference pages. They help retrieval, but they are not the authority when a canonical decision page exists in `brain/decisions/`.
5. `evidence/pipeline-runs/`
   Store the tracked manifest seed set for canonical smoke and validation runs. These manifests feed the generated brain and keep the repo truth stable even when local `output/` folders are absent.

## Boundaries

- `brain/` is the canonical human-maintained plus generated memory layer.
- `gBrain` is the main query surface over `brain/`; it should answer from `brain/` first.
- `wiki/` is backup/explainer documentation and can mirror or summarize `brain/`, but it should not outrank a canonical decision page in `brain/decisions/`.
- `evidence/` is a small tracked manifest seed set, not a replacement for the full local artifact bundles.
- `run_game.py` stays the system of record for pipeline execution; this brain is updated after the fact through `product-brain`.

## Operating Rule

- If a change resets project truth, update or add a page under `brain/decisions/` first.
- Then update wiki backup pages, explainers, or audit logs as needed.
