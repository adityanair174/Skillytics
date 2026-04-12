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

This brain is the experiment-memory layer for Skillytics. It is intentionally narrower than the curated project wiki.

## Filing Rules

1. `brain/sources/pipeline-runs/`
   Store one generated page per run manifest. These pages are the searchable record of what a run did, which calibration it used, and what quality signals it produced.
2. `brain/concepts/`
   Store generated rollups that summarize trends across runs, models, calibrations, and benchmarks.
3. `brain/concepts/wiki/`
   Store normalized mirrors of selected curated wiki pages so gBrain can retrieve them without depending on Skillytics-specific frontmatter conventions.
4. `evidence/pipeline-runs/`
   Store the tracked manifest seed set for canonical smoke and validation runs. These manifests feed the generated brain and keep the repo truth stable even when local `output/` folders are absent.

## Boundaries

- `wiki/` remains the canonical human-maintained knowledge layer.
- `brain/` is a generated operational memory layer.
- `evidence/` is a small tracked manifest seed set, not a replacement for the full local artifact bundles.
- `run_game.py` stays the system of record for pipeline execution; this brain is updated after the fact through `product-brain`.
