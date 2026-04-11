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

## Boundaries

- `wiki/` remains the canonical human-maintained knowledge layer.
- `brain/` is a generated operational memory layer.
- `run_game.py` stays the system of record for pipeline execution; this brain is updated after the fact through `product-brain`.
