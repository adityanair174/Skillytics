---
title: Product Overview
page_type: overview
status: canonical
updated: 2026-04-06
summary: High-level description of the current Skillytics product and the job it is built to do.
source_paths:
  - README.md
  - SKILLYTICS_PRODUCT_PIPELINE.skill.md
  - product_pipeline/README.md
  - product_pipeline/PRODUCT_DECISIONS.md
aliases:
  - Product
---

# Product Overview

## What This Page Answers

This page answers what Skillytics is building, who it is for, and what the repo currently treats as the real product instead of background experimentation.

## Current Truth

Skillytics is currently a two-camera football analytics system for batch processing match footage. The active product takes left and right fixed-camera videos, calibrates both cameras into a shared metric field space, tracks players across both views, computes movement and distance in meters, and exports artifacts that can be inspected locally or delivered through a thin cloud job flow.

The canonical implementation lives in `product_pipeline/`. When the repo talks about “the product pipeline,” it means that workspace.

## What Problem It Solves

The core job-to-be-done is: take raw two-camera match footage and turn it into reliable spatial analytics without requiring a fragile stitched panorama or a large real-time system.

That means the product is optimized for:

- batch ingestion of two fixed cameras
- metric player movement on the field plane
- consistent artifact export for later review or download
- optional ball and game analytics when the ball workflow is enabled

## Who It Is For

The repo reads like an internal engineering product system rather than a polished consumer app. The immediate audience is:

- engineers working on the product pipeline
- agents helping with implementation, debugging, and onboarding
- internal operators who need repeatable run outputs

## What The Product Is Not

The current product is not:

- a stitching-first panorama system
- a real-time stream processor
- a generic research repo where every folder is equally valid
- a ball-only tracker project, even though that program lives in the same workspace

## Why The Repo Looks Bigger Than The Product

The repo contains older pipelines, notebooks, dataset tooling, local run outputs, and training artifacts. Those are important for research memory, but they are not the main product surface. This is why the wiki separates canonical pages from research pages and local artifact catalogs.

## Important Files

- [../../README.md](../../README.md)
- [../../SKILLYTICS_PRODUCT_PIPELINE.skill.md](../../SKILLYTICS_PRODUCT_PIPELINE.skill.md)
- [../../product_pipeline/README.md](../../product_pipeline/README.md)
- [../../product_pipeline/PRODUCT_DECISIONS.md](../../product_pipeline/PRODUCT_DECISIONS.md)

## Key Constraints

- the current product path assumes exactly two match cameras: `left` and `right`
- calibration quality is a hard dependency, not an optional enhancement
- the system is intentionally batch-first
- optional ball analytics extend the core run, but they do not redefine the product center

## Read Next

- [[architecture-and-finalized-approach]]
- [[canonical-two-camera-pipeline]]
- [[repo-map]]
