---
type: decision
title: Seeded Team Identification V1
slug: brain/decisions/dec-2026-04-17-seeded-team-identification-v1
tags:
- skillytics
- brain
- decision
- product
- analytics
- accepted
decision_id: DEC-2026-04-17-TEAM-ID-V1
decision_type: product
decision_status: accepted
updated: 2026-04-20
summary: Team identification moved from unsupervised jersey-color clustering to seeded Team A / Team B assignment with goalkeeper and non-player exclusions.
source_paths:
- product_pipeline/src/product_pipeline/team_detection.py
- product_pipeline/src/product_pipeline/run_game.py
- product_pipeline/src/product_pipeline/game_analytics.py
- product_pipeline/src/product_pipeline/seed_thumbnails.py
- wiki/core/team-identification.md
---

# Seeded Team Identification V1

## What We Decided

Team identification now uses a seeded, match-local Team A / Team B workflow. The operator provides exemplar player IDs, and the system propagates labels to the core player set. Goalkeepers and non-players are excluded from team prototypes and team analytics.

## Why This Won

- the old unsupervised jersey-color clustering was unstable, could flip labels across runs, and let referees or edge cases poison clusters
- seeded labels give a stable, auditable assignment surface
- team possession and pass analytics need label stability more than they need zero operator input

## What We Rejected Or Deferred

- silent fallback to the older unsupervised k-means path
- letting goalkeepers and non-players contaminate outfield team prototypes
- pretending low-margin inferred assignments are trustworthy enough for team analytics

## Consequences

- no seeds means no trusted team-identification artifact and no authoritative team analytics surface
- low-margin labels may still render visually while staying out of possession and pass rollups
- output bundles now carry team-identification artifacts and assignment audit fields

## Evidence And Anchors

- [Team identification backup page](../../../wiki/core/team-identification.md)
- [Team detection implementation](../../../product_pipeline/src/product_pipeline/team_detection.py)
- [Seed thumbnail helper](../../../product_pipeline/src/product_pipeline/seed_thumbnails.py)
- [Run pipeline wiring](../../../product_pipeline/src/product_pipeline/run_game.py)
- [Analytics gating](../../../product_pipeline/src/product_pipeline/game_analytics.py)

## Review Triggers

- reopen if a stronger low-touch identification method beats seeded assignment in stability and auditability
- update this page if the seed contract, margin gating, or goalkeeper/non-player handling changes materially
