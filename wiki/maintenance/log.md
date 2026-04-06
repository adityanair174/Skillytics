---
title: Wiki Log
page_type: log
status: canonical
updated: 2026-04-06
summary: Append-only log of major maintenance passes on the Skillytics wiki.
source_paths:
  - wiki/index.md
  - wiki/maintenance/wiki-maintainer-schema.md
---

# Wiki Log

## [2026-04-05] bootstrap | Initial Skillytics wiki creation

- created the first Obsidian-compatible wiki scaffold under `wiki/`
- added the home page, maintainer schema, and canonical-first subsystem pages
- anchored the initial synthesis to the root README, `product_pipeline` docs, key source modules, and tests
- marked older and adjacent repo areas explicitly instead of letting them blur into the canonical product path

## [2026-04-05] refresh | Synced wiki to integrated pipeline code

- refreshed the wiki after verifying the live repo had moved beyond the initial doc pass
- updated the canonical pipeline and output-contract pages to reflect optional ball tracking, team detection, richer player metrics, and `game_analytics.json` plus `ball_timeline.json`
- confirmed the cloud API/worker docs still described the thin batch job flow correctly

## [2026-04-06] rebuild | Reorganized wiki into agent-ready knowledge system

- rebuilt the wiki into root pages, section hubs, core briefings, research-memory pages, artifact catalogs, and a maintenance section
- added `agent-start-here.md`, `current-state.md`, and `glossary.md` to shorten the path for new agents
- expanded the wiki beyond canonical code docs to include experiments, superseded approaches, local weights, dataset lineages, GT packs, and benchmark decision evidence
- updated the maintenance contract so future refreshes track repo truth, local artifacts, and section-level navigation consistently

## [2026-04-06] provenance | Synced wiki to manifest weight-tracking update

- updated the output-contract docs to note that `run_manifest.json` now records `ball_tracking.weights_path`, `ball_tracking.model_name`, and `ball_tracking.config_path`
- clarified in the weights catalog that older integrated manifests may still need checkpoint inference, while new ones should be explicit
- annotated the current-state page so agents do not over-trust the older `output/smoke_test_10pt/` manifest for exact ball checkpoint provenance

## [2026-04-06] candidate-weight | Added local phase2d candidate weight to wiki

- updated the weights catalog to include the local-only `phase2d_anchor_pair_tinyfar_v1` zip bundle and extracted checkpoint in `Downloads`
- clarified that the artifact exists locally as a real candidate checkpoint lineage, even though it was not promoted into the canonical frozen default
- synced the ball-tracker research page so agents can distinguish between “artifact exists” and “artifact became the default”

## [2026-04-06] candidate-weight-move | Installed phase2d candidate checkpoint into artifact tree

- copied `checkpoint_best_total.pth` from `Downloads` into `data/finetune/cam1_open_ground_v1/trained_artifacts/phase2d_anchor_pair_tinyfar_v1_run1/checkpoint_best_total.pth`
- updated the paired benchmark candidate run artifacts so their `ball_model_weights` provenance points at the tracked artifact path instead of `Downloads`
- refreshed the wiki so the phase2d candidate is documented as a preserved raw training artifact, not a loose local download

## [2026-04-06] living-audit | Added audit layer and root-vault Obsidian workflow

- added `wiki/audit/` with a decision register, append-only product and infra change logs, ADR pages, and a daily capture inbox
- added `wiki/templates/` plus repo-root `.obsidian/` settings so the repo root is now the official Obsidian vault with templates and daily notes wired to the audit workflow
- added a repo-local verification command and supporting maintenance docs so major changes can be checked for required wiki and audit updates

## [2026-04-06] auto-draft | Added safe auto-draft workflow for major changes

- added a major-change draft generator that writes review-gated notes under `wiki/audit/drafts/` instead of editing the authoritative changelogs or ADRs directly
- added local git-hook installation for `post-commit`, `post-merge`, and `pre-push` so major changes can auto-generate draft notes and be checked before push
- updated the maintenance docs to distinguish between auto-generated drafts and authoritative audit records

## Read Next

- [[wiki/maintenance/wiki-maintainer-schema]]
- [[wiki/maintenance/wiki-update-playbook]]
