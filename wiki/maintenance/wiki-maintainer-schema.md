---
title: Wiki Maintainer Schema
page_type: schema
status: canonical
updated: 2026-04-06
summary: Canonical schema, audit taxonomy, and guardrails for maintaining the Skillytics wiki as a living operating record.
source_paths:
  - README.md
  - product_pipeline/README.md
  - product_pipeline/PRODUCT_DECISIONS.md
source_urls:
  - https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f
  - https://github.com/agenticnotetaking/arscontexta
  - https://github.com/kevinrgu/autoagent
---

# Wiki Maintainer Schema

## Core Principle

The repo is the raw source of truth. The wiki is the synthesized navigation and reasoning layer. When the two disagree, code, tests, and current artifacts win.

The official Obsidian vault is the repo root. `wiki/` contains the knowledge and audit layer, and `.obsidian/` at the repo root configures the working surface.

## Page Taxonomy

- `moc`: map-of-content or hub page
- `overview`: high-level system or state briefing
- `architecture`: final design choice and rationale
- `workflow`: stepwise operational flow or contract
- `research`: experiment memory and decision trail
- `catalog`: inventory of real local or repo artifacts
- `schema`: rules about the wiki itself
- `log`: append-only maintenance history
- `glossary`: short definition page
- `decision`: durable ADR or other formal decision record
- `template`: template library page or template-system documentation

## Status Taxonomy

- `canonical`
- `frozen`
- `experimental`
- `candidate`
- `rejected`
- `legacy`
- `adjacent`
- `local-only`
- `mixed`

Use the narrowest honest label. If a page spans several kinds of truth, use `mixed`.

## Required Frontmatter

Every page must include:

```yaml
---
title: Human Title
page_type: moc | overview | architecture | workflow | research | catalog | schema | log | glossary | decision | template
status: canonical | frozen | experimental | candidate | rejected | legacy | adjacent | local-only | mixed
updated: YYYY-MM-DD
summary: One-sentence page summary
source_paths:
  - repo/relative/path
artifact_paths:
  - optional/local/path
source_urls:
  - optional/url
aliases:
  - optional alias
---
```

Decision pages under `wiki/audit/decisions/` must also include:

```yaml
decision_id: ADR-0001
decision_date: YYYY-MM-DD
decision_type: product | infra | model | benchmark | process
decision_status: accepted | superseded | rejected | draft
supersedes:
superseded_by:
related_pages:
```

Template snippet files under `wiki/templates/` are exempt from the normal page contract because they are inserted into other notes. `wiki/templates/index.md` remains the authoritative page about them.

## Writing Rules

- write for agents and humans, not just for people who already know the repo
- explicitly distinguish current truth from historical context
- explain why an approach won or lost, not only what files exist
- use internal wikilinks for wiki pages
- use markdown links for repo files and local artifact references
- every page should end with `Read Next`
- keep `wiki/maintenance/log.md` limited to wiki-maintenance events
- record durable product, infra, model, benchmark, and process changes in `wiki/audit/`

## Audit Records

- `wiki/audit/decision-register.md` is the master decision index
- `wiki/audit/product-change-log.md` is the append-only product, pipeline, calibration, model, and benchmark log
- `wiki/audit/infra-change-log.md` is the append-only backend, queue, worker, storage, and operations log
- `wiki/audit/daily/` is capture-only and must be distilled before it becomes authoritative
- `wiki/audit/drafts/` is auto-generated and review-gated; it must not be treated as authoritative

## Changelog Entry Format

Each changelog entry must contain:

- a dated `## [YYYY-MM-DD] ...` heading
- `- change_type:`
- `- summary:`
- `- affected_areas:`
- `- decision_refs:` with links or `none`
- `- evidence:` with real links to code, docs, or artifacts

## Scope Guardrails

- do not promote stitching back to canonical unless a new product decision says so
- do not present candidate detector work as active just because its artifacts exist locally
- do not flatten local artifact trees into stable interfaces
- do not let notebook-era workflows outrank current scripts, tests, or runbooks
- do not treat daily capture notes as authoritative records
- do not treat auto-generated drafts as authoritative records
- do not mix wiki-maintenance housekeeping into the product or infra changelogs

## Truth Hierarchy

When claims conflict, prefer this order:

1. current code and tests
2. current product docs and locked decisions
3. current local artifact evidence
4. older docs and notebooks
5. wiki summaries

## Read Next

- [[wiki/audit/index|Audit And Traceability]]
- [[wiki/maintenance/change-classification]]
- [[wiki/maintenance/wiki-update-playbook]]
- [[wiki/maintenance/log]]
