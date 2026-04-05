---
title: Wiki Maintainer Schema
page_type: schema
status: canonical
updated: 2026-04-05
source_paths:
  - README.md
  - product_pipeline/README.md
  - product_pipeline/PRODUCT_DECISIONS.md
source_urls:
  - https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f
---

# Wiki Maintainer Schema

This page defines how Skillytics should maintain its wiki over time. The wiki is meant to stay close to the repo, reflect actual implementation state, and make the canonical product path easier to understand than the raw codebase alone.

## Core Rules

- Treat repo files outside `wiki/` as raw sources. Read them; do not treat wiki summaries as higher authority than code or tests.
- Treat `product_pipeline/` as the canonical system of record unless a newer written decision says otherwise.
- Preserve the distinction between `canonical`, `adjacent`, and `legacy` areas. Do not flatten them into one narrative.
- Prefer concept + workflow pages over file-by-file inventories.
- Keep existing READMEs and source docs intact; the wiki synthesizes them rather than replacing them.

## Required Frontmatter

Every page should include:

```yaml
---
title: Human Title
 page_type: index | overview | map | workflow | contract | operations | legacy | schema | log
status: canonical | adjacent | legacy | mixed
updated: YYYY-MM-DD
source_paths:
  - repo/relative/path.md
---
```

Optional additions:

- `source_urls` for outside references.
- `aliases` only when Obsidian navigation benefits from them.

## Linking Rules

- Use Obsidian wikilinks for pages inside `wiki/`.
- Use normal markdown links for source files elsewhere in the repo, usually with relative paths.
- Link back to the actual code, tests, scripts, or docs that support a claim.
- When a page covers a non-canonical area, link to the canonical replacement if one exists.

## Page Structure Defaults

Canonical subsystem pages should usually contain:

1. What it is
2. Why it exists
3. Main entrypoints
4. Inputs
5. Outputs
6. Important constraints
7. Source anchors

Overview or map pages can be looser, but they should still explain scope, status, and where to go next.

## Update Workflow

When the repo changes in a meaningful way:

1. Read [[index]] first, then the relevant wiki pages.
2. Re-read the underlying source files, tests, and docs that own the behavior.
3. Update the affected wiki pages, keeping canonical vs legacy labels accurate.
4. Update [[index]] if a page is added, renamed, or materially repurposed.
5. Append a dated entry to [[log]] describing the maintenance pass.

## Maintenance Operations

### Ingest

- Read one source cluster at a time: docs, code, tests, scripts, configs.
- Extract what changed in behavior, scope, interfaces, or recommended workflow.
- Update the smallest set of wiki pages that fully captures that change.

### Query

- Start with [[index]].
- Read the relevant workflow or contract page before drilling into raw code.
- Cite back to source files when giving an operational answer.

### Lint

Periodically check for:

- stale defaults that disagree with `product_pipeline/PRODUCT_DECISIONS.md`
- pages that describe a folder as canonical when the repo no longer does
- orphan pages that are not linked from [[index]]
- output lists or command examples that drift from tests or scripts
- unresolved ambiguity between the main two-camera product path and the ball-tracker evaluation path

## Scope Guardrails

- Do not promote stitching, real-time streaming, or older tracker experiments to canonical status unless the product docs explicitly reopen them.
- Do not over-document local data artifacts as if they were stable interfaces.
- Do not assume notebooks or archived runs are current just because they exist.
- Use tests in `product_pipeline/tests/` as part of the living spec when behavior is unclear.
