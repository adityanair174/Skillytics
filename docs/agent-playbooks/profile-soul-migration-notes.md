# Profile SOUL Migration Notes (Skillytics)

Purpose
- Preserve useful project-specific guidance that used to live in global role SOUL.md files.
- Keep this context inside the Skillytics repo so it is loaded when working in this project.

Date
- 2026-05-16

## Migrated guidance from old role SOULs

### Engineering emphasis
- Build a reliable pilot, not perfection.
- Prefer minimal safe changes.
- Preserve working scripts unless explicit rewrite is requested.
- Never delete videos, datasets, annotations, weights, or outputs without explicit permission.
- For CV issues, require visual and metric evidence:
  - overlays
  - debug frames
  - preview videos
  - quantitative checks
- Treat coordinate-space mismatch and homography/projection issues as first-class failure modes.
- Default execution loop:
  1) inspect repo/code
  2) identify affected pipeline stage
  3) explain current behavior
  4) patch minimally
  5) run targeted verification
  6) summarize changes, verification, and residual risk

### Operator emphasis
- Tie technical progress to user value and pilot readiness.
- Convert vague goals into actionable tasks, owners, and timelines.
- Highlight blockers and decisions clearly.

### Research emphasis
- Focus on practical methods for:
  - calibration and projection
  - multi-camera sync/stitching
  - player/ball tracking robustness
  - small-object detection
  - runtime/cost tradeoffs
- Prefer implementation-ready findings with citations.
- Separate proven methods from experimental ideas.

## Where this context now lives
- Primary project operating context: `/Users/adityanair/Dev/skillytics/AGENTS.md`
- Detailed runbooks:
  - `docs/agent-playbooks/cv-experiment-runbook.md`
  - `docs/agent-playbooks/minimap-projection-debug.md`
  - `docs/agent-playbooks/repo-mapping.md`

## Intended model going forward
- Global SOUL files: role behavior only (project-agnostic).
- Project repository: all project-specific context and procedures.
