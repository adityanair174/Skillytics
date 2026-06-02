Project: skillytics

Purpose
- Football analytics pipeline for amateur 5/6/7-a-side games.
- Current mission: reliable pilot quality (not pro-grade perfection).

Agent Context Priority
When operating in this repo, read context in this order:
1. `AGENTS.md` - primary repo instructions.
2. `HERMES.md` - Hermes-specific repo instructions, if present.
3. `AGENT_CONTEXT.md` - current project state and active priorities, if present.
4. `docs/agent-playbooks/*.md` - detailed playbooks and runbooks.
5. `README.md` - general repo overview.
6. Target source files and nearby tests.

Global Hermes SOUL files define role behavior only. Project-specific truth lives in this repo.

Pipeline
- capture -> sync -> undistort -> stitch/align -> detect -> track -> calibrate -> project to minimap -> smooth -> metrics -> output

Tech Stack
- Language(s): Python, Bash
- Core libs/tools: OpenCV, YOLOX, RF-DETR experiments, ByteTrack/OC-SORT
- Hardware context: Raspberry Pi 5, IMX708/Arducam cameras
- Package manager: pip + project venv
- Test runner: pytest
- Deployment target: local/offline pipeline processing

Repository Conventions
- Branch naming: feature/<name>, fix/<name>, chore/<name>
- Commit style: feat:, fix:, docs:, refactor:, chore:
- Keep changes minimal and focused.

How to Run
- Install:
  - python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
- Canonical run:
  - ./scripts/run_skillytics.sh
- Dry-run launch resolution:
  - ./scripts/run_skillytics.sh --dry-run
- Direct pipeline run:
  - python -m product_pipeline.run_game --left-video <left.mp4> --right-video <right.mp4> --calibration-points <points.yaml> --field-spec <field.yaml> --output-dir <outdir>
- Test:
  - pytest -q
- Lint/Format:
  - ruff check . && ruff format .

Definition of Done
- Tests pass locally.
- Lint/format clean.
- Behavior/documentation updated together.
- No secrets committed.
- Run artifacts include enough evidence to reproduce decisions.

Agent Working Rules
- Do not delete data, videos, annotations, weights, or prior outputs.
- Do not rewrite stable scripts without explicit approval.
- Prefer additive debug scripts and isolated experiment output dirs.
- Always document exactly what was run and what changed.
- For CV outputs, include visual debug artifacts whenever possible.

Current Priorities
1. Stabilize camera calibration + minimap projection.
2. Improve player tracking reliability.
3. Improve ball tracking continuity.
4. Improve heatmap/distance/speed usefulness.
5. Keep runtime practical for post-match delivery.

Priority Areas
- product_pipeline/
- product_pipeline/calibration/
- product_pipeline/scripts/
- scripts/
- docs/agent-playbooks/

Avoid
- Editing/removing generated output unless explicitly asked.
- Mixing unlike-for-like baselines in A/B conclusions.

References
- Soul: ./docs/agent-playbooks/profile-soul-migration-notes.md
- Project context: ./AGENT_CONTEXT.md
- CV experiment playbook: ./docs/agent-playbooks/cv-experiment-runbook.md
- Projection debug playbook: ./docs/agent-playbooks/minimap-projection-debug.md
- Repo mapping playbook: ./docs/agent-playbooks/repo-mapping.md

Notes
- Treat calibration-space mismatch as a first-class failure mode.
- Require both metrics and visual overlays for projection decisions.

## Token Efficiency

For Hermes-driven work, prefer the token-efficient workflow in:

- skills/TOKEN_EFFICIENT_HERMES.skill.md

For Activity Tracker tasks, agents should read:

1. AGENTS.md
2. docs/activity-tracker/CONTEXT.md
3. Only the specific files needed for the task

Avoid scanning unrelated CV, pipeline, output, data, notebook, or evidence folders unless explicitly required.

## Token Efficiency

For Hermes-driven work, prefer the token-efficient workflow in:

- skills/TOKEN_EFFICIENT_HERMES.skill.md

For Activity Tracker tasks, agents should read:

1. AGENTS.md
2. docs/activity-tracker/CONTEXT.md
3. Only the specific files needed for the task

Avoid scanning unrelated CV, pipeline, output, data, notebook, or evidence folders unless explicitly required.
