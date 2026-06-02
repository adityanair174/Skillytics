# Token Efficient Hermes Workflow Skill

## Purpose

Use this skill whenever working with Hermes inside the Skillytics repo to reduce unnecessary token usage.

## Default Read Order

Read only what is necessary.

For Activity Tracker tasks, default to:
1. AGENTS.md
2. docs/activity-tracker/CONTEXT.md
3. The specific target file or folder needed for the task

Do not read all project docs unless the task explicitly requires it.

## Avoid By Default

Do not scan or read these folders unless explicitly required:
- product_pipeline
- multi-cam-tracker
- metric_conversion
- output
- data_output
- evidence
- notebooks
- brain
- data

## Output Rules

Keep terminal output concise.

Do not paste full file contents back to the user.

Prefer:
- short summaries
- changed file list
- exact next step
- risks/blockers only

Target output length:
- under 600 words for normal tasks
- under 1000 words for planning tasks

## Artifact Rule

Important summaries, plans, and decisions should be written into files instead of only printed in terminal.

For Activity Tracker, use:
- docs/activity-tracker/decision-log.md
- docs/activity-tracker/agent-backlog.md
- docs/activity-tracker/milestone-1-implementation-brief.md
- docs/activity-tracker/agent-notes/

## Task Discipline

One Hermes task should have:
- one objective
- clear files in scope
- clear files/folders out of scope
- explicit non-goals
- exact acceptance criteria

Avoid broad prompts like:
"Build the whole app."

Prefer:
"Create the milestone 1 implementation brief. Do not write app code."

## Before Editing

Before editing, inspect only:
- current branch
- relevant context file
- directly related target files

Do not perform whole-repo exploration unless the task is architecture/debugging related.

## End Summary Format

End with:
1. What changed
2. Files changed
3. Validation/inspection performed
4. Risks or blockers
5. Next recommended task
