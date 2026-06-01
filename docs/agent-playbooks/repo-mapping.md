# Skillytics repo mapping playbook

When to use
- Starting a new task in Skillytics
- Returning after context loss
- Updating PROJECT_MAP.md or architecture notes

Workflow
1. Read canonical docs in order:
   - AGENT_CONTEXT.md
   - README.md
   - product_pipeline/README.md
2. Identify canonical runtime surfaces vs legacy surfaces
3. Locate launch scripts, run engine, calibration/debug tools, output contracts
4. Record boundaries and risks in PROJECT_MAP.md (without editing production code)

Key files to inspect
- scripts/run_skillytics.sh
- product_pipeline/src/product_pipeline/launch_local.py
- product_pipeline/src/product_pipeline/run_game.py
- product_pipeline/configs/launch.default.yaml
- product_pipeline/configs/pipeline.default.yaml
- product_pipeline/calibration/README.md

Output expectations
- Updated PROJECT_MAP.md with:
  - current pipeline flow
  - key modules and scripts
  - I/O artifact contracts
  - known risks and next tasks

Guardrails
- Do not treat legacy folders as canonical runtime by default
- Distinguish output/ (canonical) vs data_output/ (research evidence)
- Mapping pass should not mutate production code
