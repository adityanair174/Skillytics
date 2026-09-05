#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"

export PYTHONPATH="${PRODUCT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  exec "${PYTHON_BIN}" -m product_pipeline.research.sweep_ball_track_v2 "$@"
elif [[ -x "${WORKSPACE_ROOT}/.vision/bin/python" ]]; then
  exec "${WORKSPACE_ROOT}/.vision/bin/python" -m product_pipeline.research.sweep_ball_track_v2 "$@"
else
  exec python3 -m product_pipeline.research.sweep_ball_track_v2 "$@"
fi
