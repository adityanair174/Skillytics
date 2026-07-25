#!/usr/bin/env bash
set -euo pipefail

section() {
  echo
  echo "============================================================"
  echo "$1"
  echo "============================================================"
}

section "Skillytics Pipeline Health Gate"

section "1) Verify running from Skillytics repo root"
if [[ ! -f "REPO_HEALTH_REPORT.md" ]] || [[ ! -d "product_pipeline" ]] || [[ ! -f "scripts/run_skillytics.sh" ]]; then
  echo "ERROR: This script must be run from the Skillytics repo root."
  echo "Expected to find: REPO_HEALTH_REPORT.md, product_pipeline/, scripts/run_skillytics.sh"
  exit 1
fi
echo "OK: Repo root structure detected."

section "2) Verify Python virtual environment interpreter exists"
if [[ ! -x "./.vision/bin/python" ]]; then
  echo "ERROR: Missing executable Python interpreter at ./.vision/bin/python"
  exit 1
fi
echo "OK: Found ./.vision/bin/python"

section "3) Verify repository quality tooling"
if [[ ! -x "./.vision/bin/ruff" ]]; then
  echo "ERROR: Missing Ruff at ./.vision/bin/ruff"
  echo "Install the development toolchain with:"
  echo "  ./.vision/bin/python -m pip install -r requirements-dev.txt"
  exit 1
fi
echo "OK: Found ./.vision/bin/ruff"

section "4) Run canonical lint and format gates"
./.vision/bin/ruff check .
./.vision/bin/ruff format --check .

echo "OK: Ruff lint and format gates passed."

section "5) Run complete product-pipeline tests"
PYTHONPATH=product_pipeline/src ./.vision/bin/python -m pytest -q product_pipeline/tests

echo "OK: Complete product-pipeline test suite passed."

section "6) Run canonical launcher dry-run"
./scripts/run_skillytics.sh --dry-run

echo "OK: Canonical launcher dry-run passed."

section "7) Verify patch whitespace"
git diff --check

echo "OK: Patch whitespace check passed."

section "SUCCESS"
echo "All pipeline health checks passed."
