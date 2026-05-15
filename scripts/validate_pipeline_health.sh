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

section "3) Run fast pytest health gate"
./.vision/bin/python -m pytest -q \
  product_pipeline/tests/test_launch_local.py \
  product_pipeline/tests/test_e2e_smoke.py

echo "OK: Fast pytest health gate passed."

section "4) Run canonical launcher dry-run"
./scripts/run_skillytics.sh --dry-run

echo "OK: Canonical launcher dry-run passed."

section "SUCCESS"
echo "All pipeline health checks passed."
