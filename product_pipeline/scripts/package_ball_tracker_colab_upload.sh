#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_ZIP="${1:-${HOME}/Desktop/skillytics_repo.zip}"

cd "${REPO_ROOT}"

required_paths=(
  "requirements.txt"
  "product_pipeline/src/product_pipeline/ball_track_manager_v2.py"
  "product_pipeline/src/product_pipeline/build_ball_track_v2_hard_negative_contact_sheet.py"
  "product_pipeline/src/product_pipeline/gate_ball_track_v2_candidate.py"
  "product_pipeline/src/product_pipeline/mine_ball_track_v2_hard_negatives.py"
  "product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.strict_no_ball.json"
  "product_pipeline/scripts/evaluate_ball_track_v2_paired_benchmark_candidate.sh"
  "product_pipeline/scripts/run_ball_track_v2_paired_benchmark_v2.sh"
  "notebooks/paired_benchmark_v2_phase2g_4x8_json_colab.ipynb"
)

for path in "${required_paths[@]}"; do
  if [[ ! -e "${path}" ]]; then
    echo "MISSING required path: ${path}" >&2
    exit 1
  fi
done

mkdir -p "$(dirname "${OUT_ZIP}")"
rm -f "${OUT_ZIP}"

zip -r "${OUT_ZIP}" \
  requirements.txt \
  product_pipeline \
  notebooks \
  -x "*/__pycache__/*" "*.pyc" "*.DS_Store" >/dev/null

for path in "${required_paths[@]}"; do
  if ! unzip -l "${OUT_ZIP}" "${path}" >/dev/null; then
    echo "ZIP MISSING required path: ${path}" >&2
    exit 1
  fi
done

echo "Packaged Colab repo zip: ${OUT_ZIP}"
echo "Verified required strict no-ball, promotion-gate, hard-negative, and notebook files."
