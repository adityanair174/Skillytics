#!/usr/bin/env bash
# Compare baseline 4x8 tiling vs continuity-confirm-gate on the anchor pair.
#
# Usage:
#   product_pipeline/scripts/run_continuity_confirm_gate_smoke.sh \
#     --weights /abs/path/checkpoint_best_total.pth
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEIGHTS=""
NO_ANNOTATED_VIDEO=0
START_FRAME=""
MAX_FRAMES=""

usage() {
  cat <<EOF
Run anchor-pair smoke A/B: baseline 4x8 vs continuity confirm gate.

Options:
  --weights PATH   Detector checkpoint (required)
  --no-annotated-video
  --start-frame N
  --max-frames N
  --help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --weights) WEIGHTS="$2"; shift 2 ;;
    --no-annotated-video) NO_ANNOTATED_VIDEO=1; shift ;;
    --start-frame) START_FRAME="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown: $1" >&2; usage; exit 1 ;;
  esac
done

[[ -n "${WEIGHTS}" ]] || { echo "--weights required" >&2; exit 1; }

BASELINE_RUN_ID="continuity_ab_baseline_4x8_2026_06_29"
GATE_RUN_ID="continuity_ab_confirm_gate_4x8_2026_06_29"
BASELINE_CONFIG="${SCRIPT_DIR}/../configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.json"
GATE_CONFIG="${SCRIPT_DIR}/../configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.continuity_confirm_gate.json"
PRESET="finer_tiling_4x8"

echo "== Baseline 4x8 =="
extra_args=()
if [[ ${NO_ANNOTATED_VIDEO} -eq 1 ]]; then
  extra_args+=(--no-annotated-video)
fi
if [[ -n "${START_FRAME}" ]]; then
  extra_args+=(--start-frame "${START_FRAME}")
fi
if [[ -n "${MAX_FRAMES}" ]]; then
  extra_args+=(--max-frames "${MAX_FRAMES}")
fi

"${SCRIPT_DIR}/run_paired_benchmark_v2_smoke.sh" \
  --weights "${WEIGHTS}" \
  --run-id "${BASELINE_RUN_ID}" \
  --config-json "${BASELINE_CONFIG}" \
  --preset "${PRESET}" \
  "${extra_args[@]}"

echo
echo "== Continuity confirm gate =="
"${SCRIPT_DIR}/run_paired_benchmark_v2_smoke.sh" \
  --weights "${WEIGHTS}" \
  --run-id "${GATE_RUN_ID}" \
  --config-json "${GATE_CONFIG}" \
  --preset "${PRESET}" \
  "${extra_args[@]}"

PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"
if [[ -x "${WORKSPACE_ROOT}/.vision/bin/python" ]]; then
  PYTHON_EXEC="${WORKSPACE_ROOT}/.vision/bin/python"
else
  PYTHON_EXEC="python3"
fi
export PYTHONPATH="${PRODUCT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

BASELINE_SUMMARY="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/paired_benchmark_v2_${BASELINE_RUN_ID}_eval/gt_pack_summary.json"
GATE_SUMMARY="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/paired_benchmark_v2_${GATE_RUN_ID}_eval/gt_pack_summary.json"

"${PYTHON_EXEC}" - <<'PY' "${BASELINE_SUMMARY}" "${GATE_SUMMARY}"
import json
import sys
from pathlib import Path

def load(path: Path):
    payload = json.loads(path.read_text())
    micro = payload.get("micro_metrics", {})
    return {
        "mean_recall": payload.get("visible_recall_stats", {}).get("mean"),
        "micro_recall": micro.get("visible_recall"),
        "oof_fp": micro.get("out_of_frame_false_positive_frames"),
        "occ_fp": micro.get("occluded_false_positive_frames"),
        "oof_rate": micro.get("out_of_frame_false_positive_rate"),
    }

baseline = load(Path(sys.argv[1]))
gate = load(Path(sys.argv[2]))
print("== Anchor-pair smoke A/B ==")
print("metric                 baseline    continuity_gate    delta")
for key in baseline:
    b = baseline[key]
    g = gate[key]
    if isinstance(b, float):
        print(f"{key:22s} {b:10.3f} {g:14.3f} {g-b:10.3f}")
    else:
        print(f"{key:22s} {str(b):>10s} {str(g):>14s}")
PY

echo
echo "Baseline summary: ${BASELINE_SUMMARY}"
echo "Gate summary    : ${GATE_SUMMARY}"
