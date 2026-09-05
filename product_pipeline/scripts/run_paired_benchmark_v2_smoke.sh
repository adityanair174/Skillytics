#!/usr/bin/env bash
# Fast smoke test: anchor pair only (~1h on MPS, ~25-40min on Colab T4 with 4x8).
#
# Usage:
#   ./scripts/run_paired_benchmark_v2_smoke.sh \
#     --weights /path/checkpoint_best_total.pth \
#     --run-id phase2g_finer_tiling_4x8_smoke \
#     --config-json configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.json \
#     --preset finer_tiling_4x8
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

WEIGHTS=""
RUN_ID="phase2g_finer_tiling_4x8_smoke"
CONFIG_JSON="${SCRIPT_DIR}/../configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.json"
PRESET="finer_tiling_4x8"
SKIP_BENCHMARK=0
NO_ANNOTATED_VIDEO=0
START_FRAME=""
MAX_FRAMES=""

usage() {
  cat <<EOF
Run paired_benchmark_v2 on the regression anchor pair only (cam0 + cam1).

Options:
  --weights PATH       Detector checkpoint (required unless --skip-benchmark)
  --run-id ID          Output suffix (default: ${RUN_ID})
  --config-json PATH   BallTrackConfig JSON
  --preset NAME        Run tag / output suffix (default: ${PRESET})
  --skip-benchmark     Only evaluate GT if tracker outputs already exist
  --no-annotated-video Skip annotated MP4 output.
  --start-frame N      Start processing at source frame N.
  --max-frames N       Process at most N frames.
  --help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --weights) WEIGHTS="$2"; shift 2 ;;
    --run-id) RUN_ID="$2"; shift 2 ;;
    --config-json) CONFIG_JSON="$2"; shift 2 ;;
    --preset) PRESET="$2"; shift 2 ;;
    --skip-benchmark) SKIP_BENCHMARK=1; shift ;;
    --no-annotated-video) NO_ANNOTATED_VIDEO=1; shift ;;
    --start-frame) START_FRAME="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ ${SKIP_BENCHMARK} -eq 0 ]]; then
  [[ -n "${WEIGHTS}" ]] || { echo "--weights required" >&2; exit 1; }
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
  "${SCRIPT_DIR}/run_paired_benchmark_v2_candidate_tiling.sh" \
    --weights "${WEIGHTS}" \
    --run-id "${RUN_ID}" \
    --config-json "${CONFIG_JSON}" \
    --preset "${PRESET}" \
    --clip-id anchor_jan19_cam0 \
    --clip-id anchor_jan19_cam1 \
    "${extra_args[@]}"
fi

PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"
if [[ -x "${WORKSPACE_ROOT}/.vision/bin/python" ]]; then
  PYTHON_EXEC="${WORKSPACE_ROOT}/.vision/bin/python"
else
  PYTHON_EXEC="python3"
fi
export PYTHONPATH="${PRODUCT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

RUN_ROOT="${WORKSPACE_ROOT}/data_output/ball_track_v2_runs/paired_benchmark_v2_${RUN_ID}"
GT_WORKSPACE="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/paired_benchmark_v2_${RUN_ID}_eval"
BASELINE_MANIFEST="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/paired_benchmark_v2/manifest.json"
BASELINE_SUMMARY="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/paired_benchmark_v2/gt_pack_summary.json"
GT_LABELS="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/paired_benchmark_v2/gt_labels"

mkdir -p "${GT_WORKSPACE}"
"${PYTHON_EXEC}" -m product_pipeline.research.reuse_ball_track_v2_gt_pack_labels \
  --source-manifest-json "${BASELINE_MANIFEST}" \
  --out-dir "${GT_WORKSPACE}" \
  --run-root "${RUN_ROOT}" \
  --preset "${PRESET}"

"${PYTHON_EXEC}" - <<'PY' "${GT_WORKSPACE}/manifest.json" "${GT_LABELS}"
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
gt_labels = Path(sys.argv[2])
anchor = {"anchor_jan19_cam0", "anchor_jan19_cam1"}
manifest = json.loads(manifest_path.read_text())
manifest["clips"] = [c for c in manifest["clips"] if c["clip_id"] in anchor]
for clip in manifest["clips"]:
    clip["gt_json"] = str(gt_labels / f"{clip['clip_id']}.gt.json")
manifest_path.write_text(json.dumps(manifest, indent=2))
print("eval clips:", [c["clip_id"] for c in manifest["clips"]])
PY

"${PYTHON_EXEC}" -m product_pipeline.research.evaluate_ball_track_v2_gt_pack \
  --manifest-json "${GT_WORKSPACE}/manifest.json"

COMPARE_JSON="${GT_WORKSPACE}/gt_pack_summary.compare_vs_baseline.json"
"${PYTHON_EXEC}" -m product_pipeline.research.compare_ball_track_v2_gt_pack_summaries \
  --baseline-summary-json "${BASELINE_SUMMARY}" \
  --candidate-summary-json "${GT_WORKSPACE}/gt_pack_summary.json" \
  --out-json "${COMPARE_JSON}"

echo
echo "Smoke test complete"
echo "Run root : ${RUN_ROOT}"
echo "GT eval  : ${GT_WORKSPACE}/gt_pack_summary.json"
echo "Compare  : ${COMPARE_JSON}"
