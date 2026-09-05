#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"

export PYTHONPATH="${PRODUCT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

OUT_DIR="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/highres_ball_benchmark_v1"
PRESET="highres_finer_tiling_4x8"
SAMPLE_EVERY=10
FOCUS_SAMPLE_EVERY=2
FOCUS_PADDING=6
TOP_GAP_COUNT=4
EXPORT_FRAMES=1
OVERWRITE_EXPORTS=0

usage() {
  cat <<EOF
Bootstrap the highres_ball_benchmark_v1 GT labeling workspace and export still frames.

Usage:
  ./scripts/bootstrap_ball_track_v2_highres_gt_pack.sh [options]

Options:
  --out-dir PATH             Override GT workspace.
  --preset NAME              Tracker artifact suffix. Default: ${PRESET}
  --sample-every N           Sparse sample stride in frames. Default: ${SAMPLE_EVERY}
  --focus-sample-every N     Focus-window stride in frames. Default: ${FOCUS_SAMPLE_EVERY}
  --focus-padding N          Focus-window padding in frames. Default: ${FOCUS_PADDING}
  --top-gap-count N          Number of no-ball gaps to seed. Default: ${TOP_GAP_COUNT}
  --no-export-frames         Do not export labeling stills.
  --overwrite-exports        Rebuild existing frame exports.
  --help                     Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --preset)
      PRESET="$2"
      shift 2
      ;;
    --sample-every)
      SAMPLE_EVERY="$2"
      shift 2
      ;;
    --focus-sample-every)
      FOCUS_SAMPLE_EVERY="$2"
      shift 2
      ;;
    --focus-padding)
      FOCUS_PADDING="$2"
      shift 2
      ;;
    --top-gap-count)
      TOP_GAP_COUNT="$2"
      shift 2
      ;;
    --no-export-frames)
      EXPORT_FRAMES=0
      shift
      ;;
    --overwrite-exports)
      OVERWRITE_EXPORTS=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_EXEC="${PYTHON_BIN}"
elif [[ -x "${WORKSPACE_ROOT}/.vision/bin/python" ]]; then
  PYTHON_EXEC="${WORKSPACE_ROOT}/.vision/bin/python"
else
  PYTHON_EXEC="python3"
fi

"${PYTHON_EXEC}" -m product_pipeline.research.bootstrap_ball_track_v2_gt_pack \
  --benchmark-set highres_ball_benchmark_v1 \
  --preset "${PRESET}" \
  --out-dir "${OUT_DIR}" \
  --sample-every "${SAMPLE_EVERY}" \
  --focus-sample-every "${FOCUS_SAMPLE_EVERY}" \
  --focus-padding "${FOCUS_PADDING}" \
  --top-gap-count "${TOP_GAP_COUNT}"

if [[ ${EXPORT_FRAMES} -eq 1 ]]; then
  export_args=()
  if [[ ${OVERWRITE_EXPORTS} -eq 1 ]]; then
    export_args+=(--overwrite)
  fi
  "${PYTHON_EXEC}" -m product_pipeline.research.export_ball_track_v2_gt_frames \
    --manifest-json "${OUT_DIR}/manifest.json" \
    --out-dir "${OUT_DIR}/frame_exports" \
    "${export_args[@]}"
fi

echo
echo "High-res GT workspace:"
echo "${OUT_DIR}"
echo
echo "Next: label the JSON files under ${OUT_DIR}/gt_labels, then run:"
echo "PYTHONPATH=src ${PYTHON_EXEC} -m product_pipeline.research.evaluate_ball_track_v2_gt_pack --manifest-json ${OUT_DIR}/manifest.json"
