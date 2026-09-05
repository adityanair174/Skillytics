#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"

export PYTHONPATH="${PRODUCT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

WEIGHTS=""
RUN_ID=""
PRESET="hybrid_moderate"
CONFIG_JSON="${PRODUCT_ROOT}/configs/ball_track_v2.hybrid_moderate.json"
BASELINE_SUMMARY="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/paired_benchmark_v2/gt_pack_summary.json"
BASELINE_MANIFEST="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/paired_benchmark_v2/manifest.json"
RUN_ROOT=""
GT_WORKSPACE=""
SKIP_BENCHMARK=0
NO_ANNOTATED_VIDEO=0

usage() {
  cat <<EOF
Run the paired benchmark v2 with candidate detector weights, reuse the existing GT labels, evaluate, and compare
against the frozen baseline summary.

Usage:
  ./scripts/evaluate_ball_track_v2_paired_benchmark_candidate.sh --weights /abs/path/checkpoint.pth --run-id candidate_name [options]

Options:
  --weights PATH         Candidate detector checkpoint to evaluate.
  --run-id ID            Output suffix, e.g. anchor_phase2d_v1.
  --preset NAME          Output preset suffix. Default: ${PRESET}
  --config-json PATH     BallTrackConfig JSON passed to the benchmark runner. Default: ${CONFIG_JSON}
  --baseline-summary PATH
                         Baseline gt_pack_summary.json. Default: ${BASELINE_SUMMARY}
  --baseline-manifest PATH
                         Baseline manifest.json with GT labels. Default: ${BASELINE_MANIFEST}
  --run-root PATH        Override candidate run root.
  --gt-workspace PATH    Override candidate GT workspace.
  --skip-benchmark       Reuse existing candidate run root instead of re-running the tracker benchmark.
  --no-annotated-video   Skip annotated MP4 output during benchmark inference.
  --help                 Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --weights)
      WEIGHTS="$2"
      shift 2
      ;;
    --run-id)
      RUN_ID="$2"
      shift 2
      ;;
    --preset)
      PRESET="$2"
      shift 2
      ;;
    --config-json)
      CONFIG_JSON="$2"
      shift 2
      ;;
    --baseline-summary)
      BASELINE_SUMMARY="$2"
      shift 2
      ;;
    --baseline-manifest)
      BASELINE_MANIFEST="$2"
      shift 2
      ;;
    --run-root)
      RUN_ROOT="$2"
      shift 2
      ;;
    --gt-workspace)
      GT_WORKSPACE="$2"
      shift 2
      ;;
    --skip-benchmark)
      SKIP_BENCHMARK=1
      shift
      ;;
    --no-annotated-video)
      NO_ANNOTATED_VIDEO=1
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

if [[ -z "${RUN_ID}" ]]; then
  echo "--run-id is required" >&2
  usage
  exit 1
fi

if [[ -z "${RUN_ROOT}" ]]; then
  RUN_ROOT="${WORKSPACE_ROOT}/data_output/ball_track_v2_runs/paired_benchmark_v2_${RUN_ID}"
fi
if [[ -z "${GT_WORKSPACE}" ]]; then
  GT_WORKSPACE="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/paired_benchmark_v2_${RUN_ID}"
fi

if [[ -z "${WEIGHTS}" && ${SKIP_BENCHMARK} -ne 1 ]]; then
  echo "--weights is required unless --skip-benchmark is used" >&2
  usage
  exit 1
fi

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_EXEC="${PYTHON_BIN}"
elif [[ -x "${WORKSPACE_ROOT}/.vision/bin/python" ]]; then
  PYTHON_EXEC="${WORKSPACE_ROOT}/.vision/bin/python"
else
  PYTHON_EXEC="python3"
fi

if [[ ${SKIP_BENCHMARK} -ne 1 ]]; then
  benchmark_args=()
  if [[ ${NO_ANNOTATED_VIDEO} -eq 1 ]]; then
    benchmark_args+=(--no-annotated-video)
  fi

  bash "${SCRIPT_DIR}/run_ball_track_v2_paired_benchmark_v2.sh" \
    --weights "${WEIGHTS}" \
    --output-root "${RUN_ROOT}" \
    --config-json "${CONFIG_JSON}" \
    --run-tag "${PRESET}" \
    --no-skip-existing \
    "${benchmark_args[@]}"
fi

"${PYTHON_EXEC}" -m product_pipeline.research.reuse_ball_track_v2_gt_pack_labels \
  --source-manifest-json "${BASELINE_MANIFEST}" \
  --out-dir "${GT_WORKSPACE}" \
  --run-root "${RUN_ROOT}" \
  --preset "${PRESET}"

"${PYTHON_EXEC}" -m product_pipeline.research.evaluate_ball_track_v2_gt_pack \
  --manifest-json "${GT_WORKSPACE}/manifest.json"

"${PYTHON_EXEC}" -m product_pipeline.research.compare_ball_track_v2_gt_pack_summaries \
  --baseline-summary-json "${BASELINE_SUMMARY}" \
  --candidate-summary-json "${GT_WORKSPACE}/gt_pack_summary.json"

echo
echo "Candidate evaluation complete"
echo "Run root      : ${RUN_ROOT}"
echo "GT workspace  : ${GT_WORKSPACE}"
echo "GT summary    : ${GT_WORKSPACE}/gt_pack_summary.json"
