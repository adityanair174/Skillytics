#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"

export PYTHONPATH="${PRODUCT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

FOOTY_VIDEOS_ADI_ROOT="${FOOTY_VIDEOS_ADI_ROOT:-${HOME}/Desktop/Footy-videos-Adi}"
BALL_TRAINING_ROOT_DEFAULT="${WORKSPACE_ROOT}/data/finetune/cam1_open_ground_v1"
if [[ -d "${BALL_TRAINING_ROOT_DEFAULT}/review_sets" || -d "${BALL_TRAINING_ROOT_DEFAULT}/reviewed" ]]; then
  BALL_TRAINING_ROOT="${BALL_TRAINING_ROOT_DEFAULT}"
else
  BALL_TRAINING_ROOT="${FOOTY_VIDEOS_ADI_ROOT}/ball_training/cam1_open_ground_v1"
fi
BALL_TRAINING_ROOT="${SKILLYTICS_BALL_TRAINING_ROOT:-${BALL_TRAINING_ROOT}}"

PASS_ID="phase2d_anchor_pair_tinyfar_v1"
REVIEW_SET_DIR="${BALL_TRAINING_ROOT}/review_sets/${PASS_ID}"
REVIEWED_EXPORT_DIR="${BALL_TRAINING_ROOT}/reviewed/${PASS_ID}_triage_export"
CLEAN=0

usage() {
  cat <<EOF
Build the targeted Jan19 anchor hard-example mining pack and export positive/negative triage folders.

Usage:
  ./scripts/prepare_anchor_ball_hard_mining_pass.sh [options]

Options:
  --pass-id ID            Workspace suffix. Default: ${PASS_ID}
  --review-set-dir PATH   Override review-set output directory.
  --reviewed-export-dir PATH
                          Override reviewed export output directory.
  --clean                 Delete existing review-set and reviewed export dirs first.
  --help                  Show this help.

Default ball-training root:
  ${BALL_TRAINING_ROOT}
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pass-id)
      PASS_ID="$2"
      REVIEW_SET_DIR="${BALL_TRAINING_ROOT}/review_sets/${PASS_ID}"
      REVIEWED_EXPORT_DIR="${BALL_TRAINING_ROOT}/reviewed/${PASS_ID}_triage_export"
      shift 2
      ;;
    --review-set-dir)
      REVIEW_SET_DIR="$2"
      shift 2
      ;;
    --reviewed-export-dir)
      REVIEWED_EXPORT_DIR="$2"
      shift 2
      ;;
    --clean)
      CLEAN=1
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

if [[ ${CLEAN} -eq 1 ]]; then
  rm -rf "${REVIEW_SET_DIR}" "${REVIEWED_EXPORT_DIR}"
fi

"${PYTHON_EXEC}" -m product_pipeline.research.bootstrap_anchor_ball_hard_mining_pack \
  --out-dir "${REVIEW_SET_DIR}"

"${PYTHON_EXEC}" \
  "${WORKSPACE_ROOT}/pipelines/datasets/manual_review/export_reviewed_ball_frames.py" \
  --reviewed-coco "${REVIEW_SET_DIR}/triage.coco.json" \
  --images-root "${REVIEW_SET_DIR}" \
  --source-coco "${REVIEW_SET_DIR}/annotations_seed.coco.json" \
  --out-dir "${REVIEWED_EXPORT_DIR}" \
  --symlink

echo
echo "Anchor hard-example mining pack ready"
echo "Review set      : ${REVIEW_SET_DIR}"
echo "Reviewed export : ${REVIEWED_EXPORT_DIR}"
echo "Upload positives: ${REVIEWED_EXPORT_DIR}/images/positive"
