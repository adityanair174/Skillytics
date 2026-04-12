#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"

FOOTY_VIDEOS_ADI_ROOT="${FOOTY_VIDEOS_ADI_ROOT:-${HOME}/Desktop/Footy-videos-Adi}"
BALL_TRAINING_ROOT_DEFAULT="${WORKSPACE_ROOT}/data/finetune/cam1_open_ground_v1"
if [[ -d "${BALL_TRAINING_ROOT_DEFAULT}/review_sets" || -d "${BALL_TRAINING_ROOT_DEFAULT}/merged_dataset" ]]; then
  BALL_TRAINING_ROOT="${BALL_TRAINING_ROOT_DEFAULT}"
else
  BALL_TRAINING_ROOT="${FOOTY_VIDEOS_ADI_ROOT}/ball_training/cam1_open_ground_v1"
fi
BALL_TRAINING_ROOT="${SKILLYTICS_BALL_TRAINING_ROOT:-${BALL_TRAINING_ROOT}}"

PASS_ID="phase2d_anchor_pair_tinyfar_v1"
REVIEW_SET_DIR="${BALL_TRAINING_ROOT}/review_sets/${PASS_ID}"
REVIEWED_EXPORT_DIR="${BALL_TRAINING_ROOT}/reviewed/${PASS_ID}_triage_export"
MERGED_DATASET_ROOT="${BALL_TRAINING_ROOT}/merged_dataset"
BASE_DATASET_NAME="phase1_labeled_subset_v1_hardneg20"
NEGATIVE_FRACTION="0.25"
ROBOFLOW_ZIP=""
CLEAN=0

usage() {
  cat <<EOF
Import a labeled Roboflow export for the anchor hard-example mining pass, merge it with the phase1 base dataset,
sanitize negatives, and package a Colab-ready RF-DETR dataset.

Usage:
  ./scripts/import_anchor_ball_hard_mining_round.sh --roboflow-zip /abs/path/export.zip [options]

Options:
  --roboflow-zip PATH     Roboflow COCO zip for the positive anchor-hard-example images.
  --pass-id ID            Dataset suffix. Default: ${PASS_ID}
  --review-set-dir PATH   Override review-set directory.
  --reviewed-export-dir PATH
                          Override reviewed export directory.
  --base-dataset-name NAME
                          Base labeled dataset under merged_dataset. Default: ${BASE_DATASET_NAME}
  --negative-fraction X   Fraction of negatives to keep after merge. Default: ${NEGATIVE_FRACTION}
  --clean                 Delete target output dirs before writing.
  --help                  Show this help.

Default ball-training root:
  ${BALL_TRAINING_ROOT}
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --roboflow-zip)
      ROBOFLOW_ZIP="$2"
      shift 2
      ;;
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
    --base-dataset-name)
      BASE_DATASET_NAME="$2"
      shift 2
      ;;
    --negative-fraction)
      NEGATIVE_FRACTION="$2"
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

if [[ -z "${ROBOFLOW_ZIP}" ]]; then
  echo "--roboflow-zip is required" >&2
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

BASE_DATASET_DIR="${MERGED_DATASET_ROOT}/${BASE_DATASET_NAME}"
RAW_OUT_DIR="${MERGED_DATASET_ROOT}/${PASS_ID}_raw"
MERGED_OUT_DIR="${MERGED_DATASET_ROOT}/cam1_open_ground_v1_phase1plus_${PASS_ID}"
HARDNEG_OUT_DIR="${MERGED_DATASET_ROOT}/cam1_open_ground_v1_phase1plus_${PASS_ID}_hardneg25"
RFDETR_OUT_DIR="${MERGED_DATASET_ROOT}/cam1_open_ground_v1_phase1plus_${PASS_ID}_hardneg25_rfdetr"
RFDETR_ZIP="${MERGED_DATASET_ROOT}/cam1_open_ground_v1_phase1plus_${PASS_ID}_hardneg25_rfdetr.zip"

if [[ ${CLEAN} -eq 1 ]]; then
  rm -rf "${RAW_OUT_DIR}" "${MERGED_OUT_DIR}" "${HARDNEG_OUT_DIR}" "${RFDETR_OUT_DIR}" "${RFDETR_ZIP}"
fi

"${PYTHON_EXEC}" \
  "${WORKSPACE_ROOT}/pipelines/datasets/import_roboflow_ball_coco.py" \
  --roboflow-zip "${ROBOFLOW_ZIP}" \
  --upload-dir "${REVIEWED_EXPORT_DIR}/images/positive" \
  --source-review-coco "${REVIEW_SET_DIR}/triage.coco.json" \
  --negative-frames-json "${REVIEWED_EXPORT_DIR}/negative_frames.json" \
  --negative-images-root "${REVIEWED_EXPORT_DIR}" \
  --out-dir "${RAW_OUT_DIR}" \
  --clean

"${PYTHON_EXEC}" \
  "${WORKSPACE_ROOT}/pipelines/datasets/merge_labeled_ball_datasets.py" \
  --dataset "phase1|${BASE_DATASET_DIR}/annotations_labeled.coco.json|${BASE_DATASET_DIR}" \
  --dataset "${PASS_ID}|${RAW_OUT_DIR}/annotations_labeled.coco.json|${RAW_OUT_DIR}" \
  --out-dir "${MERGED_OUT_DIR}" \
  --clean

"${PYTHON_EXEC}" \
  "${WORKSPACE_ROOT}/pipelines/datasets/sanitize_ball_negative_subset.py" \
  --labeled-coco "${MERGED_OUT_DIR}/annotations_labeled.coco.json" \
  --images-root "${MERGED_OUT_DIR}" \
  --out-dir "${HARDNEG_OUT_DIR}" \
  --negative-fraction "${NEGATIVE_FRACTION}"

"${PYTHON_EXEC}" \
  "${WORKSPACE_ROOT}/pipelines/datasets/package_ball_finetune_for_colab.py" \
  --labeled-coco "${HARDNEG_OUT_DIR}/annotations_labeled.coco.json" \
  --images-root "${HARDNEG_OUT_DIR}" \
  --out-dir "${RFDETR_OUT_DIR}" \
  --zip-out "${RFDETR_ZIP}" \
  --include-negative-images \
  --group-by-video \
  --overwrite

echo
echo "Anchor hard-example import/package complete"
echo "Raw imported dataset : ${RAW_OUT_DIR}"
echo "Merged dataset       : ${MERGED_OUT_DIR}"
echo "Hardneg dataset      : ${HARDNEG_OUT_DIR}"
echo "RF-DETR dataset      : ${RFDETR_OUT_DIR}"
echo "RF-DETR zip          : ${RFDETR_ZIP}"
