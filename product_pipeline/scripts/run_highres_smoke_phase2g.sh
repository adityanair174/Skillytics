#!/usr/bin/env bash
# Re-run highres_smoke clips with phase2g weights (same 4x8 config as prior smoke).
#
# Inputs are pre-trimmed 20s windows (not the full 4K recording):
#   cam1_0440_0500  -> 4:40-5:00
#   cam1_0625_0645  -> 6:25-6:45
#   cam1_0710_0730  -> 7:10-7:30
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"

export PYTHONPATH="${PRODUCT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

VIDEO_ROOT="${WORKSPACE_ROOT}/data_output/highres_smoke_clips_2026_06_28"
OUTPUT_ROOT="${WORKSPACE_ROOT}/data_output/ball_track_v2_runs/highres_smoke_phase2g_2026_06_28"
WEIGHTS="${WORKSPACE_ROOT}/data/finetune/cam1_open_ground_v1/trained_artifacts/phase2g_diverse_v1/runs/phase2g-output/checkpoint_best_total.pth"
CONFIG_JSON="${PRODUCT_ROOT}/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.json"
RUN_TAG="highres_finer_tiling_4x8_phase2g"

if [[ -x "${WORKSPACE_ROOT}/.vision/bin/python" ]]; then
  PYTHON_EXEC="${WORKSPACE_ROOT}/.vision/bin/python"
else
  PYTHON_EXEC="python3"
fi

declare -a CLIPS=(
  cam1_0440_0500
  cam1_0625_0645
  cam1_0710_0730
)

mkdir -p "${OUTPUT_ROOT}"

for clip_id in "${CLIPS[@]}"; do
  input_video="${VIDEO_ROOT}/${clip_id}.mp4"
  run_dir="${OUTPUT_ROOT}/${clip_id}"
  meta_json="${run_dir}/detections_meta_${RUN_TAG}.json"
  coco_json="${run_dir}/detections_coco_${RUN_TAG}.json"

  [[ -f "${input_video}" ]] || { echo "[missing] ${input_video}" >&2; exit 1; }

  if [[ -f "${meta_json}" && -f "${coco_json}" ]]; then
    echo "[skip] ${clip_id}"
    continue
  fi

  echo "[run] ${clip_id}"
  "${SCRIPT_DIR}/run_ball_track_v2.sh" \
    --input-video "${input_video}" \
    --weights "${WEIGHTS}" \
    --output-dir "${run_dir}" \
    --run-tag "${RUN_TAG}" \
    --config-json "${CONFIG_JSON}" \
    --no-draw-base-roi \
    --no-draw-active-search \
    --no-draw-trace

  "${PYTHON_EXEC}" -m product_pipeline.research.benchmark_ball_track_v2 \
    --meta-json "${meta_json}" \
    --coco-json "${coco_json}"
done

echo "Done: ${OUTPUT_ROOT}"
