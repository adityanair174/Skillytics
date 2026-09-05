#!/usr/bin/env bash
# Run paired_benchmark_v2 with custom weights + tiling config.
# Usage:
#   ./scripts/run_paired_benchmark_v2_candidate_tiling.sh \
#     --weights /path/checkpoint_best_total.pth \
#     --run-id phase2g_finer_tiling_4x8 \
#     --config-json configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.json \
#     --preset finer_tiling_4x8
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"

export PYTHONPATH="${PRODUCT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

FOOTY_VIDEOS_ADI_ROOT="${FOOTY_VIDEOS_ADI_ROOT:-${HOME}/Desktop/Footy-videos-Adi}"
TEST_VIDEO_ROOT="${SKILLYTICS_TEST_VIDEO_ROOT:-${FOOTY_VIDEOS_ADI_ROOT}/test_videos}"
VIDEO_ROOT="${TEST_VIDEO_ROOT}/paired_benchmark_v2"

WEIGHTS=""
RUN_ID=""
CONFIG_JSON="${PRODUCT_ROOT}/configs/ball_track_v2.hybrid_moderate.json"
PRESET="hybrid_moderate"
SKIP_EXISTING=1
NO_ANNOTATED_VIDEO=0
START_FRAME=""
MAX_FRAMES=""
declare -a FILTER_CLIP_IDS=()

usage() {
  cat <<EOF
Run paired_benchmark_v2 clips with candidate weights and optional tiling config.

Options:
  --weights PATH       Detector checkpoint (required)
  --run-id ID          Output root suffix under data_output/ball_track_v2_runs/
  --config-json PATH   BallTrackConfig JSON (default: hybrid_moderate)
  --preset NAME        Output file suffix / run-tag (default: hybrid_moderate)
  --clip-id ID         Run one clip only (repeatable)
  --no-skip-existing   Force rerun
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
    --clip-id) FILTER_CLIP_IDS+=("$2"); shift 2 ;;
    --no-skip-existing) SKIP_EXISTING=0; shift ;;
    --no-annotated-video) NO_ANNOTATED_VIDEO=1; shift ;;
    --start-frame) START_FRAME="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown: $1" >&2; usage; exit 1 ;;
  esac
done

[[ -n "${WEIGHTS}" && -n "${RUN_ID}" ]] || { echo "--weights and --run-id required" >&2; exit 1; }
[[ -f "${WEIGHTS}" ]] || { echo "Weights not found: ${WEIGHTS}" >&2; exit 1; }
[[ -f "${CONFIG_JSON}" ]] || { echo "Config not found: ${CONFIG_JSON}" >&2; exit 1; }

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_EXEC="${PYTHON_BIN}"
elif [[ -x "${WORKSPACE_ROOT}/.vision/bin/python" ]]; then
  PYTHON_EXEC="${WORKSPACE_ROOT}/.vision/bin/python"
else
  PYTHON_EXEC="python3"
fi

OUTPUT_ROOT="${WORKSPACE_ROOT}/data_output/ball_track_v2_runs/paired_benchmark_v2_${RUN_ID}"

matches_filter() {
  local clip_id="$1"
  [[ ${#FILTER_CLIP_IDS[@]} -eq 0 ]] && return 0
  local wanted
  for wanted in "${FILTER_CLIP_IDS[@]}"; do
    [[ "${clip_id}" == "${wanted}" ]] && return 0
  done
  return 1
}

declare -a CLIPS=(
  "anchor_jan19_cam0|${VIDEO_ROOT}/anchor_jan19_cam0.mp4"
  "anchor_jan19_cam1|${VIDEO_ROOT}/anchor_jan19_cam1.mp4"
  "jan19_g2_cam0|${VIDEO_ROOT}/jan19_g2_cam0.mp4"
  "jan19_g2_cam1|${VIDEO_ROOT}/jan19_g2_cam1.mp4"
  "qf1_cam0|${VIDEO_ROOT}/qf1_cam0.mp4"
  "qf1_cam1|${VIDEO_ROOT}/qf1_cam1.mp4"
  "prokick_game1_cam0|${VIDEO_ROOT}/prokick_game1_cam0.mp4"
  "prokick_game1_cam1|${VIDEO_ROOT}/prokick_game1_cam1.mp4"
  "night_cam0|${VIDEO_ROOT}/night_cam0.mp4"
  "night_cam1|${VIDEO_ROOT}/night_cam1.mp4"
)

mkdir -p "${OUTPUT_ROOT}"

for entry in "${CLIPS[@]}"; do
  IFS='|' read -r clip_id input_video <<< "${entry}"
  matches_filter "${clip_id}" || continue
  [[ -f "${input_video}" ]] || { echo "[missing] ${input_video}" >&2; exit 1; }

  run_dir="${OUTPUT_ROOT}/${clip_id}"
  meta_json="${run_dir}/detections_meta_${PRESET}.json"
  coco_json="${run_dir}/detections_coco_${PRESET}.json"

  if [[ ${SKIP_EXISTING} -eq 1 && -f "${meta_json}" && -f "${coco_json}" ]]; then
    echo "[skip] ${clip_id}"
    continue
  fi

  echo "[run] ${clip_id} preset=${PRESET} weights=$(basename "${WEIGHTS}")"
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
  "${PYTHON_EXEC}" -m product_pipeline.research.run_ball_track_v2 \
    --input-video "${input_video}" \
    --weights "${WEIGHTS}" \
    --output-dir "${run_dir}" \
    --run-tag "${PRESET}" \
    --config-json "${CONFIG_JSON}" \
    --no-draw-base-roi \
    --no-draw-active-search \
    "${extra_args[@]}"

  "${PYTHON_EXEC}" -m product_pipeline.research.benchmark_ball_track_v2 \
    --meta-json "${meta_json}" \
    --coco-json "${coco_json}"
done

echo "Done: ${OUTPUT_ROOT}"
