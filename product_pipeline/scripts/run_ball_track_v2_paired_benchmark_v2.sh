#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"

export PYTHONPATH="${PRODUCT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

FOOTY_VIDEOS_ADI_ROOT="${FOOTY_VIDEOS_ADI_ROOT:-${HOME}/Desktop/Footy-videos-Adi}"
TEST_VIDEO_ROOT_DEFAULT="${WORKSPACE_ROOT}/data/test_videos"
if [[ -d "${TEST_VIDEO_ROOT_DEFAULT}" ]]; then
  TEST_VIDEO_ROOT="${TEST_VIDEO_ROOT_DEFAULT}"
else
  TEST_VIDEO_ROOT="${FOOTY_VIDEOS_ADI_ROOT}/test_videos"
fi
TEST_VIDEO_ROOT="${SKILLYTICS_TEST_VIDEO_ROOT:-${TEST_VIDEO_ROOT}}"

VIDEO_ROOT="${TEST_VIDEO_ROOT}/paired_benchmark_v2"
OUTPUT_ROOT="${WORKSPACE_ROOT}/data_output/ball_track_v2_runs/paired_benchmark_v2"
WEIGHTS="${WORKSPACE_ROOT}/data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth"
CONFIG_JSON="${PRODUCT_ROOT}/configs/ball_track_v2.hybrid_moderate.json"
RUN_TAG="hybrid_moderate"
MODEL_NAME="rfdetr-base"
NO_ANNOTATED_VIDEO=0
START_FRAME=""
MAX_FRAMES=""
DRY_RUN=0
SKIP_EXISTING=1
PREPARE_MISSING=1
declare -a FILTER_CLIP_IDS=()

usage() {
  cat <<EOF
Run the BallTrackV2 hybrid_moderate benchmark suite for the paired_benchmark_v2 trimmed set.

Usage:
  ./scripts/run_ball_track_v2_paired_benchmark_v2.sh [options]

Options:
  --video-root PATH       Override trimmed benchmark video root.
  --output-root PATH      Override output root.
  --weights PATH          Override detector weights.
  --config-json PATH      Override BallTrackConfig JSON. Default: ${CONFIG_JSON}
  --run-tag TAG           Output artifact suffix. Default: ${RUN_TAG}
  --model-name NAME       RF-DETR model name. Default: ${MODEL_NAME}
  --no-annotated-video    Skip annotated MP4 output and emit only JSON artifacts.
  --clip-id ID            Restrict to one clip id. Repeat to run multiple.
  --start-frame N         Start processing at source frame N.
  --max-frames N          Process at most N frames.
  --dry-run               Print commands without running them.
  --no-skip-existing      Re-run clips even if outputs already exist.
  --no-prepare-missing    Fail if a trimmed benchmark clip is missing.
  --help                  Show this help.

Default video root:
  ${VIDEO_ROOT}
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --video-root)
      VIDEO_ROOT="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --weights)
      WEIGHTS="$2"
      shift 2
      ;;
    --config-json)
      CONFIG_JSON="$2"
      shift 2
      ;;
    --run-tag)
      RUN_TAG="$2"
      shift 2
      ;;
    --model-name)
      MODEL_NAME="$2"
      shift 2
      ;;
    --no-annotated-video)
      NO_ANNOTATED_VIDEO=1
      shift
      ;;
    --clip-id)
      FILTER_CLIP_IDS+=("$2")
      shift 2
      ;;
    --start-frame)
      START_FRAME="$2"
      shift 2
      ;;
    --max-frames)
      MAX_FRAMES="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --no-skip-existing)
      SKIP_EXISTING=0
      shift
      ;;
    --no-prepare-missing)
      PREPARE_MISSING=0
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

matches_filter() {
  local clip_id="$1"
  if [[ ${#FILTER_CLIP_IDS[@]} -eq 0 ]]; then
    return 0
  fi
  local wanted
  for wanted in "${FILTER_CLIP_IDS[@]}"; do
    if [[ "${clip_id}" == "${wanted}" ]]; then
      return 0
    fi
  done
  return 1
}

prepare_missing_inputs() {
  if [[ ${PREPARE_MISSING} -ne 1 || ${DRY_RUN} -eq 1 ]]; then
    return 0
  fi
  local args=()
  local clip_id
  for clip_id in "${FILTER_CLIP_IDS[@]}"; do
    args+=(--clip-id "${clip_id}")
  done
  bash "${SCRIPT_DIR}/prepare_ball_track_v2_paired_benchmark_v2.sh" \
    --output-root "${VIDEO_ROOT}" \
    "${args[@]}"
}

run_clip() {
  local clip_id="$1"
  local input_video="$2"
  local run_dir="${OUTPUT_ROOT}/${clip_id}"
  local meta_json="${run_dir}/detections_meta_${RUN_TAG}.json"
  local coco_json="${run_dir}/detections_coco_${RUN_TAG}.json"

  if [[ ${SKIP_EXISTING} -eq 1 && -f "${meta_json}" && -f "${coco_json}" ]]; then
    echo "[skip] ${clip_id} already has ${RUN_TAG} outputs"
    return 0
  fi

  echo "[run] ${clip_id}"
  echo "      input=${input_video}"
  echo "      output=${run_dir}"
  echo "      config=${CONFIG_JSON}"
  echo "      tag=${RUN_TAG}"

  if [[ ${DRY_RUN} -eq 1 ]]; then
    return 0
  fi

  local video_args=()
  if [[ ${NO_ANNOTATED_VIDEO} -eq 1 ]]; then
    video_args+=(--no-annotated-video)
  fi
  if [[ -n "${START_FRAME}" ]]; then
    video_args+=(--start-frame "${START_FRAME}")
  fi
  if [[ -n "${MAX_FRAMES}" ]]; then
    video_args+=(--max-frames "${MAX_FRAMES}")
  fi

  bash "${SCRIPT_DIR}/run_ball_track_v2.sh" \
    --input-video "${input_video}" \
    --weights "${WEIGHTS}" \
    --model-name "${MODEL_NAME}" \
    --output-dir "${run_dir}" \
    --run-tag "${RUN_TAG}" \
    --config-json "${CONFIG_JSON}" \
    --no-draw-base-roi \
    --no-draw-active-search \
    ${video_args[@]+"${video_args[@]}"}

  "${PYTHON_EXEC}" -m product_pipeline.research.benchmark_ball_track_v2 \
    --meta-json "${meta_json}" \
    --coco-json "${coco_json}"
}

seed_existing_anchor_run() {
  local clip_id="$1"
  local run_dir="$2"
  local legacy_run=""

  case "${clip_id}" in
    anchor_jan19_cam0)
      legacy_run="${WORKSPACE_ROOT}/data_output/ball_track_v2_runs/cam0/cam0_2026-01-19_18-59-13_105_150_direction_sweep"
      ;;
    anchor_jan19_cam1)
      legacy_run="${WORKSPACE_ROOT}/data_output/ball_track_v2_runs/cam1/cam1_2026-01-19_18-59-13_105_150_direction_sweep"
      ;;
    *)
      return 0
      ;;
  esac

  if [[ -f "${run_dir}/detections_meta_hybrid_moderate.json" && -f "${run_dir}/detections_coco_hybrid_moderate.json" ]]; then
    return 0
  fi

  if [[ ! -d "${legacy_run}" ]]; then
    return 0
  fi

  mkdir -p "${run_dir}"
  echo "[seed] ${clip_id} from ${legacy_run}"
  cp -R "${legacy_run}/." "${run_dir}/"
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

needs_prepare=0
for entry in "${CLIPS[@]}"; do
  IFS='|' read -r clip_id input_video <<< "${entry}"
  if ! matches_filter "${clip_id}"; then
    continue
  fi
  if [[ ! -f "${input_video}" ]]; then
    needs_prepare=1
    break
  fi
done

if [[ ${needs_prepare} -eq 1 ]]; then
  prepare_missing_inputs
fi

mkdir -p "${OUTPUT_ROOT}"

for entry in "${CLIPS[@]}"; do
  IFS='|' read -r clip_id input_video <<< "${entry}"
  if ! matches_filter "${clip_id}"; then
    continue
  fi
  if [[ ${DRY_RUN} -ne 1 && "${RUN_TAG}" == "hybrid_moderate" ]]; then
    seed_existing_anchor_run "${clip_id}" "${OUTPUT_ROOT}/${clip_id}"
  fi
  if [[ ! -f "${input_video}" ]]; then
    echo "[missing] ${clip_id} video not found: ${input_video}" >&2
    exit 1
  fi
  run_clip "${clip_id}" "${input_video}"
done
