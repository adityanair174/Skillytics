#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"

FOOTY_VIDEOS_ADI_ROOT="${FOOTY_VIDEOS_ADI_ROOT:-${HOME}/Desktop/Footy-videos-Adi}"
TEST_VIDEO_ROOT_DEFAULT="${WORKSPACE_ROOT}/data/test_videos"
if [[ -d "${TEST_VIDEO_ROOT_DEFAULT}" ]]; then
  TEST_VIDEO_ROOT="${TEST_VIDEO_ROOT_DEFAULT}"
else
  TEST_VIDEO_ROOT="${FOOTY_VIDEOS_ADI_ROOT}/test_videos"
fi
TEST_VIDEO_ROOT="${SKILLYTICS_TEST_VIDEO_ROOT:-${TEST_VIDEO_ROOT}}"

GAME_DATA_ROOT="${FOOTY_VIDEOS_ADI_ROOT}/Game Data"
OUTPUT_ROOT="${TEST_VIDEO_ROOT}/paired_benchmark_v2"
FORCE=0
declare -a FILTER_CLIP_IDS=()

usage() {
  cat <<EOF
Prepare the trimmed paired_benchmark_v2 input videos.

Usage:
  ./scripts/prepare_ball_track_v2_paired_benchmark_v2.sh [options]

Options:
  --game-data-root PATH   Override Game Data root.
  --output-root PATH      Override output directory for trimmed benchmark videos.
  --clip-id ID            Restrict to one clip id. Repeat to prepare multiple.
  --force                 Recreate outputs even if they already exist.
  --help                  Show this help.

Default test-video root:
  ${TEST_VIDEO_ROOT}
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --game-data-root)
      GAME_DATA_ROOT="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --clip-id)
      FILTER_CLIP_IDS+=("$2")
      shift 2
      ;;
    --force)
      FORCE=1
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

trim_clip() {
  local clip_id="$1"
  local input_video="$2"
  local start_sec="$3"
  local duration_sec="$4"
  local output_video="$5"

  if [[ ${FORCE} -eq 0 && -f "${output_video}" ]]; then
    echo "[skip] ${clip_id} already exists"
    return 0
  fi

  mkdir -p "$(dirname "${output_video}")"
  echo "[trim] ${clip_id}"
  ffmpeg -y \
    -ss "${start_sec}" \
    -i "${input_video}" \
    -t "${duration_sec}" \
    -c:v libx264 -preset veryfast -crf 18 \
    -c:a aac -b:a 128k \
    -movflags +faststart \
    "${output_video}"
}

copy_clip() {
  local clip_id="$1"
  local input_video="$2"
  local output_video="$3"

  if [[ ${FORCE} -eq 0 && -f "${output_video}" ]]; then
    echo "[skip] ${clip_id} already exists"
    return 0
  fi

  mkdir -p "$(dirname "${output_video}")"
  echo "[copy] ${clip_id}"
  cp -f "${input_video}" "${output_video}"
}

mkdir -p "${OUTPUT_ROOT}"

declare -a TRIMMED_CLIPS=(
  "night_cam0|${GAME_DATA_ROOT}/Night Game/cam0_2026-01-02_20-15-25-001.mp4|540|45|${OUTPUT_ROOT}/night_cam0.mp4"
  "night_cam1|${GAME_DATA_ROOT}/Night Game/cam1_2026-01-02_20-15-25-002.mp4|540|45|${OUTPUT_ROOT}/night_cam1.mp4"
  "jan19_g2_cam0|${GAME_DATA_ROOT}/Tournament-ProKick-26th Jan-2026-2/Game-2/cam0_2026-01-19_19-38-21.mp4|35|45|${OUTPUT_ROOT}/jan19_g2_cam0.mp4"
  "jan19_g2_cam1|${GAME_DATA_ROOT}/Tournament-ProKick-26th Jan-2026-2/Game-2/cam1_2026-01-19_19-38-21.mp4|35|45|${OUTPUT_ROOT}/jan19_g2_cam1.mp4"
  "qf1_cam0|${GAME_DATA_ROOT}/Pro Kick - Tournament/QF-1/cam0_2025-07-05_16-52-17.mp4|75|45|${OUTPUT_ROOT}/qf1_cam0.mp4"
  "qf1_cam1|${GAME_DATA_ROOT}/Pro Kick - Tournament/QF-1/cam1_2025-07-05_16-52-17.mp4|75|45|${OUTPUT_ROOT}/qf1_cam1.mp4"
  "prokick_game1_cam0|${GAME_DATA_ROOT}/Pro Kick - Tournament/Game1/cam0_game1.mp4|75|45|${OUTPUT_ROOT}/prokick_game1_cam0.mp4"
  "prokick_game1_cam1|${GAME_DATA_ROOT}/Pro Kick - Tournament/Game1/cam1_game1.mp4|75|45|${OUTPUT_ROOT}/prokick_game1_cam1.mp4"
)

for entry in "${TRIMMED_CLIPS[@]}"; do
  IFS='|' read -r clip_id input_video start_sec duration_sec output_video <<< "${entry}"
  if ! matches_filter "${clip_id}"; then
    continue
  fi
  if [[ ! -f "${input_video}" ]]; then
    echo "[missing] ${clip_id} source not found: ${input_video}" >&2
    exit 1
  fi
  trim_clip "${clip_id}" "${input_video}" "${start_sec}" "${duration_sec}" "${output_video}"
done

declare -a COPIED_CLIPS=(
  "anchor_jan19_cam0|${TEST_VIDEO_ROOT}/cam0_2026-01-19_18-59-13_105_150.mp4|${OUTPUT_ROOT}/anchor_jan19_cam0.mp4"
  "anchor_jan19_cam1|${TEST_VIDEO_ROOT}/cam1_2026-01-19_18-59-13_105_150.mp4|${OUTPUT_ROOT}/anchor_jan19_cam1.mp4"
)

for entry in "${COPIED_CLIPS[@]}"; do
  IFS='|' read -r clip_id input_video output_video <<< "${entry}"
  if ! matches_filter "${clip_id}"; then
    continue
  fi
  if [[ ! -f "${input_video}" ]]; then
    echo "[missing] ${clip_id} source not found: ${input_video}" >&2
    exit 1
  fi
  copy_clip "${clip_id}" "${input_video}" "${output_video}"
done
