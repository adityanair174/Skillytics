#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"

FOOTY_VIDEOS_ADI_ROOT="${FOOTY_VIDEOS_ADI_ROOT:-${HOME}/Desktop/Footy-videos-Adi}"
SOURCE_ROOT="${FOOTY_VIDEOS_ADI_ROOT}/Hi-Res"
OUTPUT_ROOT="${FOOTY_VIDEOS_ADI_ROOT}/test_videos/highres_ball_benchmark_v1"
FORCE=0
DRY_RUN=0
declare -a FILTER_CLIP_IDS=()

usage() {
  cat <<EOF
Prepare short high-res BallTrackV2 benchmark clips from the June 27 full-sensor recording.

Usage:
  ./scripts/prepare_ball_track_v2_highres_benchmark_v1.sh [options]

Options:
  --source-root PATH    Override source video directory.
  --output-root PATH    Override output directory for trimmed clips.
  --clip-id ID          Restrict to one clip id. Repeat to prepare multiple.
  --force               Recreate outputs even if they already exist.
  --dry-run             Print ffmpeg commands without running them.
  --help                Show this help.

Default source root:
  ${SOURCE_ROOT}

Default output root:
  ${OUTPUT_ROOT}
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-root)
      SOURCE_ROOT="$2"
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
    --dry-run)
      DRY_RUN=1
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

  if [[ ! -f "${input_video}" ]]; then
    echo "[missing] ${clip_id} source not found: ${input_video}" >&2
    exit 1
  fi

  mkdir -p "$(dirname "${output_video}")"
  echo "[trim] ${clip_id}"
  echo "       input=${input_video}"
  echo "       output=${output_video}"

  local cmd=(
    ffmpeg -y
    -ss "${start_sec}"
    -i "${input_video}"
    -t "${duration_sec}"
    -c copy
    -map 0:v:0
    -movflags +faststart
    "${output_video}"
  )

  if [[ ${DRY_RUN} -eq 1 ]]; then
    printf '       '
    printf '%q ' "${cmd[@]}"
    printf '\n'
    return 0
  fi

  "${cmd[@]}"
}

mkdir -p "${OUTPUT_ROOT}"

CAM0="${SOURCE_ROOT}/cam0_2026-06-27_15-19-33.mp4"
CAM1="${SOURCE_ROOT}/cam1_2026-06-27_15-19-33.mp4"

declare -a CLIPS=(
  "highres_cam0_cone_fp_3m11|${CAM0}|181|20|${OUTPUT_ROOT}/highres_cam0_cone_fp_3m11.mp4"
  "highres_cam1_cone_fp_3m11|${CAM1}|181|20|${OUTPUT_ROOT}/highres_cam1_cone_fp_3m11.mp4"
  "highres_cam0_far_clean_6m29|${CAM0}|379|20|${OUTPUT_ROOT}/highres_cam0_far_clean_6m29.mp4"
  "highres_cam1_far_clean_6m29|${CAM1}|379|20|${OUTPUT_ROOT}/highres_cam1_far_clean_6m29.mp4"
  "highres_cam0_far_clutter_7m14|${CAM0}|424|20|${OUTPUT_ROOT}/highres_cam0_far_clutter_7m14.mp4"
  "highres_cam1_far_clutter_7m14|${CAM1}|424|20|${OUTPUT_ROOT}/highres_cam1_far_clutter_7m14.mp4"
)

for entry in "${CLIPS[@]}"; do
  IFS='|' read -r clip_id input_video start_sec duration_sec output_video <<< "${entry}"
  if ! matches_filter "${clip_id}"; then
    continue
  fi
  trim_clip "${clip_id}" "${input_video}" "${start_sec}" "${duration_sec}" "${output_video}"
done

echo
echo "Prepared high-res benchmark clips under:"
echo "${OUTPUT_ROOT}"
