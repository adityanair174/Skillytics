#!/usr/bin/env bash
# Render annotated review videos: baseline 4x8 vs continuity confirm gate.
#
# Usage:
#   export SKILLYTICS_TEST_VIDEO_ROOT=/Users/adityanair/Desktop/Footy-videos-Adi/test_videos
#   product_pipeline/scripts/run_continuity_confirm_gate_review_videos.sh \
#     --weights /abs/path/checkpoint_best_total.pth
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"

WEIGHTS="${WORKSPACE_ROOT}/data/finetune/cam1_open_ground_v1/trained_artifacts/phase2g_diverse_v1/runs/phase2g-output/checkpoint_best_total.pth"
REVIEW_DIR="${HOME}/Desktop/continuity_confirm_gate_review_2026_06_29"
RUN_ROOT="${WORKSPACE_ROOT}/data_output/ball_track_v2_runs/continuity_gate_review_2026_06_29"
BASELINE_CONFIG="${PRODUCT_ROOT}/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.json"
GATE_CONFIG="${PRODUCT_ROOT}/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.continuity_confirm_gate.json"
VIDEO_ROOT="${SKILLYTICS_TEST_VIDEO_ROOT:-${HOME}/Desktop/Footy-videos-Adi/test_videos}/paired_benchmark_v2"

CLIPS=(
  night_cam0
  night_cam1
  prokick_game1_cam1
  qf1_cam1
  anchor_jan19_cam0
  anchor_jan19_cam1
)

usage() {
  cat <<EOF
Render annotated baseline vs continuity-gate videos into:
  ${REVIEW_DIR}

Options:
  --weights PATH
  --review-dir PATH
  --clip-id ID     Repeat to restrict clips (default: demo set + anchor pair)
  --help
EOF
}

declare -a SELECTED_CLIPS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --weights) WEIGHTS="$2"; shift 2 ;;
    --review-dir) REVIEW_DIR="$2"; shift 2 ;;
    --clip-id) SELECTED_CLIPS+=("$2"); shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ ${#SELECTED_CLIPS[@]} -gt 0 ]]; then
  CLIPS=("${SELECTED_CLIPS[@]}")
fi

[[ -f "${WEIGHTS}" ]] || { echo "Weights not found: ${WEIGHTS}" >&2; exit 1; }

mkdir -p "${REVIEW_DIR}/baseline_4x8" "${REVIEW_DIR}/continuity_confirm_gate"
mkdir -p "${RUN_ROOT}"

export SKILLYTICS_TEST_VIDEO_ROOT="$(dirname "${VIDEO_ROOT}")"

run_variant() {
  local variant="$1"
  local config_json="$2"
  local preset="$3"
  local clip_id="$4"
  local input_video="${VIDEO_ROOT}/${clip_id}.mp4"
  local out_dir="${RUN_ROOT}/${variant}/${clip_id}"

  [[ -f "${input_video}" ]] || { echo "Missing video: ${input_video}" >&2; return 1; }

  echo
  echo "== ${variant} :: ${clip_id} =="
  bash "${SCRIPT_DIR}/run_ball_track_v2_paired_benchmark_v2.sh" \
    --video-root "${VIDEO_ROOT}" \
    --output-root "${RUN_ROOT}/${variant}" \
    --weights "${WEIGHTS}" \
    --config-json "${config_json}" \
    --run-tag "${preset}" \
    --clip-id "${clip_id}" \
    --no-skip-existing
}

copy_review() {
  local variant="$1"
  local preset="$2"
  local clip_id="$3"
  local src="${RUN_ROOT}/${variant}/${clip_id}/annotated_${preset}.mp4"
  local dest_dir="${REVIEW_DIR}/$( [[ "${variant}" == baseline ]] && echo baseline_4x8 || echo continuity_confirm_gate )"
  local dest="${dest_dir}/${clip_id}.mp4"
  if [[ -f "${src}" ]]; then
    cp -f "${src}" "${dest}"
    echo "Review copy: ${dest}"
  else
    echo "WARN missing annotated video: ${src}" >&2
  fi
}

for clip_id in "${CLIPS[@]}"; do
  run_variant baseline "${BASELINE_CONFIG}" finer_tiling_4x8 "${clip_id}"
  copy_review baseline finer_tiling_4x8 "${clip_id}"
  run_variant continuity_gate "${GATE_CONFIG}" finer_tiling_4x8_continuity_gate "${clip_id}"
  copy_review continuity_gate finer_tiling_4x8_continuity_gate "${clip_id}"
done

cat > "${REVIEW_DIR}/README.txt" <<EOF
Continuity confirm gate review — $(date -u +"%Y-%m-%dT%H:%M:%SZ")

Weights: ${WEIGHTS}

Folders:
  baseline_4x8/              phase2g + finer_tiling_4x8 (no continuity gate)
  continuity_confirm_gate/   same + continuity_confirm_gate_enabled

Compare side-by-side on the same clip name.

Raw run artifacts:
  ${RUN_ROOT}
EOF

echo
echo "Done. Open review folder:"
echo "  ${REVIEW_DIR}"
