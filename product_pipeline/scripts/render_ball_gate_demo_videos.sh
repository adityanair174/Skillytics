#!/usr/bin/env bash
# Re-render the ball_gate_demo review videos from existing tracker outputs.
# Does NOT re-run inference — uses full-coverage baseline COCO JSON + GT labels.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"
export PYTHONPATH="${PRODUCT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

OUT_DIR="${1:-${HOME}/Desktop/ball_gate_demo_2026_06_29}"
VIDEO_ROOT="${SKILLYTICS_TEST_VIDEO_ROOT:-${HOME}/Desktop/Footy-videos-Adi/test_videos}/paired_benchmark_v2"
GT_DIR="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/paired_benchmark_v2/gt_labels"

if [[ -x "${WORKSPACE_ROOT}/.vision/bin/python" ]]; then
  PYTHON_EXEC="${WORKSPACE_ROOT}/.vision/bin/python"
else
  PYTHON_EXEC="python3"
fi

mkdir -p "${OUT_DIR}"

render_clip() {
  local clip_id="$1"
  local coco_json="$2"
  local input_video="${VIDEO_ROOT}/${clip_id}.mp4"
  local gt_json="${GT_DIR}/${clip_id}.gt.json"
  local out_video="${OUT_DIR}/${clip_id}.gated.mp4"

  [[ -f "${input_video}" ]] || { echo "Missing video: ${input_video}" >&2; return 1; }
  [[ -f "${gt_json}" ]] || { echo "Missing GT: ${gt_json}" >&2; return 1; }
  [[ -f "${coco_json}" ]] || { echo "Missing COCO: ${coco_json}" >&2; return 1; }

  echo "Rendering ${clip_id} -> ${out_video}"
  "${PYTHON_EXEC}" -m product_pipeline.research.render_ball_track_v2_fp_gate_demo \
    --input-video "${input_video}" \
    --gt-json "${gt_json}" \
    --coco-json "${coco_json}" \
    --out-video "${out_video}" \
    --summary-json "${OUT_DIR}/${clip_id}.gated.summary.json"
}

# Prefer phase2g 4x8 baseline where available; otherwise frozen hybrid_moderate benchmark outputs.
render_clip night_cam0 \
  "${WORKSPACE_ROOT}/data_output/ball_track_v2_runs/continuity_gate_review_2026_06_29/baseline/night_cam0/detections_coco_finer_tiling_4x8.json"

for clip_id in night_cam1 prokick_game1_cam1 qf1_cam1; do
  render_clip "${clip_id}" \
    "${WORKSPACE_ROOT}/data_output/ball_track_v2_runs/paired_benchmark_v2/${clip_id}/detections_coco_hybrid_moderate.json"
done

echo "Done. Review folder: ${OUT_DIR}"
