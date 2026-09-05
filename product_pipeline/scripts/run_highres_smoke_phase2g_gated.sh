#!/usr/bin/env bash
# phase2g + tightened tracker gates on highres_smoke 3x20s clips.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"

export PYTHONPATH="${PRODUCT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

VIDEO_ROOT="${WORKSPACE_ROOT}/data_output/highres_smoke_clips_2026_06_28"
OUTPUT_ROOT="${WORKSPACE_ROOT}/data_output/ball_track_v2_runs/highres_smoke_phase2g_gated_2026_06_28"
GT_WORKSPACE="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/highres_smoke_phase2g_gated_2026_06_28"
BASELINE_MANIFEST="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/highres_smoke_2026_06_28/manifest.json"
PHASE2G_SUMMARY="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/highres_smoke_phase2g_2026_06_28/gt_pack_summary.json"
PHASE1_SUMMARY="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/highres_smoke_phase1_hardneg20_ema_rerun_2026_06_28/gt_pack_summary.json"
GT_LABELS="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/highres_smoke_2026_06_28/gt_labels"
WEIGHTS="${WORKSPACE_ROOT}/data/finetune/cam1_open_ground_v1/trained_artifacts/phase2g_diverse_v1/runs/phase2g-output/checkpoint_best_total.pth"
CONFIG_JSON="${PRODUCT_ROOT}/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.phase2g_gated.json"
RUN_TAG="highres_finer_tiling_4x8_phase2g_gated"
SKIP_RUN=0

usage() {
  cat <<EOF
Run highres smoke with phase2g weights + gated tracker config, then GT eval.

Options:
  --skip-run    Evaluate only (tracker outputs must already exist)
  --help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-run) SKIP_RUN=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -x "${WORKSPACE_ROOT}/.vision/bin/python" ]]; then
  PYTHON_EXEC="${WORKSPACE_ROOT}/.vision/bin/python"
else
  PYTHON_EXEC="python3"
fi

declare -a CLIPS=(cam1_0440_0500 cam1_0625_0645 cam1_0710_0730)

if [[ ${SKIP_RUN} -eq 0 ]]; then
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
  echo "Run root: ${OUTPUT_ROOT}"
fi

mkdir -p "${GT_WORKSPACE}"
"${PYTHON_EXEC}" -m product_pipeline.research.reuse_ball_track_v2_gt_pack_labels \
  --source-manifest-json "${BASELINE_MANIFEST}" \
  --out-dir "${GT_WORKSPACE}" \
  --run-root "${OUTPUT_ROOT}" \
  --preset "${RUN_TAG}"

"${PYTHON_EXEC}" - <<'PY' "${GT_WORKSPACE}/manifest.json" "${GT_LABELS}"
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
gt_labels = Path(sys.argv[2])
manifest = json.loads(manifest_path.read_text())
for clip in manifest["clips"]:
    clip["gt_json"] = str(gt_labels / f"{clip['clip_id']}.gt.json")
manifest_path.write_text(json.dumps(manifest, indent=2))
PY

"${PYTHON_EXEC}" -m product_pipeline.research.evaluate_ball_track_v2_gt_pack \
  --manifest-json "${GT_WORKSPACE}/manifest.json"

if [[ -f "${PHASE2G_SUMMARY}" ]]; then
  "${PYTHON_EXEC}" -m product_pipeline.research.compare_ball_track_v2_gt_pack_summaries \
    --baseline-summary-json "${PHASE2G_SUMMARY}" \
    --candidate-summary-json "${GT_WORKSPACE}/gt_pack_summary.json" \
    --out-json "${GT_WORKSPACE}/gt_pack_summary.compare_vs_phase2g.json"
fi
if [[ -f "${PHASE1_SUMMARY}" ]]; then
  "${PYTHON_EXEC}" -m product_pipeline.research.compare_ball_track_v2_gt_pack_summaries \
    --baseline-summary-json "${PHASE1_SUMMARY}" \
    --candidate-summary-json "${GT_WORKSPACE}/gt_pack_summary.json" \
    --out-json "${GT_WORKSPACE}/gt_pack_summary.compare_vs_phase1.json"
fi

echo
echo "Gated eval: ${GT_WORKSPACE}/gt_pack_summary.json"
