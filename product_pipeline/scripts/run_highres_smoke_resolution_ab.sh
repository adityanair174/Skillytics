#!/usr/bin/env bash
# Resolution/tiling A/B for the three June 27 cam1 high-res smoke clips.
#
# Arms:
#   A: 1080p downscale + 2x3 hybrid_moderate
#   B: 1080p downscale + 4x8 finer_tiling
#   C: existing 4K + 4x8 phase2g outputs
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${PRODUCT_ROOT}/.." && pwd)"

export PYTHONPATH="${PRODUCT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_EXEC="${PYTHON_BIN}"
elif [[ -x "${WORKSPACE_ROOT}/.vision/bin/python" ]]; then
  PYTHON_EXEC="${WORKSPACE_ROOT}/.vision/bin/python"
else
  PYTHON_EXEC="python3"
fi

VIDEO_ROOT_4K="${WORKSPACE_ROOT}/data_output/highres_smoke_clips_2026_06_28"
VIDEO_ROOT_1080P="${WORKSPACE_ROOT}/data_output/highres_smoke_clips_1080p_2026_06_28"
SOURCE_GT_4K="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/highres_smoke_2026_06_28/manifest.json"
SCALED_GT_1080P="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/highres_smoke_1080p_scaled_labels_2026_06_28"
AB_ROOT="${WORKSPACE_ROOT}/data_output/ball_track_v2_gt/highres_smoke_resolution_ab_phase2g_2026_06_28"

WEIGHTS="${WORKSPACE_ROOT}/data/finetune/cam1_open_ground_v1/trained_artifacts/phase2g_diverse_v1/runs/phase2g-output/checkpoint_best_total.pth"
CONFIG_2X3="${PRODUCT_ROOT}/configs/ball_track_v2.hybrid_moderate.json"
CONFIG_4X8="${PRODUCT_ROOT}/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.json"
MODEL_NAME="rfdetr-base"
SKIP_EXISTING=1
DRY_RUN=0

declare -a CLIPS=(
  cam1_0440_0500
  cam1_0625_0645
  cam1_0710_0730
)

usage() {
  cat <<EOF
Run the high-res smoke resolution A/B with phase2g weights.

Usage:
  ./scripts/run_highres_smoke_resolution_ab.sh [options]

Options:
  --weights PATH          Override detector weights.
  --model-name NAME       RF-DETR model name. Default: ${MODEL_NAME}
  --no-skip-existing      Re-run tracker outputs even if JSON artifacts exist.
  --dry-run               Print work without running ffmpeg/inference/eval.
  --help                  Show this help.

Outputs:
  1080p clips: ${VIDEO_ROOT_1080P}
  A/B GT root: ${AB_ROOT}
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --weights)
      WEIGHTS="$2"
      shift 2
      ;;
    --model-name)
      MODEL_NAME="$2"
      shift 2
      ;;
    --no-skip-existing)
      SKIP_EXISTING=0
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

ensure_1080p_clips() {
  mkdir -p "${VIDEO_ROOT_1080P}"
  local clip_id input_video output_video
  for clip_id in "${CLIPS[@]}"; do
    input_video="${VIDEO_ROOT_4K}/${clip_id}.mp4"
    output_video="${VIDEO_ROOT_1080P}/${clip_id}.mp4"
    [[ -f "${input_video}" ]] || { echo "[missing] ${input_video}" >&2; exit 1; }
    if [[ -f "${output_video}" ]]; then
      echo "[skip] 1080p clip exists: ${clip_id}"
      continue
    fi
    echo "[ffmpeg] ${clip_id} -> 1920x1080"
    if [[ ${DRY_RUN} -eq 1 ]]; then
      continue
    fi
    ffmpeg -hide_banner -loglevel error -y \
      -i "${input_video}" \
      -vf "scale=1920:1080" \
      -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p -an \
      "${output_video}"
  done
}

scale_1080p_labels() {
  if [[ ${DRY_RUN} -eq 1 ]]; then
    echo "[dry-run] scale GT labels -> ${SCALED_GT_1080P}"
    return 0
  fi
  "${PYTHON_EXEC}" -m product_pipeline.research.scale_ball_track_v2_gt_pack_labels \
    --source-manifest-json "${SOURCE_GT_4K}" \
    --out-dir "${SCALED_GT_1080P}" \
    --scale-x 0.4166666666666667 \
    --scale-y 0.4166666666666667 \
    --target-video-root "${VIDEO_ROOT_1080P}"
}

run_arm() {
  local arm_id="$1"
  local video_root="$2"
  local output_root="$3"
  local run_tag="$4"
  local config_json="$5"

  mkdir -p "${output_root}"
  local clip_id input_video run_dir meta_json coco_json
  for clip_id in "${CLIPS[@]}"; do
    input_video="${video_root}/${clip_id}.mp4"
    run_dir="${output_root}/${clip_id}"
    meta_json="${run_dir}/detections_meta_${run_tag}.json"
    coco_json="${run_dir}/detections_coco_${run_tag}.json"
    [[ -f "${input_video}" ]] || { echo "[missing] ${input_video}" >&2; exit 1; }

    if [[ ${SKIP_EXISTING} -eq 1 && -f "${meta_json}" && -f "${coco_json}" ]]; then
      echo "[skip] ${arm_id} ${clip_id}"
      continue
    fi

    echo "[run] ${arm_id} ${clip_id}"
    echo "      input=${input_video}"
    echo "      config=${config_json}"
    echo "      tag=${run_tag}"
    if [[ ${DRY_RUN} -eq 1 ]]; then
      continue
    fi

    "${SCRIPT_DIR}/run_ball_track_v2.sh" \
      --input-video "${input_video}" \
      --weights "${WEIGHTS}" \
      --model-name "${MODEL_NAME}" \
      --output-dir "${run_dir}" \
      --run-tag "${run_tag}" \
      --config-json "${config_json}" \
      --no-draw-base-roi \
      --no-draw-active-search \
      --no-draw-trace

    "${PYTHON_EXEC}" -m product_pipeline.research.benchmark_ball_track_v2 \
      --meta-json "${meta_json}" \
      --coco-json "${coco_json}"
  done
}

eval_arm() {
  local source_manifest="$1"
  local run_root="$2"
  local run_tag="$3"
  local out_dir="$4"

  if [[ ${DRY_RUN} -eq 1 ]]; then
    echo "[dry-run] eval ${run_tag} -> ${out_dir}"
    return 0
  fi

  "${PYTHON_EXEC}" -m product_pipeline.research.reuse_ball_track_v2_gt_pack_labels \
    --source-manifest-json "${source_manifest}" \
    --run-root "${run_root}" \
    --out-dir "${out_dir}" \
    --preset "${run_tag}"

  "${PYTHON_EXEC}" -m product_pipeline.research.evaluate_ball_track_v2_gt_pack \
    --manifest-json "${out_dir}/manifest.json"
}

write_ab_summary() {
  if [[ ${DRY_RUN} -eq 1 ]]; then
    echo "[dry-run] write A/B summary"
    return 0
  fi

  AB_ROOT="${AB_ROOT}" "${PYTHON_EXEC}" <<'PY'
import json
import os
from pathlib import Path

ab_root = Path(os.environ["AB_ROOT"])
arms = [
    ("1080p_2x3_phase2g", ab_root / "gt_1080p_2x3" / "gt_pack_summary.json"),
    ("1080p_4x8_phase2g", ab_root / "gt_1080p_4x8" / "gt_pack_summary.json"),
    ("4k_4x8_phase2g", ab_root / "gt_4k_4x8" / "gt_pack_summary.json"),
]


def report_metrics(report_json: Path) -> dict:
    report = json.loads(report_json.read_text())
    non_visible = report["non_visible_frame_metrics"]
    bbox = report["bbox_metrics"]
    visible_frames_with_gt_bbox = int(bbox.get("visible_frames_with_gt_bbox", 0))
    iou25 = int(bbox.get("iou_at_0_25_count", 0))
    iou50 = int(bbox.get("iou_at_0_50_count", 0))
    return {
        "occluded_false_positive_frames": int(non_visible.get("occluded_false_positive_frames", 0)),
        "out_of_frame_false_positive_frames": int(non_visible.get("out_of_frame_false_positive_frames", 0)),
        "non_visible_labeled_frames": int(non_visible.get("non_visible_labeled_frames", 0)),
        "visible_frames_with_gt_bbox": visible_frames_with_gt_bbox,
        "visible_hits_with_gt_bbox": int(bbox.get("visible_hits_with_gt_bbox", 0)),
        "iou_at_0_25_count": iou25,
        "iou_at_0_50_count": iou50,
        "iou_at_0_25_recall": iou25 / visible_frames_with_gt_bbox if visible_frames_with_gt_bbox else 0.0,
        "iou_at_0_50_recall": iou50 / visible_frames_with_gt_bbox if visible_frames_with_gt_bbox else 0.0,
    }


summary = {"arms": []}
for arm_id, summary_json in arms:
    pack = json.loads(summary_json.read_text())
    arm = {
        "arm_id": arm_id,
        "summary_json": str(summary_json),
        "preset": pack.get("preset", ""),
        "visible_recall_mean": pack["visible_recall_stats"]["mean"],
        "visible_recall_min": pack["visible_recall_stats"]["min"],
        "visible_recall_max": pack["visible_recall_stats"]["max"],
        "longest_visible_miss_mean": pack["longest_visible_miss_stats"]["mean"],
        "clips": [],
        "totals": {
            "visible_hits": 0,
            "visible_misses": 0,
            "occluded_false_positive_frames": 0,
            "out_of_frame_false_positive_frames": 0,
            "non_visible_labeled_frames": 0,
            "visible_frames_with_gt_bbox": 0,
            "visible_hits_with_gt_bbox": 0,
            "iou_at_0_25_count": 0,
            "iou_at_0_50_count": 0,
        },
    }
    for clip in pack["clips"]:
        metrics = report_metrics(Path(clip["gt_eval_report_json"]))
        row = {
            "clip_id": clip["clip_id"],
            "visible_recall": clip["visible_recall"],
            "visible_hits": clip["visible_hits"],
            "visible_misses": clip["visible_misses"],
            "longest_visible_miss_streak_labeled_frames": clip[
                "longest_visible_miss_streak_labeled_frames"
            ],
            **metrics,
        }
        arm["clips"].append(row)
        arm["totals"]["visible_hits"] += int(row["visible_hits"])
        arm["totals"]["visible_misses"] += int(row["visible_misses"])
        arm["totals"]["occluded_false_positive_frames"] += int(row["occluded_false_positive_frames"])
        arm["totals"]["out_of_frame_false_positive_frames"] += int(row["out_of_frame_false_positive_frames"])
        arm["totals"]["non_visible_labeled_frames"] += int(row["non_visible_labeled_frames"])
        arm["totals"]["visible_frames_with_gt_bbox"] += int(row["visible_frames_with_gt_bbox"])
        arm["totals"]["visible_hits_with_gt_bbox"] += int(row["visible_hits_with_gt_bbox"])
        arm["totals"]["iou_at_0_25_count"] += int(row["iou_at_0_25_count"])
        arm["totals"]["iou_at_0_50_count"] += int(row["iou_at_0_50_count"])
    denom = arm["totals"]["visible_hits"] + arm["totals"]["visible_misses"]
    arm["micro_visible_recall"] = arm["totals"]["visible_hits"] / denom if denom else 0.0
    bbox_denom = arm["totals"]["visible_frames_with_gt_bbox"]
    arm["micro_iou_at_0_25_recall"] = arm["totals"]["iou_at_0_25_count"] / bbox_denom if bbox_denom else 0.0
    arm["micro_iou_at_0_50_recall"] = arm["totals"]["iou_at_0_50_count"] / bbox_denom if bbox_denom else 0.0
    summary["arms"].append(arm)

out_json = ab_root / "resolution_ab_summary.json"
out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

lines = ["# High-Res Smoke Resolution A/B", ""]
lines.append("| Arm | Loose mean recall | Loose micro recall | IoU@0.25 recall | IoU@0.50 recall | OOF FP | Occluded FP | Longest miss mean |")
lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
for arm in summary["arms"]:
    totals = arm["totals"]
    lines.append(
        "| {arm_id} | {mean:.3f} | {micro:.3f} | {iou25:.3f} | {iou50:.3f} | {oof} | {occ} | {miss:.2f} |".format(
            arm_id=arm["arm_id"],
            mean=arm["visible_recall_mean"],
            micro=arm["micro_visible_recall"],
            iou25=arm["micro_iou_at_0_25_recall"],
            iou50=arm["micro_iou_at_0_50_recall"],
            oof=totals["out_of_frame_false_positive_frames"],
            occ=totals["occluded_false_positive_frames"],
            miss=arm["longest_visible_miss_mean"],
        )
    )
lines.append("")
lines.append("## Per Clip")
for arm in summary["arms"]:
    lines.append("")
    lines.append(f"### {arm['arm_id']}")
    lines.append("| Clip | Loose recall | Hits | Misses | IoU@0.25 | IoU@0.50 | OOF FP | Occluded FP | Longest miss |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for clip in arm["clips"]:
        lines.append(
            "| {clip_id} | {recall:.3f} | {hits} | {misses} | {iou25:.3f} | {iou50:.3f} | {oof} | {occ} | {longest} |".format(
                clip_id=clip["clip_id"],
                recall=clip["visible_recall"],
                hits=clip["visible_hits"],
                misses=clip["visible_misses"],
                iou25=clip["iou_at_0_25_recall"],
                iou50=clip["iou_at_0_50_recall"],
                oof=clip["out_of_frame_false_positive_frames"],
                occ=clip["occluded_false_positive_frames"],
                longest=clip["longest_visible_miss_streak_labeled_frames"],
            )
        )

out_md = ab_root / "resolution_ab_summary.md"
out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Saved A/B summary: {out_json}")
print(f"Saved A/B report: {out_md}")
PY
}

RUN_ROOT_1080P_2X3="${WORKSPACE_ROOT}/data_output/ball_track_v2_runs/highres_smoke_resolution_ab_phase2g_1080p_2x3_2026_06_28"
RUN_ROOT_1080P_4X8="${WORKSPACE_ROOT}/data_output/ball_track_v2_runs/highres_smoke_resolution_ab_phase2g_1080p_4x8_2026_06_28"
RUN_ROOT_4K_4X8="${WORKSPACE_ROOT}/data_output/ball_track_v2_runs/highres_smoke_phase2g_2026_06_28"

TAG_1080P_2X3="resolution_ab_phase2g_1080p_2x3"
TAG_1080P_4X8="resolution_ab_phase2g_1080p_4x8"
TAG_4K_4X8="highres_finer_tiling_4x8_phase2g"

ensure_1080p_clips
scale_1080p_labels

run_arm "1080p_2x3_phase2g" "${VIDEO_ROOT_1080P}" "${RUN_ROOT_1080P_2X3}" "${TAG_1080P_2X3}" "${CONFIG_2X3}"
run_arm "1080p_4x8_phase2g" "${VIDEO_ROOT_1080P}" "${RUN_ROOT_1080P_4X8}" "${TAG_1080P_4X8}" "${CONFIG_4X8}"

eval_arm "${SCALED_GT_1080P}/manifest.json" "${RUN_ROOT_1080P_2X3}" "${TAG_1080P_2X3}" "${AB_ROOT}/gt_1080p_2x3"
eval_arm "${SCALED_GT_1080P}/manifest.json" "${RUN_ROOT_1080P_4X8}" "${TAG_1080P_4X8}" "${AB_ROOT}/gt_1080p_4x8"
eval_arm "${SOURCE_GT_4K}" "${RUN_ROOT_4K_4X8}" "${TAG_4K_4X8}" "${AB_ROOT}/gt_4k_4x8"

write_ab_summary

echo "Done: ${AB_ROOT}"
