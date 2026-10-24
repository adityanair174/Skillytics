"""A/B two BallTrackV2 configs on paired_benchmark_v2 with the production post-filter stack.

Both variants run with the same code, weights and clips; only the tracker config differs. Each run's
detections go through the production post stack before scoring (static-object filter, the
human-confirmed static locations for that clip, short-excursion filter), as in
``BALL_TRACKER_PHASE2I_PROMOTION_2026_07_04.md``, then are scored against the corrected GT labels.
Reports visible (loose) recall, position-aware hits (IoU >= 0.25 on GT-boxed frames), the reported
ball's centre distance from the labelled one on those frames (in ball widths: the labelled box's
mean side) and non-visible false-positive frames, per clip and in total, with candidate-minus-baseline
deltas.

Usage (from the repo root; keep the Mac awake):
  DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=product_pipeline/src \\
  caffeinate -i .vision/bin/python -m product_pipeline.research.ab_ball_track_v2_paired_benchmark \\
    --baseline-config product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json \\
    --candidate-config product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.json \\
    --output-root data_output/ball_track_v2_runs/ab_static_spots_2026_10_11
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from product_pipeline.ball_static_object_filter import (
    filter_coco_detections,
    filter_confirmed_static_locations,
    filter_track_excursions,
)
from product_pipeline.research.evaluate_ball_track_v2_gt import _stats, evaluate_run

DATA = Path("/Users/adityanair/Dev/skillytics")
VARIANTS = ("baseline", "candidate")


def post_stack(coco: Dict[str, Any], clip: str, classifications: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    filtered, _ = filter_coco_detections(coco)
    spots = [tuple(c["center_xy"]) for c in classifications if c.get("clip") == clip and c.get("verdict") == "not_ball"]
    if spots:
        filtered, _ = filter_confirmed_static_locations(filtered, spots)
    filtered, _ = filter_track_excursions(filtered)
    return filtered


def run_variant(
    video: Path, weights: Path, config: Path, out_dir: Path, tag: str, extra_args: Sequence[str] = ()
) -> None:
    coco = out_dir / f"detections_coco_{tag}.json"
    if coco.exists():
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "product_pipeline.research.run_ball_track_v2",
        "--input-video",
        str(video),
        "--weights",
        str(weights),
        "--config-json",
        str(config),
        "--output-dir",
        str(out_dir),
        "--run-tag",
        tag,
        "--no-annotated-video",
        *extra_args,
    ]
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1")
    subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def candidate_seed_args(
    clip: str, spots_dir: Path, guard_dir: Path | None, confirm_frames: int | None = None
) -> Tuple[List[str], Any]:
    """run_ball_track_v2 arguments handing the candidate its clip's static spots, and what it was handed.
    With pitch guard masks, a clip without one (no calibration: the night clips) is handed nothing, since
    nothing can show its spots lie off the pitch. With `confirm_frames` the spots are only watched over the
    clip's first frames until confirmed (no calibration needed)."""
    spots = spots_dir / f"{clip}.json"
    if not spots.exists():
        return [], False
    if confirm_frames:
        confirm = ["--warm-up-confirm-frames", str(int(confirm_frames))]
        if guard_dir is not None:
            raise ValueError("Hand the candidate its spots through one guard at a time")
        return ["--seed-static-spots", str(spots), *confirm], f"provisional for {int(confirm_frames)} frames"
    if guard_dir is None:
        return ["--seed-static-spots", str(spots)], True
    guard = guard_dir / f"{clip}.npz"
    if not guard.exists():
        return [], "no pitch guard mask: nothing handed over"
    return ["--seed-static-spots", str(spots), "--warm-up-pitch-guard-mask", str(guard)], "pitch guarded"


def score(report: Dict[str, Any]) -> Dict[str, int]:
    visible = report["visible_frame_metrics"]
    non_visible = report["non_visible_frame_metrics"]
    bbox = report["bbox_metrics"]
    return {
        "visible_labeled": int(visible["visible_labeled_frames"]),
        "visible_hits": int(visible["visible_hits"]),
        "boxed_frames": int(bbox["visible_frames_with_gt_bbox"]),
        "boxed_hits": int(bbox["visible_hits_with_gt_bbox"]),
        "iou_0_25_hits": int(bbox["iou_at_0_25_count"]),
        "centre_within_1_bw": int(bbox["centre_within_1_ball_width_count"]),
        "centre_within_2_bw": int(bbox["centre_within_2_ball_widths_count"]),
        "centre_beyond_5_bw": int(bbox["centre_beyond_5_ball_widths_count"]),
        "non_visible_labeled": int(non_visible["non_visible_labeled_frames"]),
        "non_visible_fp_frames": int(non_visible["non_visible_false_positive_frames"]),
    }


def _totals(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    totals: Dict[str, Dict[str, Any]] = {v: {k: sum(r[v][k] for r in rows) for k in rows[0][v]} for v in VARIANTS}
    for t in totals.values():
        t["visible_recall"] = round(t["visible_hits"] / max(t["visible_labeled"], 1), 4)
        t["iou_0_25_recall"] = round(t["iou_0_25_hits"] / max(t["boxed_frames"], 1), 4)
    return totals


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline-config", type=Path, required=True)
    parser.add_argument("--candidate-config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("models/ball-rfdetr-base-phase2i.pth"))
    parser.add_argument("--video-root", type=Path, default=DATA / "data/test_videos/paired_benchmark_v2")
    parser.add_argument(
        "--gt-root", type=Path, default=DATA / "data_output/ball_track_v2_gt/paired_benchmark_v2/gt_labels"
    )
    parser.add_argument(
        "--classifications",
        type=Path,
        default=Path("product_pipeline/samples/static_object_classifications.paired_benchmark_v2.json"),
    )
    parser.add_argument("--clip", action="append", default=None, help="Restrict to clip ids (repeatable).")
    parser.add_argument(
        "--candidate-field-of-play-masks",
        type=Path,
        default=None,
        help=(
            "Folder of <clip>.npz masks (research.build_field_of_play_mask) for a candidate config that enables "
            "the field-of-play filter; clips without a mask run the candidate with the filter off."
        ),
    )
    parser.add_argument(
        "--field-of-play-masks",
        type=Path,
        default=None,
        help="Like --candidate-field-of-play-masks, for both variants (when both configs enable the filter).",
    )
    parser.add_argument(
        "--candidate-compute-profile",
        default=None,
        help="Run the candidate with this compute profile (e.g. gpu); the baseline keeps the standard one.",
    )
    parser.add_argument(
        "--candidate-static-spots",
        type=Path,
        default=None,
        help=(
            "Folder of <clip>.json static spots (ball_sweep_budget survey) handed to the candidate's tracker at "
            "the clip's first frame (BALL_WARMUP_SPOTS_2026_10.md); clips without one start without."
        ),
    )
    parser.add_argument(
        "--candidate-pitch-guard-masks",
        type=Path,
        default=None,
        help=(
            "Folder of <clip>.npz pitch-plus-margin masks (build_field_of_play_mask --margin-m 0.5): the candidate "
            "is handed only the static spots outside its clip's mask, and nothing on a clip without one."
        ),
    )
    parser.add_argument(
        "--candidate-confirm-frames",
        type=int,
        default=None,
        help=(
            "The static spots handed to the candidate stay provisional over its clip's first frames: watched, "
            "released if they wander past 6 px, confirmed after this many frames if not."
        ),
    )
    args = parser.parse_args(argv)

    classifications = json.loads(args.classifications.read_text())["classifications"]
    clips = args.clip or sorted(p.stem for p in args.video_root.glob("*.mp4"))
    configs = {"baseline": args.baseline_config, "candidate": args.candidate_config}
    rows: List[Dict[str, Any]] = []
    centre_errors: Dict[str, List[float]] = {variant: [] for variant in VARIANTS}
    for clip in clips:
        gt = args.gt_root / f"{clip}.gt.json"
        row: Dict[str, Any] = {"clip": clip}
        for variant in VARIANTS:
            out_dir = args.output_root / variant / clip
            extra: List[str] = []
            masks = args.field_of_play_masks or (args.candidate_field_of_play_masks if variant == "candidate" else None)
            if masks is not None:
                mask = masks / f"{clip}.npz"
                extra = (
                    ["--field-of-play-mask", str(mask)]
                    if mask.exists()
                    else ["--config-override", "field_of_play_filter_enabled=false"]
                )
                row[f"{variant}_field_of_play"] = mask.exists()
            if variant == "candidate" and args.candidate_compute_profile:
                extra += ["--compute-profile", str(args.candidate_compute_profile)]
            if variant == "candidate" and args.candidate_static_spots is not None:
                seed_args, row["candidate_static_spots"] = candidate_seed_args(
                    clip, args.candidate_static_spots, args.candidate_pitch_guard_masks, args.candidate_confirm_frames
                )
                extra += seed_args
            run_variant(args.video_root / f"{clip}.mp4", args.weights, configs[variant], out_dir, variant, extra)
            coco = json.loads((out_dir / f"detections_coco_{variant}.json").read_text())
            post = out_dir / f"detections_coco_{variant}.post.json"
            post.write_text(json.dumps(post_stack(coco, clip, classifications)))
            report = evaluate_run(out_dir / f"detections_meta_{variant}.json", post, gt)
            (out_dir / f"gt_report_{variant}.json").write_text(json.dumps(report, indent=1, default=str))
            row[variant] = score(report)
            centre_errors[variant].extend(report["bbox_metrics"]["centre_errors_ball_widths"])
        rows.append(row)
        print(json.dumps(row), flush=True)

    totals = _totals(rows)
    # Per camera as well as pooled: a change can cost one camera what it gives the other (ADR-0004).
    cameras = sorted({r["clip"].rsplit("_", 1)[-1] for r in rows if r["clip"].rsplit("_", 1)[-1].startswith("cam")})
    per_camera = {camera: _totals([r for r in rows if r["clip"].endswith(f"_{camera}")]) for camera in cameras}
    summary = {
        "baseline_config": str(args.baseline_config),
        "candidate_config": str(args.candidate_config),
        "weights": str(args.weights),
        "post_stack": ["static_object_filter", "confirmed_static_locations", "track_excursions"],
        "per_clip": rows,
        "totals": totals,
        "per_camera": {
            camera: {
                **t,
                "delta_candidate_minus_baseline": {
                    k: round(t["candidate"][k] - t["baseline"][k], 4) for k in t["baseline"]
                },
            }
            for camera, t in per_camera.items()
        },
        "centre_error_ball_widths_pooled": {variant: _stats(centre_errors[variant]) for variant in VARIANTS},
        "delta_candidate_minus_baseline": {
            k: round(totals["candidate"][k] - totals["baseline"][k], 4) for k in totals["baseline"]
        },
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "ab_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(
        json.dumps(
            {"totals": totals, "delta": summary["delta_candidate_minus_baseline"], "per_camera": summary["per_camera"]},
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
