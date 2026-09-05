from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from product_pipeline.evaluate_player_tracking_gt_pack import evaluate_gt_pack
from product_pipeline.research.compare_player_tracking_gt_pack_summaries import compare_gt_pack_summaries
from product_pipeline.research.retrack_player_candidates import TrackerSettings, retrack_candidates_json


def _parse_float_list(raw: str) -> List[float]:
    return [float(part.strip()) for part in str(raw).split(",") if part.strip()]


def _parse_int_list(raw: str) -> List[int]:
    return [int(part.strip()) for part in str(raw).split(",") if part.strip()]


def _load_manifest(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload.get("clips"), list):
        raise ValueError(f"Manifest must contain a clips list: {path}")
    return payload


def _settings_grid(
    *,
    activation_thresholds: Sequence[float],
    high_conf_thresholds: Sequence[float],
    lost_buffers: Sequence[int],
    minimum_consecutive_frames: Sequence[int],
    minimum_iou_thresholds: Sequence[float],
) -> List[TrackerSettings]:
    out: List[TrackerSettings] = []
    for activation in activation_thresholds:
        for high_conf in high_conf_thresholds:
            for lost_buffer in lost_buffers:
                for min_consecutive in minimum_consecutive_frames:
                    for min_iou in minimum_iou_thresholds:
                        out.append(
                            TrackerSettings(
                                activation_threshold=float(activation),
                                high_conf_threshold=float(high_conf),
                                lost_buffer=int(lost_buffer),
                                minimum_consecutive_frames=int(min_consecutive),
                                minimum_iou_threshold=float(min_iou),
                            )
                        )
    return out


def _metric_row(summary: Dict[str, Any]) -> Dict[str, Any]:
    gate = summary.get("promotion_gate", {})
    observed = gate.get("observed", {})
    clips = [clip for clip in summary.get("clips", []) if clip.get("status") == "evaluated"]
    return {
        "recall_mean": float(observed.get("recall_mean", 0.0)),
        "precision_mean": float(observed.get("precision_mean", 0.0)),
        "idf1_approx_mean": float(observed.get("idf1_approx_mean", 0.0)),
        "id_switches_mean": float(observed.get("id_switches_mean", 0.0)),
        "false_positives": int(sum(int(clip.get("false_positives", 0)) for clip in clips)),
        "false_negatives": int(sum(int(clip.get("false_negatives", 0)) for clip in clips)),
        "promotion_gate_status": str(gate.get("status", "unknown")),
        "promotion_gate_failures": list(gate.get("failures", [])),
    }


def sweep_tracker_candidates(
    *,
    manifest_json: Path,
    out_dir: Path,
    activation_thresholds: Sequence[float],
    high_conf_thresholds: Sequence[float],
    lost_buffers: Sequence[int],
    minimum_consecutive_frames: Sequence[int],
    minimum_iou_thresholds: Sequence[float],
    score_min: Optional[float] = None,
    baseline_summary_json: Optional[Path] = None,
) -> Dict[str, Any]:
    manifest = _load_manifest(manifest_json)
    out_dir.mkdir(parents=True, exist_ok=True)
    if baseline_summary_json is not None and not baseline_summary_json.exists():
        raise FileNotFoundError(f"Baseline summary not found: {baseline_summary_json}")

    results: List[Dict[str, Any]] = []
    for settings in _settings_grid(
        activation_thresholds=activation_thresholds,
        high_conf_thresholds=high_conf_thresholds,
        lost_buffers=lost_buffers,
        minimum_consecutive_frames=minimum_consecutive_frames,
        minimum_iou_thresholds=minimum_iou_thresholds,
    ):
        variant_slug = settings.slug() + (f"_score{str(score_min).replace('.', 'p')}" if score_min else "")
        variant_dir = out_dir / variant_slug
        variant_dir.mkdir(parents=True, exist_ok=True)
        candidate_manifest = copy.deepcopy(manifest)
        candidate_manifest["candidate_id"] = f"bytetrack_{variant_slug}"
        candidate_manifest["source_manifest_json"] = str(manifest_json)
        candidate_manifest["tracker_settings"] = settings.as_dict()
        candidate_manifest["score_min"] = float(score_min) if score_min is not None else None

        for clip in candidate_manifest.get("clips", []):
            clip_id = str(clip.get("clip_id", "unknown"))
            source_json = Path(str(clip.get("detections_json", "")))
            out_json = variant_dir / "detections" / f"{clip_id}.tracks.json"
            retrack_candidates_json(
                source_json=source_json,
                out_json=out_json,
                settings=settings,
                class_filter=("person",),
                score_min=score_min,
            )
            clip["source_detections_json"] = str(source_json)
            clip["detections_json"] = str(out_json)
            clip["gt_eval_report_json"] = str(variant_dir / "reports" / f"{clip_id}.report.json")

        variant_manifest_json = variant_dir / "manifest.json"
        variant_manifest_json.write_text(json.dumps(candidate_manifest, indent=2), encoding="utf-8")
        summary = evaluate_gt_pack(variant_manifest_json)
        summary_json = variant_dir / "player_tracking_gt_pack_summary.json"
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        comparison_json = None
        decision = None
        if baseline_summary_json is not None:
            comparison = compare_gt_pack_summaries(
                baseline_summary_json=baseline_summary_json,
                candidate_summary_json=summary_json,
            )
            comparison_json = variant_dir / "candidate_vs_baseline.json"
            comparison_json.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
            decision = comparison.get("decision")

        results.append(
            {
                "variant_id": variant_slug,
                "settings": settings.as_dict(),
                "score_min": float(score_min) if score_min is not None else None,
                "manifest_json": str(variant_manifest_json),
                "summary_json": str(summary_json),
                "comparison_json": str(comparison_json) if comparison_json is not None else None,
                "comparison_decision": decision,
                **_metric_row(summary),
            }
        )

    results.sort(
        key=lambda row: (
            -float(row["idf1_approx_mean"]),
            float(row["id_switches_mean"]),
            -float(row["recall_mean"]),
            -float(row["precision_mean"]),
        )
    )
    sweep_summary = {
        "manifest_json": str(manifest_json),
        "out_dir": str(out_dir),
        "baseline_summary_json": str(baseline_summary_json) if baseline_summary_json is not None else None,
        "variant_count": int(len(results)),
        "results": results,
    }
    (out_dir / "tracker_candidate_sweep_summary.json").write_text(
        json.dumps(sweep_summary, indent=2),
        encoding="utf-8",
    )
    return sweep_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sweep ByteTrack settings over cached player candidates.")
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--activation-thresholds", default="0.45,0.5")
    parser.add_argument("--high-conf-thresholds", default="0.5,0.55")
    parser.add_argument("--lost-buffers", default="60,90,150")
    parser.add_argument("--minimum-consecutive-frames", default="1,2")
    parser.add_argument("--minimum-iou-thresholds", default="0.05,0.1,0.2")
    parser.add_argument("--score-min", type=float, default=None)
    parser.add_argument("--baseline-summary-json", type=Path, default=None)
    return parser


def _print_summary(summary: Dict[str, Any]) -> None:
    print("== Player Tracker Candidate Sweep ==")
    print(f"variants={summary['variant_count']} out_dir={summary['out_dir']}")
    for row in summary["results"][:10]:
        print(
            f"{row['variant_id']}: recall={row['recall_mean']:.3f} "
            f"precision={row['precision_mean']:.3f} idf1={row['idf1_approx_mean']:.3f} "
            f"id_switches={row['id_switches_mean']:.1f} decision={row['comparison_decision']}"
        )
    print(f"Saved summary: {Path(summary['out_dir']) / 'tracker_candidate_sweep_summary.json'}")


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary = sweep_tracker_candidates(
        manifest_json=args.manifest_json,
        out_dir=args.out_dir,
        activation_thresholds=_parse_float_list(args.activation_thresholds),
        high_conf_thresholds=_parse_float_list(args.high_conf_thresholds),
        lost_buffers=_parse_int_list(args.lost_buffers),
        minimum_consecutive_frames=_parse_int_list(args.minimum_consecutive_frames),
        minimum_iou_thresholds=_parse_float_list(args.minimum_iou_thresholds),
        score_min=args.score_min,
        baseline_summary_json=args.baseline_summary_json,
    )
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
