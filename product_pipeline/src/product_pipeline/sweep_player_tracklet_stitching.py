from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from product_pipeline.compare_player_tracking_gt_pack_summaries import compare_gt_pack_summaries
from product_pipeline.evaluate_player_tracking_gt_pack import evaluate_gt_pack
from product_pipeline.stitch_player_tracklets import (
    StitchSettings,
    build_tracklet_appearance_features,
    stitch_player_tracks_json,
)


def _parse_float_list(raw: str) -> List[float]:
    return [float(part.strip()) for part in str(raw).split(",") if part.strip()]


def _parse_int_list(raw: str) -> List[int]:
    return [int(part.strip()) for part in str(raw).split(",") if part.strip()]


def _parse_optional_float_list(raw: str | None) -> List[Optional[float]]:
    if raw is None or not str(raw).strip():
        return [None]
    return [float(part.strip()) for part in str(raw).split(",") if part.strip()]


def _load_manifest(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload.get("clips"), list):
        raise ValueError(f"Manifest must contain a clips list: {path}")
    return payload


def _settings_grid(
    *,
    max_gap_frames: Sequence[int],
    max_center_distances_px: Sequence[float],
    max_size_ratios: Sequence[float],
    min_tracklet_frames: Sequence[int],
    max_appearance_distances: Sequence[Optional[float]],
    appearance_weights: Sequence[float],
) -> List[StitchSettings]:
    out: List[StitchSettings] = []
    for gap in max_gap_frames:
        for dist in max_center_distances_px:
            for size_ratio in max_size_ratios:
                for min_frames in min_tracklet_frames:
                    for app_dist in max_appearance_distances:
                        for app_weight in appearance_weights:
                            out.append(
                                StitchSettings(
                                    max_gap_frames=int(gap),
                                    max_center_distance_px=float(dist),
                                    max_size_ratio=float(size_ratio),
                                    min_tracklet_frames=int(min_frames),
                                    max_appearance_distance=app_dist,
                                    appearance_weight=float(app_weight),
                                )
                            )
                        if app_dist is None:
                            break
    return out


def _resolve_path(raw_value: Any, *, manifest_dir: Path) -> Path:
    raw = str(raw_value or "").strip()
    if not raw:
        return Path("")
    path = Path(raw)
    if path.is_absolute():
        return path
    if path.exists():
        return path
    candidate = manifest_dir / path
    if candidate.exists():
        return candidate
    return path


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _clip_video_path(clip: Dict[str, Any], source_payload: Dict[str, Any], manifest_dir: Path) -> Path:
    candidates = [
        clip.get("video"),
        source_payload.get("video_meta", {}).get("source_path"),
        source_payload.get("video_meta", {}).get("video_path"),
    ]
    for candidate in candidates:
        path = _resolve_path(candidate, manifest_dir=manifest_dir)
        if path.is_file():
            return path
    return Path("")


def _appearance_features_for_clip(
    *,
    source_json: Path,
    clip: Dict[str, Any],
    manifest_dir: Path,
    samples_per_tracklet: int,
    cache: Dict[tuple[str, str, int], Dict[int, Any]],
) -> Dict[int, Any]:
    source_payload = _load_json(source_json)
    video_path = _clip_video_path(clip, source_payload, manifest_dir)
    if not video_path.is_file():
        raise FileNotFoundError(
            f"Could not resolve video for appearance-aware stitching: {clip.get('clip_id')}"
        )
    key = (str(source_json), str(video_path), int(samples_per_tracklet))
    if key not in cache:
        cache[key] = build_tracklet_appearance_features(
            source_payload,
            video_path,
            samples_per_tracklet=int(samples_per_tracklet),
        )
    return cache[key]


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


def sweep_tracklet_stitching(
    *,
    manifest_json: Path,
    out_dir: Path,
    max_gap_frames: Sequence[int],
    max_center_distances_px: Sequence[float],
    max_size_ratios: Sequence[float],
    min_tracklet_frames: Sequence[int],
    max_appearance_distances: Sequence[Optional[float]] = (None,),
    appearance_weights: Sequence[float] = (0.5,),
    appearance_samples_per_tracklet: int = 8,
    baseline_summary_json: Optional[Path] = None,
) -> Dict[str, Any]:
    manifest = _load_manifest(manifest_json)
    manifest_dir = manifest_json.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    if baseline_summary_json is not None and not baseline_summary_json.exists():
        raise FileNotFoundError(f"Baseline summary not found: {baseline_summary_json}")

    results: List[Dict[str, Any]] = []
    appearance_cache: Dict[tuple[str, str, int], Dict[int, Any]] = {}
    for settings in _settings_grid(
        max_gap_frames=max_gap_frames,
        max_center_distances_px=max_center_distances_px,
        max_size_ratios=max_size_ratios,
        min_tracklet_frames=min_tracklet_frames,
        max_appearance_distances=max_appearance_distances,
        appearance_weights=appearance_weights,
    ):
        variant_slug = settings.slug()
        variant_dir = out_dir / variant_slug
        variant_dir.mkdir(parents=True, exist_ok=True)
        candidate_manifest = copy.deepcopy(manifest)
        candidate_manifest["candidate_id"] = f"tracklet_stitch_{variant_slug}"
        candidate_manifest["source_manifest_json"] = str(manifest_json)
        candidate_manifest["tracklet_stitching_settings"] = settings.as_dict()
        merge_count = 0
        remapped_count = 0

        for clip in candidate_manifest.get("clips", []):
            clip_id = str(clip.get("clip_id", "unknown"))
            source_json = Path(str(clip.get("detections_json", "")))
            out_json = variant_dir / "detections" / f"{clip_id}.tracks.json"
            appearance_features = None
            if settings.max_appearance_distance is not None:
                appearance_features = _appearance_features_for_clip(
                    source_json=source_json,
                    clip=clip,
                    manifest_dir=manifest_dir,
                    samples_per_tracklet=int(appearance_samples_per_tracklet),
                    cache=appearance_cache,
                )
            stitched = stitch_player_tracks_json(
                source_json=source_json,
                out_json=out_json,
                settings=settings,
                appearance_features=appearance_features,
            )
            info = stitched.get("tracklet_stitching", {})
            merge_count += int(info.get("accepted_merge_count", 0))
            remapped_count += int(info.get("remapped_detection_count", 0))
            clip["source_detections_json"] = str(source_json)
            clip["detections_json"] = str(out_json)
            clip["gt_eval_report_json"] = str(variant_dir / "reports" / f"{clip_id}.report.json")

        candidate_manifest["tracklet_stitching_counts"] = {
            "accepted_merge_count": int(merge_count),
            "remapped_detection_count": int(remapped_count),
        }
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
                "manifest_json": str(variant_manifest_json),
                "summary_json": str(summary_json),
                "comparison_json": str(comparison_json) if comparison_json else None,
                "comparison_decision": decision,
                "accepted_merge_count": int(merge_count),
                "remapped_detection_count": int(remapped_count),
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
        "baseline_summary_json": str(baseline_summary_json) if baseline_summary_json else None,
        "appearance_samples_per_tracklet": int(appearance_samples_per_tracklet),
        "variant_count": int(len(results)),
        "results": results,
    }
    (out_dir / "tracklet_stitching_sweep_summary.json").write_text(
        json.dumps(sweep_summary, indent=2),
        encoding="utf-8",
    )
    return sweep_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sweep offline player tracklet stitching settings.")
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-gap-frames", default="15,30,60")
    parser.add_argument("--max-center-distances-px", default="80,120,180")
    parser.add_argument("--max-size-ratios", default="1.5,2.0")
    parser.add_argument("--min-tracklet-frames", default="1,3")
    parser.add_argument("--max-appearance-distances", default=None)
    parser.add_argument("--appearance-weights", default="0.5")
    parser.add_argument("--appearance-samples-per-tracklet", type=int, default=8)
    parser.add_argument("--baseline-summary-json", type=Path, default=None)
    return parser


def _print_summary(summary: Dict[str, Any]) -> None:
    print("== Player Tracklet Stitching Sweep ==")
    print(f"variants={summary['variant_count']} out_dir={summary['out_dir']}")
    for row in summary["results"][:10]:
        print(
            f"{row['variant_id']}: recall={row['recall_mean']:.3f} "
            f"precision={row['precision_mean']:.3f} idf1={row['idf1_approx_mean']:.3f} "
            f"id_switches={row['id_switches_mean']:.1f} merges={row['accepted_merge_count']}"
        )
    print(f"Saved summary: {Path(summary['out_dir']) / 'tracklet_stitching_sweep_summary.json'}")


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary = sweep_tracklet_stitching(
        manifest_json=args.manifest_json,
        out_dir=args.out_dir,
        max_gap_frames=_parse_int_list(args.max_gap_frames),
        max_center_distances_px=_parse_float_list(args.max_center_distances_px),
        max_size_ratios=_parse_float_list(args.max_size_ratios),
        min_tracklet_frames=_parse_int_list(args.min_tracklet_frames),
        max_appearance_distances=_parse_optional_float_list(args.max_appearance_distances),
        appearance_weights=_parse_float_list(args.appearance_weights),
        appearance_samples_per_tracklet=int(args.appearance_samples_per_tracklet),
        baseline_summary_json=args.baseline_summary_json,
    )
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
