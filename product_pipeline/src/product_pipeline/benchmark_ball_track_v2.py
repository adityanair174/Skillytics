from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Tuple


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _stats(values: Iterable[float]) -> Dict[str, float]:
    seq = sorted(float(v) for v in values)
    if not seq:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p10": 0.0,
            "p90": 0.0,
        }

    n = len(seq)

    def pct(p: float) -> float:
        idx = int(round((n - 1) * p))
        idx = max(0, min(n - 1, idx))
        return float(seq[idx])

    return {
        "count": int(n),
        "mean": float(sum(seq) / n),
        "median": float(median(seq)),
        "min": float(seq[0]),
        "max": float(seq[-1]),
        "p10": pct(0.10),
        "p90": pct(0.90),
    }


def _run_lengths(flags: List[bool], present: bool) -> List[int]:
    out: List[int] = []
    run = 0
    for flag in flags:
        if bool(flag) is bool(present):
            run += 1
            continue
        if run > 0:
            out.append(int(run))
        run = 0
    if run > 0:
        out.append(int(run))
    return out


def summarize_run(meta_json: Path, coco_json: Path) -> Dict[str, Any]:
    with meta_json.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    with coco_json.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    images = sorted(
        coco.get("images", []),
        key=lambda im: (_safe_int(im.get("frame_index"), _safe_int(im.get("id"), 0)), _safe_int(im.get("id"), 0)),
    )
    anns = list(coco.get("annotations", []))
    image_id_to_frame_index = {
        _safe_int(im.get("id")): _safe_int(im.get("frame_index"), _safe_int(im.get("id"), 0) - 1) for im in images
    }

    present_frame_indices = {
        image_id_to_frame_index[_safe_int(ann.get("image_id"))]
        for ann in anns
        if _safe_int(ann.get("image_id")) in image_id_to_frame_index
    }
    detection_frame_indices = {
        image_id_to_frame_index[_safe_int(ann.get("image_id"))]
        for ann in anns
        if _safe_int(ann.get("image_id")) in image_id_to_frame_index and ann.get("source") == "detection"
    }
    prediction_frame_indices = {
        image_id_to_frame_index[_safe_int(ann.get("image_id"))]
        for ann in anns
        if _safe_int(ann.get("image_id")) in image_id_to_frame_index and ann.get("source") == "prediction"
    }

    ordered_frame_indices = [
        _safe_int(im.get("frame_index"), _safe_int(im.get("id"), 0) - 1) for im in images
    ]
    present_flags = [frame_idx in present_frame_indices for frame_idx in ordered_frame_indices]
    detection_flags = [frame_idx in detection_frame_indices for frame_idx in ordered_frame_indices]
    prediction_flags = [frame_idx in prediction_frame_indices for frame_idx in ordered_frame_indices]

    ball_streaks = _run_lengths(present_flags, True)
    no_ball_gaps = _run_lengths(present_flags, False)
    detection_streaks = _run_lengths(detection_flags, True)
    prediction_streaks = _run_lengths(prediction_flags, True)

    mode_counts = Counter(str(ann.get("mode", "unknown")) for ann in anns)
    search_mode_counts = Counter(str(ann.get("search_mode", "unknown")) for ann in anns)
    search_scope_counts = Counter(str(ann.get("search_scope", "unknown")) for ann in anns)
    source_counts = Counter(str(ann.get("source", "unknown")) for ann in anns)
    track_lengths = Counter(_safe_int(ann.get("track_id"), -1) for ann in anns if _safe_int(ann.get("track_id"), -1) >= 0)
    scores = [_safe_float(ann.get("score"), 0.0) for ann in anns]

    fps = _safe_float(meta.get("fps"), 30.0)
    frame_count = len(images)
    frames_with_ball = int(len(present_frame_indices))
    frames_with_detection = int(len(detection_frame_indices))
    frames_with_prediction = int(len(prediction_frame_indices))
    track_length_values = list(track_lengths.values())

    summary = {
        "meta_json": str(meta_json),
        "coco_json": str(coco_json),
        "frame_metrics": {
            "processed_frame_count": int(frame_count),
            "frames_with_ball": frames_with_ball,
            "frames_with_detection": frames_with_detection,
            "frames_with_prediction": frames_with_prediction,
            "coverage_ratio": float(frames_with_ball / frame_count) if frame_count else 0.0,
            "detection_ratio": float(frames_with_detection / frame_count) if frame_count else 0.0,
            "prediction_ratio": float(frames_with_prediction / frame_count) if frame_count else 0.0,
            "prediction_share_of_ball_frames": float(frames_with_prediction / frames_with_ball) if frames_with_ball else 0.0,
        },
        "gap_metrics": {
            "longest_ball_streak_frames": int(max(ball_streaks) if ball_streaks else 0),
            "longest_ball_streak_sec": float((max(ball_streaks) / fps) if ball_streaks else 0.0),
            "longest_no_ball_gap_frames": int(max(no_ball_gaps) if no_ball_gaps else 0),
            "longest_no_ball_gap_sec": float((max(no_ball_gaps) / fps) if no_ball_gaps else 0.0),
            "ball_streak_stats_frames": _stats(ball_streaks),
            "no_ball_gap_stats_frames": _stats(no_ball_gaps),
            "detection_streak_stats_frames": _stats(detection_streaks),
            "prediction_streak_stats_frames": _stats(prediction_streaks),
        },
        "track_metrics": {
            "unique_track_count": int(len(track_lengths)),
            "track_length_stats_frames": _stats(track_length_values),
            "longest_track_frames": int(max(track_length_values) if track_length_values else 0),
        },
        "annotation_metrics": {
            "annotation_count": int(len(anns)),
            "score_stats": _stats(scores),
            "source_counts": dict(source_counts),
            "mode_counts": dict(mode_counts),
            "search_mode_counts": dict(search_mode_counts),
            "search_scope_counts": dict(search_scope_counts),
        },
        "manager_stats": dict(meta.get("manager_stats", {})),
        "config": dict(meta.get("config", {})),
    }
    return summary


def compare_summaries(baseline: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    key_specs: List[Tuple[str, str]] = [
        ("frame_metrics", "frames_with_ball"),
        ("frame_metrics", "frames_with_detection"),
        ("frame_metrics", "frames_with_prediction"),
        ("frame_metrics", "coverage_ratio"),
        ("frame_metrics", "prediction_share_of_ball_frames"),
        ("gap_metrics", "longest_ball_streak_frames"),
        ("gap_metrics", "longest_no_ball_gap_frames"),
        ("track_metrics", "unique_track_count"),
        ("track_metrics", "longest_track_frames"),
    ]
    manager_keys = [
        "global_sweeps",
        "local_searches",
        "expanded_local_searches",
        "reacquire_successes",
        "track_resets",
        "raw_track_resets",
        "net_track_resets",
        "track_rejoins",
        "possession_predictions",
        "full_frame_sweeps",
        "full_frame_reacquire_successes",
        "cold_start_full_frame_hits",
        "fallback_frames",
    ]

    delta: Dict[str, Any] = {"metrics": {}, "manager_stats": {}}
    for section, key in key_specs:
        base_val = _safe_float(baseline.get(section, {}).get(key), 0.0)
        cand_val = _safe_float(candidate.get(section, {}).get(key), 0.0)
        delta["metrics"][f"{section}.{key}"] = {
            "baseline": base_val,
            "candidate": cand_val,
            "delta": cand_val - base_val,
        }

    for key in manager_keys:
        base_val = _safe_float(baseline.get("manager_stats", {}).get(key), 0.0)
        cand_val = _safe_float(candidate.get("manager_stats", {}).get(key), 0.0)
        delta["manager_stats"][key] = {
            "baseline": base_val,
            "candidate": cand_val,
            "delta": cand_val - base_val,
        }
    return delta


def _print_summary(summary: Dict[str, Any]) -> None:
    frames = summary["frame_metrics"]
    gaps = summary["gap_metrics"]
    tracks = summary["track_metrics"]
    anns = summary["annotation_metrics"]
    manager = summary["manager_stats"]

    print("== BallTrackV2 Summary ==")
    print(
        f"coverage={frames['coverage_ratio']:.3f} "
        f"frames_with_ball={frames['frames_with_ball']} "
        f"detections={frames['frames_with_detection']} "
        f"predictions={frames['frames_with_prediction']}"
    )
    print(
        f"longest_ball_streak={gaps['longest_ball_streak_frames']}f "
        f"longest_no_ball_gap={gaps['longest_no_ball_gap_frames']}f "
        f"longest_track={tracks['longest_track_frames']}f"
    )
    print(
        f"track_resets={_safe_int(manager.get('net_track_resets', manager.get('track_resets')))} "
        f"raw_track_resets={_safe_int(manager.get('raw_track_resets', manager.get('track_resets')))} "
        f"track_rejoins={_safe_int(manager.get('track_rejoins'))} "
        f"reacquires={_safe_int(manager.get('reacquire_successes'))} "
        f"expanded_local_searches={_safe_int(manager.get('expanded_local_searches'))} "
        f"full_frame_sweeps={_safe_int(manager.get('full_frame_sweeps'))}"
    )
    print(
        f"mode_counts={anns['mode_counts']} "
        f"search_mode_counts={anns['search_mode_counts']} "
        f"search_scope_counts={anns['search_scope_counts']}"
    )


def _print_delta(delta: Dict[str, Any]) -> None:
    print("== BallTrackV2 Delta ==")
    for metric_key, payload in delta["metrics"].items():
        print(
            f"{metric_key}: {payload['baseline']:.4f} -> {payload['candidate']:.4f} "
            f"({payload['delta']:+.4f})"
        )
    for key, payload in delta["manager_stats"].items():
        print(
            f"manager_stats.{key}: {payload['baseline']:.0f} -> {payload['candidate']:.0f} "
            f"({payload['delta']:+.0f})"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark BallTrackManagerV2 outputs from saved meta/coco JSONs.")
    parser.add_argument("--meta-json", type=Path, required=True, help="Candidate detections_meta_*.json path.")
    parser.add_argument("--coco-json", type=Path, required=True, help="Candidate detections_coco_*.json path.")
    parser.add_argument("--baseline-meta-json", type=Path, default=None, help="Optional baseline detections_meta_*.json path.")
    parser.add_argument("--baseline-coco-json", type=Path, default=None, help="Optional baseline detections_coco_*.json path.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional report output path.")
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.meta_json.exists():
        raise FileNotFoundError(f"Candidate meta JSON not found: {args.meta_json}")
    if not args.coco_json.exists():
        raise FileNotFoundError(f"Candidate COCO JSON not found: {args.coco_json}")

    candidate = summarize_run(args.meta_json, args.coco_json)
    _print_summary(candidate)

    report: Dict[str, Any] = {"candidate": candidate}
    if args.baseline_meta_json or args.baseline_coco_json:
        if args.baseline_meta_json is None or args.baseline_coco_json is None:
            raise ValueError("Both --baseline-meta-json and --baseline-coco-json are required together.")
        if not args.baseline_meta_json.exists():
            raise FileNotFoundError(f"Baseline meta JSON not found: {args.baseline_meta_json}")
        if not args.baseline_coco_json.exists():
            raise FileNotFoundError(f"Baseline COCO JSON not found: {args.baseline_coco_json}")
        baseline = summarize_run(args.baseline_meta_json, args.baseline_coco_json)
        delta = compare_summaries(baseline, candidate)
        _print_delta(delta)
        report["baseline"] = baseline
        report["delta"] = delta

    out_json = args.out_json or args.coco_json.with_suffix(".benchmark_report.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
