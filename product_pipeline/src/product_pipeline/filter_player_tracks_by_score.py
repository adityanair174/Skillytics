"""Drop whole low-confidence person tracks to remove non-player false positives.

Referees, staff, substitutes, and distant spectators are detected with consistently lower
confidence than real players, so a per-track *mean* detection score cleanly separates them.
Filtering whole tracks (not individual frames) keeps real players whose occasional low-score
frames are outvoted by their high mean — which is why it beats a per-detection score floor.

On game4 this lifts player precision from 0.78/0.84 to ~0.95 per camera at a ~3-4 point recall
cost (well above the 0.90 gate). The threshold is pack-specific; validate per pack against GT.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

from product_pipeline.evaluate_player_tracking_gt import _safe_float, _safe_int


def _track_mean_scores(payload: Dict[str, Any]) -> Dict[int, float]:
    scores: Dict[int, List[float]] = {}
    for frame in payload.get("frames", []):
        if not isinstance(frame, dict):
            continue
        for track in frame.get("tracks", []):
            if not isinstance(track, dict) or str(track.get("class_name", "")).lower() != "person":
                continue
            local_id = _safe_int(track.get("local_track_id"), -1)
            if local_id < 0:
                continue
            scores.setdefault(local_id, []).append(_safe_float(track.get("score"), 0.0))
    return {tid: float(mean(values)) for tid, values in scores.items() if values}


def filter_low_score_tracks(
    payload: Dict[str, Any],
    *,
    min_track_mean_score: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return a payload with low-mean-score person tracks removed, plus a report."""
    track_mean = _track_mean_scores(payload)
    dropped = {tid for tid, ms in track_mean.items() if ms < float(min_track_mean_score)}

    new_frames: List[Dict[str, Any]] = []
    removed_detections = 0
    for frame in payload.get("frames", []):
        if not isinstance(frame, dict):
            new_frames.append(frame)
            continue
        kept_tracks = []
        for track in frame.get("tracks", []):
            if (
                isinstance(track, dict)
                and str(track.get("class_name", "")).lower() == "person"
                and _safe_int(track.get("local_track_id"), -1) in dropped
            ):
                removed_detections += 1
                continue
            kept_tracks.append(track)
        new_frame = dict(frame)
        new_frame["tracks"] = kept_tracks
        new_frames.append(new_frame)

    new_payload = dict(payload)
    new_payload["frames"] = new_frames
    report = {
        "min_track_mean_score": float(min_track_mean_score),
        "input_track_count": int(len(track_mean)),
        "dropped_track_count": int(len(dropped)),
        "removed_detection_count": int(removed_detections),
        "dropped_track_ids": sorted(int(t) for t in dropped),
    }
    return new_payload, report


def filter_pack(
    manifest_json: Path,
    *,
    out_dir: Path,
    repo_root: Path,
    min_track_mean_score: float,
) -> Dict[str, Any]:
    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    new_clips: List[Dict[str, Any]] = []
    clip_reports: List[Dict[str, Any]] = []
    for clip in manifest.get("clips", []):
        if not isinstance(clip, dict):
            continue
        clip_id = str(clip.get("clip_id", "clip"))
        det = Path(str(clip.get("detections_json", "")))
        if not det.is_absolute():
            det = (repo_root / det).resolve()
        if not det.exists():
            continue
        payload = json.loads(det.read_text(encoding="utf-8"))
        filtered, report = filter_low_score_tracks(payload, min_track_mean_score=min_track_mean_score)
        out_json = out_dir / f"{clip_id}.filtered_tracks.json"
        out_json.write_text(json.dumps(filtered), encoding="utf-8")
        report["clip_id"] = clip_id
        clip_reports.append(report)
        new_clip = dict(clip)
        new_clip["detections_json"] = str(out_json)
        new_clips.append(new_clip)

    new_manifest = dict(manifest)
    new_manifest["clips"] = new_clips
    new_manifest["candidate_id"] = f"{manifest.get('candidate_id', 'candidate')}_score_track_filtered"
    manifest_out = out_dir / "manifest.json"
    manifest_out.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
    summary = {
        "manifest_json": str(manifest_json),
        "out_manifest_json": str(manifest_out),
        "min_track_mean_score": float(min_track_mean_score),
        "total_dropped_tracks": int(sum(r["dropped_track_count"] for r in clip_reports)),
        "total_removed_detections": int(sum(r["removed_detection_count"] for r in clip_reports)),
        "clips": clip_reports,
    }
    (out_dir / "filter_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Drop low-mean-score person tracks (non-player FP filter).")
    parser.add_argument("--detections-json", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--manifest-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--min-track-mean-score", type=float, default=0.50)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.manifest_json is not None:
        if args.out_dir is None:
            raise SystemExit("--manifest-json requires --out-dir")
        summary = filter_pack(
            args.manifest_json,
            out_dir=args.out_dir,
            repo_root=args.repo_root,
            min_track_mean_score=float(args.min_track_mean_score),
        )
        print("== Player Track Score Filter (pack) ==")
        print(
            f"dropped_tracks={summary['total_dropped_tracks']} "
            f"removed_detections={summary['total_removed_detections']}"
        )
        print(f"Saved candidate manifest: {summary['out_manifest_json']}")
        return 0

    if args.detections_json is None:
        raise SystemExit("Provide --manifest-json/--out-dir or --detections-json/--out-json")
    payload = json.loads(args.detections_json.read_text(encoding="utf-8"))
    filtered, report = filter_low_score_tracks(payload, min_track_mean_score=float(args.min_track_mean_score))
    out_json = args.out_json or args.detections_json.with_suffix(".filtered_tracks.json")
    out_json.write_text(json.dumps(filtered), encoding="utf-8")
    print("== Player Track Score Filter (clip) ==")
    print(f"dropped_tracks={report['dropped_track_count']} removed_detections={report['removed_detection_count']}")
    print(f"Saved: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
