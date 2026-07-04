from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

from product_pipeline.associate_global import associate_global_tracks, build_alignment_plan
from product_pipeline.calibrate_field import load_field_spec
from product_pipeline.evaluate_player_tracking_gt_pack import _load_manifest
from product_pipeline.metric_projection import (
    annotate_on_field_player_candidates,
    summarize_on_field_player_candidates,
)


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


def _side_clip(clips: List[Dict[str, Any]], side: str) -> Dict[str, Any]:
    matches = [clip for clip in clips if str(clip.get("side", "")).lower() == side]
    if not matches:
        camera_fallback = "cam0" if side == "left" else "cam1"
        matches = [clip for clip in clips if str(clip.get("camera", "")).lower() == camera_fallback]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {side} clip, found {len(matches)}.")
    return matches[0]


def _write_global_track_map_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "global_player_id",
        "left_track_id",
        "left_frames",
        "right_track_id",
        "right_frames",
        "match_count",
        "median_distance_m",
        "camera_support",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _drop_off_field_people(detections: Dict[str, Any]) -> int:
    removed = 0
    for frame in detections.get("frames", []):
        kept_tracks = []
        for track in frame.get("tracks", []):
            if (
                track.get("class_name") == "person"
                and track.get("on_field_player_candidate") is False
            ):
                removed += 1
                continue
            kept_tracks.append(track)
        frame["tracks"] = kept_tracks
    return int(removed)


def associate_gt_pack_global_ids(
    *,
    manifest_json: Path,
    out_dir: Path,
    distance_threshold_m: float = 1.8,
    min_matches: int = 3,
    right_offset_frames: int = 0,
    field_spec_path: Optional[Path] = None,
    drop_off_field: bool = False,
    max_clamp_distance_m: float = 0.75,
    max_track_off_field_pct: float = 25.0,
    min_track_frames: int = 15,
) -> Dict[str, Any]:
    manifest = _load_manifest(manifest_json)
    manifest_dir = manifest_json.parent
    clips = list(manifest.get("clips", []))
    left_clip = _side_clip(clips, "left")
    right_clip = _side_clip(clips, "right")

    left_source = _resolve_path(left_clip.get("detections_json"), manifest_dir=manifest_dir)
    right_source = _resolve_path(right_clip.get("detections_json"), manifest_dir=manifest_dir)
    left_detections = _load_json(left_source)
    right_detections = _load_json(right_source)
    active_player_filter_summary: Dict[str, Any] = {}
    removed_off_field = {"left": 0, "right": 0}
    if field_spec_path is not None:
        field_spec = load_field_spec(field_spec_path)
        annotate_on_field_player_candidates(
            left_detections,
            field_spec,
            max_clamp_distance_m=float(max_clamp_distance_m),
            max_track_off_field_pct=float(max_track_off_field_pct),
            min_track_frames=int(min_track_frames),
        )
        annotate_on_field_player_candidates(
            right_detections,
            field_spec,
            max_clamp_distance_m=float(max_clamp_distance_m),
            max_track_off_field_pct=float(max_track_off_field_pct),
            min_track_frames=int(min_track_frames),
        )
        active_player_filter_summary = summarize_on_field_player_candidates(
            {"left": left_detections, "right": right_detections}
        )
        if drop_off_field:
            removed_off_field["left"] = _drop_off_field_people(left_detections)
            removed_off_field["right"] = _drop_off_field_people(right_detections)
    alignment = build_alignment_plan(
        left_frame_count=len(left_detections.get("frames", [])),
        right_frame_count=len(right_detections.get("frames", [])),
        right_offset_frames=int(right_offset_frames),
    )
    association = associate_global_tracks(
        left_detections=left_detections,
        right_detections=right_detections,
        alignment=alignment,
        distance_threshold_m=float(distance_threshold_m),
        min_matches=int(min_matches),
    )

    detections_dir = out_dir / "detections"
    left_out = detections_dir / f"{left_clip.get('clip_id', 'left')}.global.tracks.json"
    right_out = detections_dir / f"{right_clip.get('clip_id', 'right')}.global.tracks.json"
    left_out.parent.mkdir(parents=True, exist_ok=True)
    left_out.write_text(json.dumps(left_detections, indent=2), encoding="utf-8")
    right_out.write_text(json.dumps(right_detections, indent=2), encoding="utf-8")

    map_json = out_dir / "global_track_map.json"
    timeline_json = out_dir / "global_tracks_timeline.json"
    map_json.write_text(json.dumps(association["global_track_map"], indent=2), encoding="utf-8")
    timeline_json.write_text(json.dumps(association["timeline"], indent=2), encoding="utf-8")
    _write_global_track_map_csv(out_dir / "global_track_map.csv", association["global_track_map"])

    candidate_manifest = deepcopy(manifest)
    candidate_manifest["candidate_id"] = (
        f"{manifest.get('candidate_id', manifest.get('preset', 'candidate'))}_global_reassociated"
    )
    candidate_manifest["source_manifest_json"] = str(manifest_json)
    candidate_manifest["global_reassociation_settings"] = {
        "distance_threshold_m": float(distance_threshold_m),
        "min_matches": int(min_matches),
        "right_offset_frames": int(right_offset_frames),
        "field_spec_path": str(field_spec_path) if field_spec_path is not None else None,
        "drop_off_field": bool(drop_off_field),
        "max_clamp_distance_m": float(max_clamp_distance_m),
        "max_track_off_field_pct": float(max_track_off_field_pct),
        "min_track_frames": int(min_track_frames),
    }
    candidate_manifest["global_reassociation_outputs"] = {
        "global_track_map_json": str(map_json),
        "global_track_map_csv": str(out_dir / "global_track_map.csv"),
        "global_tracks_timeline_json": str(timeline_json),
        "active_player_filter_summary": active_player_filter_summary,
        "removed_off_field_detections": removed_off_field,
    }
    for clip in candidate_manifest.get("clips", []):
        side = str(clip.get("side", "")).lower()
        if side == "left" or str(clip.get("camera", "")).lower() == "cam0":
            clip["source_detections_json"] = str(left_source)
            clip["detections_json"] = str(left_out)
        elif side == "right" or str(clip.get("camera", "")).lower() == "cam1":
            clip["source_detections_json"] = str(right_source)
            clip["detections_json"] = str(right_out)
        clip["gt_eval_report_json"] = str(out_dir / "reports" / f"{clip.get('clip_id')}.report.json")

    manifest_out = out_dir / "manifest.json"
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(candidate_manifest, indent=2), encoding="utf-8")
    return {
        "manifest_json": str(manifest_out),
        "left_detections_json": str(left_out),
        "right_detections_json": str(right_out),
        "global_track_map_json": str(map_json),
        "global_tracks_timeline_json": str(timeline_json),
        "global_track_count": int(len(association["global_track_map"])),
        "alignment": alignment.to_dict(),
        "active_player_filter_summary": active_player_filter_summary,
        "removed_off_field_detections": removed_off_field,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recompute product global IDs for a two-camera player GT pack candidate."
    )
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--distance-threshold-m", type=float, default=1.8)
    parser.add_argument("--min-matches", type=int, default=3)
    parser.add_argument("--right-offset-frames", type=int, default=0)
    parser.add_argument("--field-spec", type=Path, default=None)
    parser.add_argument("--drop-off-field", action="store_true")
    parser.add_argument("--max-clamp-distance-m", type=float, default=0.75)
    parser.add_argument("--max-track-off-field-pct", type=float, default=25.0)
    parser.add_argument("--min-track-frames", type=int, default=15)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    result = associate_gt_pack_global_ids(
        manifest_json=args.manifest_json,
        out_dir=args.out_dir,
        distance_threshold_m=float(args.distance_threshold_m),
        min_matches=int(args.min_matches),
        right_offset_frames=int(args.right_offset_frames),
        field_spec_path=args.field_spec,
        drop_off_field=bool(args.drop_off_field),
        max_clamp_distance_m=float(args.max_clamp_distance_m),
        max_track_off_field_pct=float(args.max_track_off_field_pct),
        min_track_frames=int(args.min_track_frames),
    )
    print("== Player Tracking GT Pack Global Reassociation ==")
    print(f"manifest={result['manifest_json']}")
    print(f"global_tracks={result['global_track_count']}")
    if result["removed_off_field_detections"]["left"] or result["removed_off_field_detections"]["right"]:
        print(f"removed_off_field={result['removed_off_field_detections']}")
    print(f"left={result['left_detections_json']}")
    print(f"right={result['right_detections_json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
