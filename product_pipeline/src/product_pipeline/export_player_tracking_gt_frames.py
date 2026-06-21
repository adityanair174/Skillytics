from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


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


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload must be an object: {path}")
    return payload


def _open_video(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    return cap


def _read_frame(cap: cv2.VideoCapture, frame_index: int, video_path: Path) -> np.ndarray:
    ok = cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    if not ok:
        raise ValueError(f"Failed to seek frame {frame_index} in {video_path}")
    ok, frame = cap.read()
    if not ok or frame is None:
        raise ValueError(f"Failed to read frame {frame_index} in {video_path}")
    return frame


def _bbox_xyxy(value: Any) -> List[float] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 4:
        return None
    x1, y1, x2, y2 = [_safe_float(item) for item in value]
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _load_detection_frames(detections_json: Path) -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[str, Any]]:
    payload = _load_json(detections_json)
    frames_payload = payload.get("frames")
    if not isinstance(frames_payload, list):
        raise ValueError(f"Detections JSON must contain a 'frames' list: {detections_json}")

    frames: Dict[int, List[Dict[str, Any]]] = {}
    for frame in frames_payload:
        if not isinstance(frame, dict):
            continue
        frame_index = _safe_int(frame.get("frame_index"), -1)
        if frame_index < 0:
            continue
        tracks: List[Dict[str, Any]] = []
        for track in frame.get("tracks", []):
            if not isinstance(track, dict):
                continue
            if str(track.get("class_name", "")).lower() != "person":
                continue
            bbox = _bbox_xyxy(track.get("bbox_xyxy"))
            if bbox is None:
                continue
            tracks.append(
                {
                    "bbox_xyxy": bbox,
                    "local_track_id": _safe_int(track.get("local_track_id"), -1),
                    "global_player_id": track.get("global_player_id"),
                    "score": _safe_float(track.get("score"), 0.0),
                }
            )
        frames[frame_index] = tracks
    return frames, dict(payload.get("video_meta", {}))


def _load_gt_frames(gt_json: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    payload = _load_json(gt_json)
    frames_payload = payload.get("frames")
    if not isinstance(frames_payload, list):
        raise ValueError(f"GT JSON must contain a 'frames' list: {gt_json}")

    frames: List[Dict[str, Any]] = []
    for item in frames_payload:
        if not isinstance(item, dict):
            raise ValueError(f"GT frame entry must be an object: {item!r}")
        frame_index = _safe_int(item.get("frame_index"), -1)
        if frame_index < 0:
            raise ValueError(f"GT frame entry missing valid frame_index: {item!r}")
        players = item.get("players", [])
        if not isinstance(players, list):
            raise ValueError(f"GT frame players must be a list for frame_index={frame_index}")
        frames.append(
            {
                "frame_index": frame_index,
                "status": str(item.get("status", "labeled")),
                "players": players,
                "notes": str(item.get("notes", "")),
            }
        )

    frames.sort(key=lambda row: int(row["frame_index"]))
    metadata = {key: value for key, value in payload.items() if key != "frames"}
    return metadata, frames


def _with_banner(image: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.62
    thickness = 2
    line_height = 27
    padding = 14
    banner_h = padding * 2 + line_height * len(lines)
    canvas = cv2.copyMakeBorder(
        image,
        banner_h,
        0,
        0,
        0,
        borderType=cv2.BORDER_CONSTANT,
        value=(24, 24, 24),
    )
    y = padding + 20
    for line in lines:
        cv2.putText(canvas, line, (padding, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        y += line_height
    return canvas


def _label_for_track(track: Dict[str, Any]) -> str:
    local_id = _safe_int(track.get("local_track_id"), -1)
    gid = track.get("global_player_id")
    score = _safe_float(track.get("score"), 0.0)
    if gid is None:
        return f"L{local_id} {score:.2f}"
    return f"L{local_id}/G{gid} {score:.2f}"


def _draw_box(image: np.ndarray, bbox: List[float], label: str, color: Tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    if not label:
        return
    y_text = max(18, y1 - 6)
    cv2.putText(image, label, (x1, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def _draw_predictions(image: np.ndarray, tracks: List[Dict[str, Any]]) -> None:
    for track in tracks:
        _draw_box(
            image,
            list(track["bbox_xyxy"]),
            _label_for_track(track),
            (80, 220, 80),
        )


def _draw_gt(image: np.ndarray, players: List[Dict[str, Any]]) -> None:
    for player in players:
        if not isinstance(player, dict):
            continue
        bbox = _bbox_xyxy(player.get("bbox_xyxy"))
        if bbox is None:
            continue
        gt_id = str(player.get("gt_id", "gt")).strip() or "gt"
        visibility = str(player.get("visibility", "visible"))
        ignored = bool(player.get("ignore", False))
        color = (80, 220, 220) if not ignored else (160, 160, 160)
        _draw_box(image, bbox, f"GT {gt_id} {visibility}", color)


def _compose_frame(
    *,
    raw_frame: np.ndarray,
    tracks: List[Dict[str, Any]],
    gt_players: List[Dict[str, Any]],
    clip_id: str,
    frame_index: int,
    status: str,
    notes: str,
) -> np.ndarray:
    annotated = raw_frame.copy()
    _draw_predictions(annotated, tracks)
    _draw_gt(annotated, gt_players)
    separator = np.full((raw_frame.shape[0], 12, 3), 32, dtype=np.uint8)
    composite = np.concatenate([raw_frame, separator, annotated], axis=1)
    visible_gt = sum(1 for player in gt_players if isinstance(player, dict) and player.get("visibility") == "visible")
    lines = [
        f"{clip_id} | frame {frame_index} | status={status}",
        f"left: raw | right: predictions + GT | preds={len(tracks)} visible_gt={visible_gt}",
    ]
    if notes:
        lines.append(f"notes: {notes}")
    return _with_banner(composite, lines)


def export_gt_frames(
    *,
    detections_json: Path,
    gt_json: Path,
    out_dir: Path,
    video_path: Optional[Path] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    detections_by_frame, video_meta = _load_detection_frames(detections_json)
    gt_metadata, gt_frames = _load_gt_frames(gt_json)
    clip_id = str(gt_metadata.get("clip_id", gt_json.stem.replace(".gt", "")))
    label = str(gt_metadata.get("label", clip_id))
    source_video = video_path or Path(str(video_meta.get("source_path", "")))
    if not source_video.exists():
        raise FileNotFoundError(f"Source video not found for {clip_id}: {source_video}")

    clip_dir = out_dir / clip_id
    frames_dir = clip_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = _open_video(source_video)
    exported_frames: List[Dict[str, Any]] = []
    try:
        for gt_frame in gt_frames:
            frame_index = int(gt_frame["frame_index"])
            status = str(gt_frame["status"])
            players = list(gt_frame.get("players", []))
            notes = str(gt_frame.get("notes", ""))
            tracks = detections_by_frame.get(frame_index, [])
            image_name = f"f{frame_index:06d}_{status}.jpg"
            image_path = frames_dir / image_name
            if overwrite or not image_path.exists():
                raw_frame = _read_frame(cap, frame_index, source_video)
                canvas = _compose_frame(
                    raw_frame=raw_frame,
                    tracks=tracks,
                    gt_players=players,
                    clip_id=clip_id,
                    frame_index=frame_index,
                    status=status,
                    notes=notes,
                )
                if not cv2.imwrite(str(image_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                    raise IOError(f"Failed to write frame export: {image_path}")

            exported_frames.append(
                {
                    "frame_index": frame_index,
                    "status": status,
                    "prediction_count": int(len(tracks)),
                    "gt_player_count": int(len(players)),
                    "notes": notes,
                    "image_path": str(image_path),
                }
            )
    finally:
        cap.release()

    index = {
        "clip_id": clip_id,
        "label": label,
        "detections_json": str(detections_json),
        "gt_json": str(gt_json),
        "source_video": str(source_video),
        "frames_dir": str(frames_dir),
        "frame_export_count": int(len(exported_frames)),
        "frames": exported_frames,
    }
    index_path = clip_dir / "index.json"
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index


def export_gt_pack_frames(
    *,
    manifest_json: Path,
    out_dir: Path,
    overwrite: bool = False,
) -> Dict[str, Any]:
    manifest = _load_json(manifest_json)
    clips = manifest.get("clips")
    if not isinstance(clips, list):
        raise ValueError(f"Manifest must contain a 'clips' list: {manifest_json}")

    out_dir.mkdir(parents=True, exist_ok=True)
    exports: List[Dict[str, Any]] = []
    for clip in clips:
        if not isinstance(clip, dict):
            continue
        gt_json = Path(str(clip.get("gt_json", "")))
        detections_json = Path(str(clip.get("detections_json", "")))
        video_override = clip.get("video")
        exports.append(
            export_gt_frames(
                detections_json=detections_json,
                gt_json=gt_json,
                out_dir=out_dir,
                video_path=Path(str(video_override)) if video_override else None,
                overwrite=overwrite,
            )
        )

    summary = {
        "manifest_json": str(manifest_json),
        "benchmark_set": str(manifest.get("benchmark_set", "")),
        "candidate_id": str(manifest.get("candidate_id", "")),
        "workspace_dir": str(manifest.get("workspace_dir", "")),
        "frame_export_root": str(out_dir),
        "clip_export_count": int(len(exports)),
        "clips": [
            {
                "clip_id": str(item["clip_id"]),
                "label": str(item["label"]),
                "frames_dir": str(item["frames_dir"]),
                "frame_export_count": int(item["frame_export_count"]),
            }
            for item in exports
        ],
    }
    summary_path = out_dir / "frame_exports_manifest.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export sampled player GT frames to still images for labeling.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gt-json", type=Path, help="Single player GT JSON file to export.")
    group.add_argument("--manifest-json", type=Path, help="Player GT pack manifest to export.")
    parser.add_argument("--detections-json", type=Path, default=None, help="Required when using --gt-json.")
    parser.add_argument("--video", type=Path, default=None, help="Optional source video override for --gt-json.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for frame exports.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing exported frame images.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.gt_json is not None:
        gt_json = args.gt_json
        detections_json = args.detections_json
        if detections_json is None:
            raise ValueError("--detections-json is required with --gt-json.")
        if not gt_json.exists():
            raise FileNotFoundError(f"GT JSON not found: {gt_json}")
        if not detections_json.exists():
            raise FileNotFoundError(f"Detections JSON not found: {detections_json}")
        out_dir = args.out_dir or (gt_json.parent / "frame_exports")
        result = export_gt_frames(
            detections_json=detections_json,
            gt_json=gt_json,
            out_dir=out_dir,
            video_path=args.video,
            overwrite=bool(args.overwrite),
        )
        print("== Player Tracking GT Frame Export ==")
        print(f"clip_id={result['clip_id']} frames={result['frame_export_count']}")
        print(f"frames_dir={result['frames_dir']}")
        return 0

    manifest_json = args.manifest_json
    if manifest_json is None or not manifest_json.exists():
        raise FileNotFoundError(f"Manifest JSON not found: {manifest_json}")
    out_dir = args.out_dir or (manifest_json.parent / "frame_exports")
    summary = export_gt_pack_frames(
        manifest_json=manifest_json,
        out_dir=out_dir,
        overwrite=bool(args.overwrite),
    )
    print("== Player Tracking GT Frame Export Pack ==")
    print(f"clips={summary['clip_export_count']}")
    print(f"frame_export_root={summary['frame_export_root']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
