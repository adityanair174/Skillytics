"""Build a whole-match player identity labelling pack from a finished run.

The pack samples one frame every few seconds on each camera, cuts every person box at those frames out of the
exact videos the run read, and groups the crops by the run's global player id. A person labels each crop with a
real player from a roster (see ``serve_player_identity_labeler``); ``evaluate_player_identity_labels`` then
measures how each real player's match is spread across ids, and how pure each id is, for this run or any other
run over the same videos.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2

PACK_SCHEMA = "player_identity_label_pack/1"
SIDES = ("left", "right")
DETECTIONS_FILES = {"left": "detections_left_tracks.json", "right": "detections_right_tracks.json"}
NO_ID_GROUP = "no_id"


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload must be an object: {path}")
    return payload


def _bbox_xyxy(value: Any) -> Optional[List[float]]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _global_id(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        gid = int(value)
    except (TypeError, ValueError):
        return None
    return gid if gid >= 0 else None


def sample_frame_indices(frame_count: int, stride: int, start_frame: int = 0) -> List[int]:
    return list(range(max(0, int(start_frame)), max(0, int(frame_count)), max(1, int(stride))))


def person_boxes_at(payload: Dict[str, Any], frame_indices: Sequence[int]) -> Dict[int, List[Dict[str, Any]]]:
    """Person tracks at the wanted frames, in detection order."""
    wanted = set(int(i) for i in frame_indices)
    out: Dict[int, List[Dict[str, Any]]] = {i: [] for i in sorted(wanted)}
    for frame in payload.get("frames", []):
        if not isinstance(frame, dict):
            continue
        try:
            frame_index = int(frame.get("frame_index"))
        except (TypeError, ValueError):
            continue
        if frame_index not in wanted:
            continue
        for track in frame.get("tracks", []):
            if not isinstance(track, dict) or str(track.get("class_name", "")).lower() != "person":
                continue
            bbox = _bbox_xyxy(track.get("bbox_xyxy"))
            if bbox is None:
                continue
            out[frame_index].append(
                {
                    "bbox_xyxy": bbox,
                    "score": float(track.get("score") or 0.0),
                    "local_track_id": track.get("local_track_id", track.get("track_id")),
                    "global_player_id": _global_id(track.get("global_player_id")),
                    "field_xy_m": track.get("field_xy_m"),
                }
            )
    return out


def crop_box(bbox: Sequence[float], width: int, height: int, pad: float) -> Tuple[int, int, int, int]:
    """The box grown by ``pad`` of its height on every side (and to at least 0.6x its height wide), in frame."""
    x1, y1, x2, y2 = bbox
    h = y2 - y1
    cx = (x1 + x2) / 2.0
    half_w = max((x2 - x1) / 2.0, 0.3 * h) + pad * h
    return (
        max(0, int(cx - half_w)),
        max(0, int(y1 - pad * h)),
        min(width, int(round(cx + half_w))),
        min(height, int(round(y2 + pad * h))),
    )


def _iter_frames(video: Path, frame_indices: Sequence[int]):
    """Decode the video in order and yield (index, image) at the wanted frames; seeking is not frame-exact."""
    wanted = sorted(set(int(i) for i in frame_indices))
    if not wanted:
        return
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video}")
    try:
        position = 0
        for target in wanted:
            while position < target:
                if not cap.grab():
                    raise ValueError(f"{video} ended at frame {position}, before frame {target}")
                position += 1
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Could not read frame {target} from {video}")
            position += 1
            yield target, image
    finally:
        cap.release()


def _metrics_rows(run_dir: Path) -> Dict[int, Dict[str, Any]]:
    path = run_dir / "player_metrics.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    rows = payload.get("players", []) if isinstance(payload, dict) else payload
    out: Dict[int, Dict[str, Any]] = {}
    for row in rows if isinstance(rows, list) else []:
        gid = _global_id(row.get("global_player_id")) if isinstance(row, dict) else None
        if gid is not None:
            out[gid] = row
    return out


def build_player_identity_label_pack(
    *,
    run_dir: Path,
    videos: Dict[str, Path],
    out_dir: Path,
    every_seconds: float = 20.0,
    start_seconds: float = 0.0,
    pad: float = 0.2,
    crop_height: int = 176,
    frame_width: int = 1280,
) -> Dict[str, Any]:
    run_dir = run_dir.resolve()
    if (out_dir / "labels.json").exists():
        raise FileExistsError(f"{out_dir} already has labels.json; a rebuilt pack could orphan its labels")
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows = _metrics_rows(run_dir)

    frames_out: List[Dict[str, Any]] = []
    crops_out: List[Dict[str, Any]] = []
    frame_counts: Dict[str, int] = {}
    fps_by_side: Dict[str, float] = {}
    for side in SIDES:
        detections_json = run_dir / DETECTIONS_FILES[side]
        if not detections_json.exists():
            continue
        payload = _load_json(detections_json)
        meta = payload.get("video_meta") if isinstance(payload.get("video_meta"), dict) else {}
        fps = float(meta.get("fps") or 30.0)
        frame_count = int(meta.get("num_frames") or len(payload.get("frames", [])))
        stride = max(1, int(round(every_seconds * fps)))
        indices = sample_frame_indices(frame_count, stride, int(round(start_seconds * fps)))
        boxes = person_boxes_at(payload, indices)
        del payload
        frame_counts[side] = frame_count
        fps_by_side[side] = fps

        video = videos[side]
        cap = cv2.VideoCapture(str(video))
        video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if video_frames and abs(video_frames - frame_count) > 1:
            raise ValueError(f"{video} has {video_frames} frames but the run's {side} detections have {frame_count}")

        (out_dir / "frames").mkdir(exist_ok=True)
        (out_dir / "crops" / side).mkdir(parents=True, exist_ok=True)
        tag = side[0].upper()
        for frame_index, image in _iter_frames(video, indices):
            height, width = image.shape[:2]
            frame_rel = f"frames/{side}_{frame_index:06d}.jpg"
            scale = min(1.0, frame_width / float(width))
            small = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out_dir / frame_rel), small, [cv2.IMWRITE_JPEG_QUALITY, 88])
            frames_out.append(
                {
                    "side": side,
                    "frame_index": frame_index,
                    "time_s": round(frame_index / fps, 3),
                    "image": frame_rel,
                    "image_scale": scale,
                    "width": width,
                    "height": height,
                }
            )
            for slot, box in enumerate(boxes.get(frame_index, [])):
                x1, y1, x2, y2 = crop_box(box["bbox_xyxy"], width, height, pad)
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                crop = image[y1:y2, x1:x2]
                ch = int(crop_height)
                cw = max(1, int(round(crop.shape[1] * ch / float(crop.shape[0]))))
                interp = cv2.INTER_CUBIC if ch > crop.shape[0] else cv2.INTER_AREA
                crop_id = f"{tag}{frame_index:06d}_{slot:02d}"
                crop_rel = f"crops/{side}/{crop_id}.jpg"
                cv2.imwrite(
                    str(out_dir / crop_rel),
                    cv2.resize(crop, (cw, ch), interpolation=interp),
                    [cv2.IMWRITE_JPEG_QUALITY, 90],
                )
                crops_out.append(
                    {
                        "crop_id": crop_id,
                        "side": side,
                        "frame_index": frame_index,
                        "time_s": round(frame_index / fps, 3),
                        "bbox_xyxy": [round(v, 2) for v in box["bbox_xyxy"]],
                        "crop_xyxy": [x1, y1, x2, y2],
                        "box_height_px": round(box["bbox_xyxy"][3] - box["bbox_xyxy"][1], 1),
                        "score": round(box["score"], 4),
                        "local_track_id": box["local_track_id"],
                        "global_player_id": box["global_player_id"],
                        "field_xy_m": box["field_xy_m"],
                        "image": crop_rel,
                    }
                )

    if not crops_out:
        raise FileNotFoundError(f"No person boxes found under {run_dir}")

    by_group: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for crop in crops_out:
        gid = crop["global_player_id"]
        by_group[gid if gid is not None else NO_ID_GROUP].append(crop)
    groups: List[Dict[str, Any]] = []
    for key, members in by_group.items():
        members.sort(key=lambda c: (c["time_s"], c["side"]))
        row = metrics_rows.get(key) if key != NO_ID_GROUP else None
        groups.append(
            {
                "group_id": f"g{key}" if key != NO_ID_GROUP else NO_ID_GROUP,
                "global_player_id": key if key != NO_ID_GROUP else None,
                "crop_ids": [c["crop_id"] for c in members],
                "sides": sorted({c["side"] for c in members}),
                "in_player_metrics": row is not None,
                "observed_time_s": (row or {}).get("observed_time_s"),
                "distance_m": (row or {}).get("distance_m"),
            }
        )
    groups.sort(key=lambda g: (g["group_id"] == NO_ID_GROUP, -len(g["crop_ids"]), str(g["group_id"])))

    pack = {
        "schema": PACK_SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "videos": {side: str(path) for side, path in videos.items()},
        "every_seconds": float(every_seconds),
        "fps": fps_by_side,
        "frame_count": frame_counts,
        "crop_pad": float(pad),
        "frames": frames_out,
        "crops": crops_out,
        "groups": groups,
    }
    (out_dir / "pack.json").write_text(json.dumps(pack, indent=1), encoding="utf-8")
    return pack


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a whole-match player identity labelling pack.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Run output with detections_*_tracks.json.")
    parser.add_argument("--left-video", type=Path, required=True, help="The exact left video the run read.")
    parser.add_argument("--right-video", type=Path, required=True, help="The exact right video the run read.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--every-seconds", type=float, default=20.0, help="Seconds between sampled frames.")
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--pad", type=float, default=0.2, help="Crop padding as a share of box height.")
    parser.add_argument("--crop-height", type=int, default=176, help="Crop image height in pixels.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    pack = build_player_identity_label_pack(
        run_dir=args.run_dir,
        videos={"left": args.left_video, "right": args.right_video},
        out_dir=args.out_dir,
        every_seconds=float(args.every_seconds),
        start_seconds=float(args.start_seconds),
        pad=float(args.pad),
        crop_height=int(args.crop_height),
    )
    print("== Player Identity Label Pack ==")
    print(f"pack={args.out_dir / 'pack.json'}")
    print(f"frames={len(pack['frames'])} crops={len(pack['crops'])} groups={len(pack['groups'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
