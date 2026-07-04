from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class TrackerSettings:
    activation_threshold: float = 0.5
    high_conf_threshold: float = 0.5
    lost_buffer: int = 90
    minimum_consecutive_frames: int = 2
    minimum_iou_threshold: float = 0.1

    def as_dict(self) -> Dict[str, Any]:
        return {
            "activation_threshold": float(self.activation_threshold),
            "high_conf_threshold": float(self.high_conf_threshold),
            "lost_buffer": int(self.lost_buffer),
            "minimum_consecutive_frames": int(self.minimum_consecutive_frames),
            "minimum_iou_threshold": float(self.minimum_iou_threshold),
        }

    def slug(self) -> str:
        return (
            f"act{_slug_float(self.activation_threshold)}_"
            f"hi{_slug_float(self.high_conf_threshold)}_"
            f"lost{int(self.lost_buffer)}_"
            f"minc{int(self.minimum_consecutive_frames)}_"
            f"iou{_slug_float(self.minimum_iou_threshold)}"
        )


class CandidateTracker(Protocol):
    def update(self, candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return tracked rows containing candidate_index and local_track_id."""


def _slug_float(value: float) -> str:
    return str(float(value)).replace(".", "p").replace("-", "m")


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


def _bbox_xyxy(value: Any) -> Optional[List[float]]:
    try:
        arr = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if arr.shape != (4,):
        return None
    x1, y1, x2, y2 = [float(v) for v in arr.tolist()]
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _bottom_center(box_xyxy: Sequence[float]) -> List[float]:
    x1, _y1, x2, y2 = [float(v) for v in box_xyxy]
    return [float((x1 + x2) / 2.0), float(y2)]


def _source_rows(frame: Dict[str, Any]) -> List[Dict[str, Any]]:
    detections = frame.get("detections")
    if isinstance(detections, list):
        return [row for row in detections if isinstance(row, dict)]
    tracks = frame.get("tracks")
    if isinstance(tracks, list):
        return [row for row in tracks if isinstance(row, dict)]
    return []


def _candidate_rows(
    frame: Dict[str, Any],
    *,
    class_filter: Sequence[str],
    score_min: Optional[float],
) -> List[Dict[str, Any]]:
    wanted = {str(item).strip().lower() for item in class_filter if str(item).strip()}
    candidates: List[Dict[str, Any]] = []
    for source_index, row in enumerate(_source_rows(frame)):
        class_name = str(row.get("class_name", "")).strip().lower()
        if wanted and class_name not in wanted:
            continue
        score = _safe_float(row.get("score"), 0.0)
        if score_min is not None and score < float(score_min):
            continue
        bbox = _bbox_xyxy(row.get("bbox_xyxy"))
        if bbox is None:
            continue
        candidates.append(
            {
                "candidate_index": int(len(candidates)),
                "source_index": int(source_index),
                "class_name": class_name,
                "score": float(score),
                "bbox_xyxy": bbox,
                "raw": row,
            }
        )
    return candidates


def _copy_tracked_candidate(candidate: Dict[str, Any], local_track_id: int) -> Dict[str, Any]:
    raw = dict(candidate["raw"])
    bbox = list(candidate["bbox_xyxy"])
    raw.update(
        {
            "local_track_id": int(local_track_id),
            "class_name": str(candidate["class_name"]),
            "score": float(candidate["score"]),
            "bbox_xyxy": bbox,
            "bottom_center_px": _bottom_center(bbox),
            "global_player_id": None,
        }
    )
    return raw


class ByteTrackCandidateTracker:
    def __init__(self, settings: TrackerSettings, *, frame_rate: float):
        from trackers import ByteTrackTracker

        self._settings = settings
        self._tracker = ByteTrackTracker(
            track_activation_threshold=float(settings.activation_threshold),
            high_conf_det_threshold=float(settings.high_conf_threshold),
            lost_track_buffer=int(settings.lost_buffer),
            minimum_consecutive_frames=int(settings.minimum_consecutive_frames),
            minimum_iou_threshold=float(settings.minimum_iou_threshold),
            frame_rate=float(frame_rate),
        )

    def update(self, candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not candidates:
            return []

        import supervision as sv

        xyxy = np.asarray([row["bbox_xyxy"] for row in candidates], dtype=np.float32)
        confidence = np.asarray([float(row["score"]) for row in candidates], dtype=np.float32)
        class_id = np.zeros((len(candidates),), dtype=np.int32)
        candidate_index = np.asarray([int(row["candidate_index"]) for row in candidates], dtype=np.int32)
        detections = sv.Detections(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_id,
            data={"candidate_index": candidate_index},
        )
        tracked = self._tracker.update(detections)
        if tracked is None or len(tracked) == 0:
            return []
        tracker_ids = tracked.tracker_id if tracked.tracker_id is not None else [-1] * len(tracked)
        data_indices = tracked.data.get("candidate_index")
        if data_indices is None:
            data_indices = np.arange(len(tracked), dtype=np.int32)
        return [
            {
                "candidate_index": int(candidate_idx),
                "local_track_id": int(track_id) if track_id is not None else -1,
            }
            for candidate_idx, track_id in zip(data_indices, tracker_ids)
        ]


def retrack_candidate_payload(
    payload: Dict[str, Any],
    *,
    settings: TrackerSettings,
    class_filter: Sequence[str] = ("person",),
    score_min: Optional[float] = None,
    tracker: Optional[CandidateTracker] = None,
) -> Dict[str, Any]:
    frames_payload = payload.get("frames")
    if not isinstance(frames_payload, list):
        raise ValueError("Candidate payload must contain a frames list.")

    video_meta = dict(payload.get("video_meta", {}))
    fps = _safe_float(video_meta.get("fps"), 30.0)
    adapter = tracker or ByteTrackCandidateTracker(settings, frame_rate=fps)

    frames: List[Dict[str, Any]] = []
    source_candidate_count = 0
    exported_track_count = 0
    for frame in frames_payload:
        if not isinstance(frame, dict):
            continue
        frame_index = _safe_int(frame.get("frame_index"), -1)
        candidates = _candidate_rows(frame, class_filter=class_filter, score_min=score_min)
        source_candidate_count += int(len(candidates))
        tracked_rows = adapter.update(candidates)
        candidates_by_index = {int(row["candidate_index"]): row for row in candidates}
        tracks: List[Dict[str, Any]] = []
        for tracked in tracked_rows:
            candidate = candidates_by_index.get(int(tracked.get("candidate_index", -1)))
            if candidate is None:
                continue
            tracks.append(_copy_tracked_candidate(candidate, _safe_int(tracked.get("local_track_id"), -1)))
        exported_track_count += int(len(tracks))
        frames.append(
            {
                "frame_index": int(frame_index),
                "timestamp_s": frame.get("timestamp_s"),
                "tracks": tracks,
            }
        )

    return {
        "camera_id": payload.get("camera_id"),
        "video_meta": video_meta,
        "candidate_source": {
            "kind": "detections_or_tracks",
            "class_filter": list(class_filter),
            "score_min": float(score_min) if score_min is not None else None,
            "source_candidate_count": int(source_candidate_count),
            "exported_track_count": int(exported_track_count),
        },
        "tracker_settings": settings.as_dict(),
        "frames": frames,
    }


def retrack_candidates_json(
    *,
    source_json: Path,
    out_json: Path,
    settings: TrackerSettings,
    class_filter: Sequence[str] = ("person",),
    score_min: Optional[float] = None,
) -> Dict[str, Any]:
    with source_json.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    out = retrack_candidate_payload(
        payload,
        settings=settings,
        class_filter=class_filter,
        score_min=score_min,
    )
    out["candidate_source"]["source_json"] = str(source_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Retrack cached player candidate boxes with ByteTrack.")
    parser.add_argument("--source-json", type=Path, required=True, help="Detection or track JSON to use as boxes.")
    parser.add_argument("--out-json", type=Path, required=True, help="Output detections_*_tracks-style JSON.")
    parser.add_argument("--activation-threshold", type=float, default=0.5)
    parser.add_argument("--high-conf-threshold", type=float, default=0.5)
    parser.add_argument("--lost-buffer", type=int, default=90)
    parser.add_argument("--minimum-consecutive-frames", type=int, default=2)
    parser.add_argument("--minimum-iou-threshold", type=float, default=0.1)
    parser.add_argument("--score-min", type=float, default=None)
    parser.add_argument("--class-filter", default="person", help="Comma-separated class names.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    settings = TrackerSettings(
        activation_threshold=float(args.activation_threshold),
        high_conf_threshold=float(args.high_conf_threshold),
        lost_buffer=int(args.lost_buffer),
        minimum_consecutive_frames=int(args.minimum_consecutive_frames),
        minimum_iou_threshold=float(args.minimum_iou_threshold),
    )
    class_filter = [part.strip() for part in str(args.class_filter).split(",") if part.strip()]
    out = retrack_candidates_json(
        source_json=args.source_json,
        out_json=args.out_json,
        settings=settings,
        class_filter=class_filter,
        score_min=args.score_min,
    )
    source = out["candidate_source"]
    print("== Retrack Player Candidates ==")
    print(f"source={args.source_json}")
    print(f"out={args.out_json}")
    print(f"settings={settings.slug()}")
    print(
        f"source_candidates={source['source_candidate_count']} "
        f"exported_tracks={source['exported_track_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
