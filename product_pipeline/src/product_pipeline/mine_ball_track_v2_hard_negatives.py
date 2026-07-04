from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from product_pipeline.evaluate_ball_track_v2_gt import (
    EVALUATED_VISIBILITY_STATES,
    _load_gt_frames,
    _load_tracker_frames,
    _safe_float,
    _safe_int,
)

NEGATIVE_VISIBILITY_STATES = {"occluded", "out_of_frame"}


@dataclass(frozen=True)
class HardNegativeRecord:
    clip_id: str
    visibility: str
    frame_index: int
    score: float
    source: str
    mode: str
    search_scope: str
    track_id: int
    bbox_xyxy: List[float]
    crop_path: str
    frame_path: Optional[str]

    def to_json(self) -> Dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "visibility": self.visibility,
            "frame_index": int(self.frame_index),
            "score": float(self.score),
            "source": self.source,
            "mode": self.mode,
            "search_scope": self.search_scope,
            "track_id": int(self.track_id),
            "bbox_xyxy": [float(v) for v in self.bbox_xyxy],
            "crop_path": self.crop_path,
            "frame_path": self.frame_path,
        }


def _load_manifest(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    clips = payload.get("clips")
    if not isinstance(clips, list):
        raise ValueError(f"Manifest must contain a clips list: {path}")
    return payload


def _clip_box(box_xyxy: np.ndarray, width: int, height: int, padding_px: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    pad = max(0, int(padding_px))
    left = max(0, int(np.floor(x1)) - pad)
    top = max(0, int(np.floor(y1)) - pad)
    right = min(int(width), int(np.ceil(x2)) + pad)
    bottom = min(int(height), int(np.ceil(y2)) + pad)
    if right <= left:
        right = min(int(width), left + 1)
    if bottom <= top:
        bottom = min(int(height), top + 1)
    return left, top, right, bottom


def _read_frame(cap: cv2.VideoCapture, frame_index: int) -> Optional[np.ndarray]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame


def _safe_stem(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)


def _selected_visibility_states(raw: Sequence[str]) -> Set[str]:
    selected = {str(item).strip().lower() for item in raw}
    if "non_visible" in selected:
        selected.remove("non_visible")
        selected.update(NEGATIVE_VISIBILITY_STATES)
    invalid = selected - EVALUATED_VISIBILITY_STATES
    if invalid:
        raise ValueError(f"Unsupported visibility states: {sorted(invalid)}")
    return selected & NEGATIVE_VISIBILITY_STATES


DEFAULT_HARD_NEGATIVE_SOURCES = {"detection"}


def _selected_sources(raw: Optional[Sequence[str]]) -> Optional[Set[str]]:
    """Tracker sources to mine. Defaults to detector hits only.

    A non-visible-frame emission is only a useful detector hard negative when the
    detector actually fired on a confusable object (``source == "detection"``).
    Coasted ``"prediction"`` boxes are the motion model guessing where the hidden
    ball is, not detector outputs, so mining them teaches the detector nothing and
    risks labeling the real (occluded) ball as a negative. Returns ``None`` (no
    filtering) when ``"all"`` is requested.
    """
    if raw is None:
        return set(DEFAULT_HARD_NEGATIVE_SOURCES)
    selected = {str(item).strip().lower() for item in raw}
    if "all" in selected or "any" in selected:
        return None
    return selected


def mine_hard_negatives(
    manifest_json: Path,
    out_dir: Path,
    visibility_states: Iterable[str] = ("out_of_frame",),
    crop_padding_px: int = 24,
    min_score: float = 0.0,
    max_per_clip: Optional[int] = None,
    export_frames: bool = False,
    include_sources: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    manifest = _load_manifest(manifest_json)
    selected_states = _selected_visibility_states(list(visibility_states))
    if not selected_states:
        raise ValueError("No negative visibility states selected.")
    source_filter = _selected_sources(include_sources)

    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    frames_dir = out_dir / "frames"
    records: List[HardNegativeRecord] = []
    coco_images: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    for clip in manifest["clips"]:
        clip_id = str(clip.get("clip_id", "unknown"))
        gt_json = Path(str(clip.get("gt_json", "")))
        coco_json = Path(str(clip.get("coco_json", "")))
        input_video = Path(str(clip.get("input_video", "")))
        if not gt_json.exists() or not coco_json.exists() or not input_video.exists():
            failures.append(
                {
                    "clip_id": clip_id,
                    "gt_json": str(gt_json),
                    "coco_json": str(coco_json),
                    "input_video": str(input_video),
                    "reason": "missing_input",
                }
            )
            continue

        _, tracker_by_frame = _load_tracker_frames(coco_json)
        gt_frames, _ = _load_gt_frames(gt_json)
        selected_rows: List[Tuple[int, str, Dict[str, Any]]] = []
        for frame_index, gt in sorted(gt_frames.items()):
            visibility = str(gt.get("visibility", "")).strip().lower()
            if visibility not in selected_states:
                continue
            tracker = tracker_by_frame.get(int(frame_index))
            if tracker is None:
                continue
            if source_filter is not None and str(tracker.get("source", "")).strip().lower() not in source_filter:
                continue
            if _safe_float(tracker.get("score"), 0.0) < float(min_score):
                continue
            selected_rows.append((int(frame_index), visibility, tracker))
        if max_per_clip is not None:
            selected_rows = selected_rows[: max(0, int(max_per_clip))]

        if not selected_rows:
            continue

        cap = cv2.VideoCapture(str(input_video))
        if not cap.isOpened():
            failures.append({"clip_id": clip_id, "input_video": str(input_video), "reason": "video_open_failed"})
            continue

        try:
            for frame_index, visibility, tracker in selected_rows:
                frame = _read_frame(cap, frame_index)
                if frame is None:
                    failures.append(
                        {
                            "clip_id": clip_id,
                            "frame_index": int(frame_index),
                            "input_video": str(input_video),
                            "reason": "frame_read_failed",
                        }
                    )
                    continue
                height, width = frame.shape[:2]
                bbox = np.asarray(tracker["bbox_xyxy"], dtype=np.float32)
                left, top, right, bottom = _clip_box(bbox, width=width, height=height, padding_px=crop_padding_px)
                crop = frame[top:bottom, left:right]
                if crop.size == 0:
                    continue

                stem = (
                    f"{_safe_stem(clip_id)}__f{int(frame_index):06d}"
                    f"__{visibility}__s{_safe_float(tracker.get('score'), 0.0):.3f}"
                )
                crop_rel = Path("crops") / visibility / f"{stem}.jpg"
                crop_path = out_dir / crop_rel
                crop_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(crop_path), crop)

                frame_rel: Optional[Path] = None
                if export_frames:
                    annotated = frame.copy()
                    cv2.rectangle(annotated, (left, top), (right, bottom), (0, 0, 255), 2)
                    frame_rel = Path("frames") / visibility / f"{stem}.jpg"
                    frame_path = out_dir / frame_rel
                    frame_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(frame_path), annotated)

                record = HardNegativeRecord(
                    clip_id=clip_id,
                    visibility=visibility,
                    frame_index=int(frame_index),
                    score=_safe_float(tracker.get("score"), 0.0),
                    source=str(tracker.get("source", "unknown")),
                    mode=str(tracker.get("mode", "unknown")),
                    search_scope=str(tracker.get("search_scope", "unknown")),
                    track_id=_safe_int(tracker.get("track_id"), -1),
                    bbox_xyxy=[float(v) for v in bbox.tolist()],
                    crop_path=str(crop_rel),
                    frame_path=str(frame_rel) if frame_rel is not None else None,
                )
                records.append(record)
                coco_images.append(
                    {
                        "id": len(coco_images) + 1,
                        "file_name": str(crop_rel),
                        "width": int(crop.shape[1]),
                        "height": int(crop.shape[0]),
                        "clip_id": clip_id,
                        "frame_index": int(frame_index),
                        "visibility": visibility,
                        "source_bbox_xyxy": [float(v) for v in bbox.tolist()],
                        "source_score": float(record.score),
                    }
                )
        finally:
            cap.release()

    jsonl_path = out_dir / "hard_negatives.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record.to_json(), sort_keys=True) + "\n")

    coco_path = out_dir / "hard_negative_coco.json"
    with coco_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "images": coco_images,
                "annotations": [],
                "categories": [{"id": 1, "name": "ball"}],
            },
            f,
            indent=2,
        )

    summary = {
        "manifest_json": str(manifest_json),
        "out_dir": str(out_dir),
        "visibility_states": sorted(selected_states),
        "include_sources": sorted(source_filter) if source_filter is not None else "all",
        "crop_padding_px": int(crop_padding_px),
        "min_score": float(min_score),
        "export_frames": bool(export_frames),
        "hard_negative_count": int(len(records)),
        "failure_count": int(len(failures)),
        "jsonl": str(jsonl_path),
        "coco_json": str(coco_path),
        "failures": failures,
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine BallTrackV2 false positives into hard-negative image assets.")
    parser.add_argument("--manifest-json", type=Path, required=True, help="GT pack manifest with input_video/gt_json/coco_json.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output hard-negative dataset directory.")
    parser.add_argument(
        "--visibility",
        action="append",
        default=["out_of_frame"],
        help="Visibility state to mine: out_of_frame, occluded, or non_visible. Repeatable.",
    )
    parser.add_argument("--crop-padding-px", type=int, default=24)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--max-per-clip", type=int, default=None)
    parser.add_argument("--export-frames", action="store_true", help="Also export annotated source frames.")
    parser.add_argument(
        "--include-source",
        action="append",
        default=None,
        help=(
            "Tracker source to mine (default: detection only). Coasted 'prediction' "
            "boxes are excluded by default because they are not detector outputs. "
            "Pass 'all' to disable filtering. Repeatable."
        ),
    )
    args = parser.parse_args()

    summary = mine_hard_negatives(
        manifest_json=args.manifest_json,
        out_dir=args.out_dir,
        visibility_states=args.visibility,
        crop_padding_px=args.crop_padding_px,
        min_score=args.min_score,
        max_per_clip=args.max_per_clip,
        export_frames=args.export_frames,
        include_sources=args.include_source,
    )
    print(
        "Mined "
        f"{summary['hard_negative_count']} hard negatives "
        f"to {summary['out_dir']} "
        f"(failures={summary['failure_count']})"
    )


if __name__ == "__main__":
    main()
