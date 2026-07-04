from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from product_pipeline.team_detection import _extract_torso_feature


@dataclass(frozen=True)
class StitchSettings:
    max_gap_frames: int = 30
    max_center_distance_px: float = 140.0
    max_size_ratio: float = 2.0
    min_tracklet_frames: int = 1
    max_appearance_distance: Optional[float] = None
    appearance_weight: float = 0.5

    def as_dict(self) -> Dict[str, Any]:
        return {
            "max_gap_frames": int(self.max_gap_frames),
            "max_center_distance_px": float(self.max_center_distance_px),
            "max_size_ratio": float(self.max_size_ratio),
            "min_tracklet_frames": int(self.min_tracklet_frames),
            "max_appearance_distance": (
                float(self.max_appearance_distance)
                if self.max_appearance_distance is not None
                else None
            ),
            "appearance_weight": float(self.appearance_weight),
        }

    def slug(self) -> str:
        dist = str(float(self.max_center_distance_px)).replace(".", "p")
        size = str(float(self.max_size_ratio)).replace(".", "p")
        slug = f"gap{int(self.max_gap_frames)}_dist{dist}_size{size}_min{int(self.min_tracklet_frames)}"
        if self.max_appearance_distance is not None:
            app = str(float(self.max_appearance_distance)).replace(".", "p")
            weight = str(float(self.appearance_weight)).replace(".", "p")
            slug += f"_app{app}_aw{weight}"
        return slug


@dataclass
class Observation:
    frame_index: int
    bbox_xyxy: List[float]
    center_xy: Tuple[float, float]
    size_wh: Tuple[float, float]


@dataclass
class Tracklet:
    local_track_id: int
    observations: List[Observation]

    @property
    def start_frame(self) -> int:
        return int(self.observations[0].frame_index)

    @property
    def end_frame(self) -> int:
        return int(self.observations[-1].frame_index)

    @property
    def frame_count(self) -> int:
        return int(len(self.observations))

    @property
    def first(self) -> Observation:
        return self.observations[0]

    @property
    def last(self) -> Observation:
        return self.observations[-1]


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _bbox(value: Any) -> Optional[List[float]]:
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


def _center_size(bbox_xyxy: Sequence[float]) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0), (x2 - x1, y2 - y1)


def _tracklets(payload: Dict[str, Any]) -> Dict[int, Tracklet]:
    grouped: Dict[int, List[Observation]] = {}
    for frame in payload.get("frames", []):
        if not isinstance(frame, dict):
            continue
        frame_index = _safe_int(frame.get("frame_index"), -1)
        if frame_index < 0:
            continue
        for track in frame.get("tracks", []):
            if not isinstance(track, dict):
                continue
            if str(track.get("class_name", "")).lower() != "person":
                continue
            local_id = _safe_int(track.get("local_track_id"), -1)
            if local_id < 0:
                continue
            bbox = _bbox(track.get("bbox_xyxy"))
            if bbox is None:
                continue
            center, size = _center_size(bbox)
            grouped.setdefault(local_id, []).append(
                Observation(
                    frame_index=frame_index,
                    bbox_xyxy=bbox,
                    center_xy=center,
                    size_wh=size,
                )
            )
    return {
        local_id: Tracklet(local_id, sorted(rows, key=lambda row: row.frame_index))
        for local_id, rows in grouped.items()
        if rows
    }


def _predicted_center(tracklet: Tracklet, frame_index: int) -> Tuple[float, float]:
    last = tracklet.last
    if len(tracklet.observations) < 2:
        return last.center_xy
    prev = tracklet.observations[-2]
    frame_delta = max(1, int(last.frame_index) - int(prev.frame_index))
    vx = (float(last.center_xy[0]) - float(prev.center_xy[0])) / frame_delta
    vy = (float(last.center_xy[1]) - float(prev.center_xy[1])) / frame_delta
    dt = int(frame_index) - int(last.frame_index)
    return (float(last.center_xy[0]) + vx * dt, float(last.center_xy[1]) + vy * dt)


def _distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    return float((dx * dx + dy * dy) ** 0.5)


def _size_ratio(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    ratios = []
    for av, bv in zip(a, b):
        av = max(float(av), 1e-6)
        bv = max(float(bv), 1e-6)
        ratios.append(max(av / bv, bv / av))
    return float(max(ratios))


def _sample_observations(tracklet: Tracklet, samples_per_tracklet: int) -> List[Observation]:
    count = max(1, int(samples_per_tracklet))
    if len(tracklet.observations) <= count:
        return list(tracklet.observations)
    indices = np.linspace(0, len(tracklet.observations) - 1, num=count)
    return [tracklet.observations[int(round(idx))] for idx in indices]


def _crop_frame(frame_bgr: np.ndarray, bbox_xyxy: Sequence[float]) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox_xyxy]
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((0, 0, 3), dtype=np.uint8)
    return frame_bgr[y1:y2, x1:x2]


def _feature_distance(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 1.0
    an = np.linalg.norm(a)
    bn = np.linalg.norm(b)
    if an <= 1e-8 or bn <= 1e-8:
        return 1.0
    cosine = float(np.dot(a, b) / (an * bn))
    return float(max(0.0, min(2.0, 1.0 - cosine)))


def build_tracklet_appearance_features(
    payload: Dict[str, Any],
    video_path: Path,
    *,
    samples_per_tracklet: int = 8,
    min_valid_mask_fraction: float = 0.10,
) -> Dict[int, np.ndarray]:
    tracklets = _tracklets(payload)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    features: Dict[int, np.ndarray] = {}
    try:
        for local_id, tracklet in sorted(tracklets.items()):
            sampled_features: List[np.ndarray] = []
            for obs in _sample_observations(tracklet, samples_per_tracklet):
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(obs.frame_index)):
                    continue
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                crop = _crop_frame(frame, obs.bbox_xyxy)
                feature, valid_fraction = _extract_torso_feature(crop)
                if valid_fraction >= float(min_valid_mask_fraction):
                    sampled_features.append(feature)
            if not sampled_features:
                continue
            mean_feature = np.mean(np.stack(sampled_features, axis=0), axis=0).astype(np.float32)
            norm = float(np.linalg.norm(mean_feature))
            if norm > 1e-8:
                mean_feature = (mean_feature / norm).astype(np.float32)
            features[int(local_id)] = mean_feature
    finally:
        cap.release()
    return features


def _candidate_pairs(
    tracklets: Dict[int, Tracklet],
    settings: StitchSettings,
    appearance_features: Optional[Dict[int, np.ndarray]] = None,
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    rows = sorted(tracklets.values(), key=lambda row: (row.start_frame, row.local_track_id))
    max_gap = max(0, int(settings.max_gap_frames))
    max_dist = float(settings.max_center_distance_px)
    for prev in rows:
        if prev.frame_count < int(settings.min_tracklet_frames):
            continue
        for nxt in rows:
            if prev.local_track_id == nxt.local_track_id:
                continue
            if nxt.frame_count < int(settings.min_tracklet_frames):
                continue
            gap = int(nxt.start_frame) - int(prev.end_frame) - 1
            if gap < 0 or gap > max_gap:
                continue
            predicted = _predicted_center(prev, nxt.start_frame)
            dist = _distance(predicted, nxt.first.center_xy)
            if dist > max_dist:
                continue
            size_ratio = _size_ratio(prev.last.size_wh, nxt.first.size_wh)
            if size_ratio > float(settings.max_size_ratio):
                continue
            appearance_distance = None
            if settings.max_appearance_distance is not None:
                prev_feature = (appearance_features or {}).get(prev.local_track_id)
                next_feature = (appearance_features or {}).get(nxt.local_track_id)
                if prev_feature is None or next_feature is None:
                    continue
                appearance_distance = _feature_distance(prev_feature, next_feature)
                if appearance_distance > float(settings.max_appearance_distance):
                    continue
            gap_norm = gap / max(max_gap, 1)
            dist_norm = dist / max(max_dist, 1e-6)
            app_norm = 0.0
            if appearance_distance is not None:
                app_norm = appearance_distance / max(float(settings.max_appearance_distance), 1e-6)
            candidates.append(
                {
                    "previous_track_id": int(prev.local_track_id),
                    "next_track_id": int(nxt.local_track_id),
                    "gap_frames": int(gap),
                    "center_distance_px": float(dist),
                    "size_ratio": float(size_ratio),
                    "appearance_distance": (
                        float(appearance_distance) if appearance_distance is not None else None
                    ),
                    "score": float(
                        dist_norm
                        + 0.25 * gap_norm
                        + 0.15 * (size_ratio - 1.0)
                        + float(settings.appearance_weight) * app_norm
                    ),
                }
            )
    candidates.sort(
        key=lambda row: (
            float(row["score"]),
            int(row["gap_frames"]),
            float(row["center_distance_px"]),
            int(row["previous_track_id"]),
            int(row["next_track_id"]),
        )
    )
    return candidates


def _merge_mapping(
    tracklets: Dict[int, Tracklet],
    settings: StitchSettings,
    appearance_features: Optional[Dict[int, np.ndarray]] = None,
) -> Tuple[Dict[int, int], List[Dict[str, Any]]]:
    successor: Dict[int, int] = {}
    predecessor: Dict[int, int] = {}
    accepted: List[Dict[str, Any]] = []
    for pair in _candidate_pairs(tracklets, settings, appearance_features=appearance_features):
        prev_id = int(pair["previous_track_id"])
        next_id = int(pair["next_track_id"])
        if prev_id in successor or next_id in predecessor:
            continue
        successor[prev_id] = next_id
        predecessor[next_id] = prev_id
        accepted.append(pair)

    mapping = {local_id: local_id for local_id in tracklets}
    roots = [local_id for local_id in sorted(tracklets) if local_id not in predecessor]
    for root in roots:
        current = root
        while current in successor:
            nxt = successor[current]
            mapping[nxt] = root
            current = nxt
    return mapping, accepted


def stitch_player_tracks_payload(
    payload: Dict[str, Any],
    *,
    settings: StitchSettings,
    appearance_features: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[str, Any]:
    tracklets = _tracklets(payload)
    mapping, merges = _merge_mapping(tracklets, settings, appearance_features=appearance_features)
    out = json.loads(json.dumps(payload))
    remapped_count = 0
    for frame in out.get("frames", []):
        if not isinstance(frame, dict):
            continue
        for track in frame.get("tracks", []):
            if not isinstance(track, dict):
                continue
            if str(track.get("class_name", "")).lower() != "person":
                continue
            local_id = _safe_int(track.get("local_track_id"), -1)
            if local_id < 0:
                continue
            new_id = int(mapping.get(local_id, local_id))
            if new_id != local_id:
                remapped_count += 1
                track["pre_stitch_local_track_id"] = int(local_id)
                track["local_track_id"] = new_id

    out["tracklet_stitching"] = {
        "settings": settings.as_dict(),
        "source_tracklet_count": int(len(tracklets)),
        "appearance_feature_count": int(len(appearance_features or {})),
        "accepted_merge_count": int(len(merges)),
        "remapped_detection_count": int(remapped_count),
        "accepted_merges": merges,
    }
    return out


def stitch_player_tracks_json(
    *,
    source_json: Path,
    out_json: Path,
    settings: StitchSettings,
    video_path: Optional[Path] = None,
    appearance_samples_per_tracklet: int = 8,
    appearance_features: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[str, Any]:
    with source_json.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    features = appearance_features
    if settings.max_appearance_distance is not None and features is None:
        resolved_video = video_path or Path(str(payload.get("video_meta", {}).get("source_path", "")))
        if not resolved_video.exists():
            raise FileNotFoundError(
                "Appearance-aware stitching requires --video or video_meta.source_path."
            )
        features = build_tracklet_appearance_features(
            payload,
            resolved_video,
            samples_per_tracklet=int(appearance_samples_per_tracklet),
        )
    out = stitch_player_tracks_payload(payload, settings=settings, appearance_features=features)
    out["tracklet_stitching"]["source_json"] = str(source_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stitch fragmented per-camera player tracklets.")
    parser.add_argument("--source-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--max-gap-frames", type=int, default=30)
    parser.add_argument("--max-center-distance-px", type=float, default=140.0)
    parser.add_argument("--max-size-ratio", type=float, default=2.0)
    parser.add_argument("--min-tracklet-frames", type=int, default=1)
    parser.add_argument("--video", type=Path, default=None, help="Required for appearance-aware stitching.")
    parser.add_argument("--max-appearance-distance", type=float, default=None)
    parser.add_argument("--appearance-weight", type=float, default=0.5)
    parser.add_argument("--appearance-samples-per-tracklet", type=int, default=8)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    settings = StitchSettings(
        max_gap_frames=int(args.max_gap_frames),
        max_center_distance_px=float(args.max_center_distance_px),
        max_size_ratio=float(args.max_size_ratio),
        min_tracklet_frames=int(args.min_tracklet_frames),
        max_appearance_distance=args.max_appearance_distance,
        appearance_weight=float(args.appearance_weight),
    )
    out = stitch_player_tracks_json(
        source_json=args.source_json,
        out_json=args.out_json,
        settings=settings,
        video_path=args.video,
        appearance_samples_per_tracklet=int(args.appearance_samples_per_tracklet),
    )
    info = out["tracklet_stitching"]
    print("== Stitch Player Tracklets ==")
    print(f"source={args.source_json}")
    print(f"out={args.out_json}")
    print(
        f"tracklets={info['source_tracklet_count']} "
        f"merges={info['accepted_merge_count']} "
        f"remapped={info['remapped_detection_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
