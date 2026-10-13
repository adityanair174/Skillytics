"""Split local tracks at appearance change-points (GT-free de-crossing).

The oracle ceiling (``evaluate_player_tracking_global_identity_oracle``) is capped by
*impure* local tracks: one ByteTrack id that drifts across several players, almost always
at a crossing where the boxes overlap. Most of these swaps are smooth in image space
(no teleport, no temporal gap), so geometry cannot find them. The only signal that can,
without using GT, is appearance: the person inside the box changes.

This tool samples a per-detection appearance feature along each local track, runs an online
change-point detector over the sequence, and cuts the track wherever the appearance shifts
in a sustained way. Each segment becomes a new local track id. Over-splitting a pure track
is harmless to the identity ceiling (the oracle re-merges by dominant GT); the goal is only
to stop a single id from spanning two players.

The appearance feature defaults to the existing HSV torso histogram
(``_extract_torso_feature``), with generic CNN and OSNet person-ReID embeddings available
as opt-in alternatives. This keeps the measured torso baseline stable while allowing a
like-for-like learned-ReID de-crossing experiment for same-team crossings.
"""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from product_pipeline.stitch_player_tracklets import _crop_frame, _feature_distance, _safe_int
from product_pipeline.team_detection import _extract_torso_feature


def _load_payload(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_video_path(
    payload: Dict[str, Any],
    *,
    explicit: Optional[Path],
    repo_root: Path,
) -> Path:
    if explicit is not None:
        return explicit
    source = str(payload.get("video_meta", {}).get("source_path", "")).strip()
    if not source:
        raise ValueError("No --video given and detections JSON has no video_meta.source_path")
    candidate = Path(source)
    if not candidate.is_absolute():
        candidate = (repo_root / candidate).resolve()
    return candidate


# --- Appearance feature providers -------------------------------------------------
# A featurizer maps a per-frame batch of BGR crops to (feature_vector, valid_fraction)
# pairs. The change-point detector is feature-agnostic (cosine distance), so a torso
# color histogram and a learned CNN/ReID embedding are interchangeable here.

FeatureBatch = List[Tuple[np.ndarray, float]]


def _torso_featurizer(crops: Sequence[np.ndarray]) -> FeatureBatch:
    return [_extract_torso_feature(crop) for crop in crops]


_CNN_BACKBONES = {
    "mobilenet_v3_small": ("mobilenet_v3_small", "MobileNet_V3_Small_Weights"),
    "resnet18": ("resnet18", "ResNet18_Weights"),
}


class _CnnFeaturizer:
    """ImageNet-pretrained CNN embedding as a stand-in ReID feature (CPU, batched).

    This is a deliberate placeholder for a person-ReID-specific model (e.g. OSNet):
    swap the backbone for ReID weights and the rest of the splitter is unchanged.
    """

    def __init__(
        self,
        backbone: str = "mobilenet_v3_small",
        *,
        num_threads: int = 4,
        min_box_hw: Tuple[int, int] = (24, 12),
        size_hw: Tuple[int, int] = (256, 128),
    ) -> None:
        if backbone not in _CNN_BACKBONES:
            raise ValueError(f"Unsupported cnn backbone {backbone!r}; expected {sorted(_CNN_BACKBONES)}")
        import torch
        from torchvision import models

        self._torch = torch
        torch.set_num_threads(int(num_threads))
        ctor_name, weights_name = _CNN_BACKBONES[backbone]
        weights = getattr(models, weights_name).IMAGENET1K_V1
        model = getattr(models, ctor_name)(weights=weights)
        if hasattr(model, "classifier"):
            model.classifier = torch.nn.Identity()
        if hasattr(model, "fc"):
            model.fc = torch.nn.Identity()
        model.eval()
        self._model = model
        self._backbone = backbone
        self._size_hw = size_hw
        self._min_box_hw = min_box_hw
        self._mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        # One model call at a time, so cameras split at the same time can share the featurizer.
        self._lock = threading.Lock()

    def _embed(self, batch: "Any") -> np.ndarray:
        torch = self._torch
        with self._lock, torch.no_grad():
            if self._backbone == "resnet18":
                out = self._model(batch)
            else:
                feats = self._model.features(batch)
                out = torch.nn.functional.adaptive_avg_pool2d(feats, 1).flatten(1)
        return out.cpu().numpy().astype(np.float32)

    def __call__(self, crops: Sequence[np.ndarray]) -> FeatureBatch:
        torch = self._torch
        height, width = self._size_hw
        min_h, min_w = self._min_box_hw
        tensors: List[Any] = []
        valid_index: List[int] = []
        for index, crop in enumerate(crops):
            if crop is None or crop.size == 0 or crop.shape[0] < min_h or crop.shape[1] < min_w:
                continue
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (width, height))
            tensors.append(torch.from_numpy(resized).float().permute(2, 0, 1) / 255.0)
            valid_index.append(index)

        results: FeatureBatch = [(np.zeros(1, dtype=np.float32), 0.0) for _ in crops]
        if tensors:
            batch = (torch.stack(tensors, dim=0) - self._mean) / self._std
            embeddings = self._embed(batch)
            for row, index in enumerate(valid_index):
                vector = embeddings[row]
                norm = float(np.linalg.norm(vector))
                if norm > 1e-8:
                    vector = (vector / norm).astype(np.float32)
                results[index] = (vector.astype(np.float32), 1.0)
        return results


def _make_featurizer(feature: str, *, cnn_backbone: str, num_threads: int, device: str = "cpu"):
    """`device` applies to OSNet only (the GPU compute profile passes "cuda")."""
    if feature == "torso":
        return _torso_featurizer
    if feature == "cnn":
        return _CnnFeaturizer(cnn_backbone, num_threads=num_threads)
    if feature == "osnet":
        # Imported lazily to avoid loading torch/OSNet for the frozen torso default.
        # merge_player_tracklets_reid already owns the validated OSNet weights and
        # preprocessing used by the downstream association stage; reusing it here
        # makes the splitter/merger A/B genuinely like-for-like.
        from product_pipeline.merge_player_tracklets_reid import _OsnetFeaturizer

        return _OsnetFeaturizer(num_threads=num_threads, device=device)
    raise ValueError(f"Unsupported feature {feature!r}; expected 'torso', 'cnn', or 'osnet'")


def _track_boxes(payload: Dict[str, Any]) -> Dict[int, List[Tuple[int, List[float]]]]:
    """local_track_id -> sorted list of (frame_index, bbox_xyxy) for person tracks."""
    boxes: Dict[int, List[Tuple[int, List[float]]]] = {}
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
            bbox = track.get("bbox_xyxy")
            if bbox is None:
                continue
            boxes.setdefault(local_id, []).append((frame_index, [float(v) for v in bbox]))
    for local_id in boxes:
        boxes[local_id].sort(key=lambda row: row[0])
    return boxes


def _collect_features(
    track_boxes: Dict[int, List[Tuple[int, List[float]]]],
    video_path: Path,
    *,
    stride: int,
    min_valid_fraction: float,
    featurizer: Callable[[Sequence[np.ndarray]], FeatureBatch],
) -> Dict[int, List[Tuple[int, np.ndarray]]]:
    """Sample an appearance feature along each track in a single sequential video pass.

    Crops for a frame are featurized as one batch (lets a CNN/ReID featurizer amortize).
    """
    stride = max(1, int(stride))
    # frame_index -> [(local_id, bbox)] but only at stride positions for that track.
    wanted: Dict[int, List[Tuple[int, List[float]]]] = {}
    for local_id, rows in track_boxes.items():
        for position, (frame_index, bbox) in enumerate(rows):
            if position % stride != 0:
                continue
            wanted.setdefault(int(frame_index), []).append((int(local_id), bbox))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    max_needed = max(wanted) if wanted else -1
    features: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    try:
        frame_index = 0
        while frame_index <= max_needed:
            if frame_index not in wanted:
                if not cap.grab():
                    break
                frame_index += 1
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            entries = wanted[frame_index]
            crops = [_crop_frame(frame, bbox) for _local_id, bbox in entries]
            for (local_id, _bbox), (feature, valid_fraction) in zip(entries, featurizer(crops)):
                if valid_fraction >= float(min_valid_fraction):
                    features.setdefault(int(local_id), []).append((frame_index, feature))
            frame_index += 1
    finally:
        cap.release()
    for local_id in features:
        features[local_id].sort(key=lambda row: row[0])
    return features


def _normalized_mean(feats: Sequence[np.ndarray]) -> np.ndarray:
    mean = np.mean(np.stack(feats, axis=0), axis=0).astype(np.float32)
    norm = float(np.linalg.norm(mean))
    if norm > 1e-8:
        mean = (mean / norm).astype(np.float32)
    return mean


def _change_points(
    samples: List[Tuple[int, np.ndarray]],
    *,
    change_threshold: float,
    persistence: int,
    window: int,
) -> List[int]:
    """Online change-point detection over an appearance-feature sequence.

    Returns the frame indices at which a new segment starts (boundaries), confirmed only
    when the appearance stays shifted for ``persistence`` consecutive samples.
    """
    if len(samples) <= int(persistence):
        return []
    window = max(1, int(window))
    persistence = max(1, int(persistence))

    boundaries: List[int] = []
    ref_buffer: List[np.ndarray] = [samples[0][1]]
    reference = _normalized_mean(ref_buffer)
    pending: List[Tuple[int, np.ndarray]] = []

    for frame_index, feature in samples[1:]:
        distance = _feature_distance(feature, reference)
        if distance > float(change_threshold):
            pending.append((frame_index, feature))
            if len(pending) >= persistence:
                boundaries.append(int(pending[0][0]))
                ref_buffer = [f for _, f in pending]
                reference = _normalized_mean(ref_buffer)
                pending = []
        else:
            pending = []
            ref_buffer.append(feature)
            reference = _normalized_mean(ref_buffer[-window:])
    return boundaries


def split_tracklets(
    payload: Dict[str, Any],
    video_path: Path,
    *,
    featurizer: Optional[Callable[[Sequence[np.ndarray]], FeatureBatch]] = None,
    feature_name: str = "torso",
    features: Optional[Dict[int, List[Tuple[int, np.ndarray]]]] = None,
    stride: int = 3,
    change_threshold: float = 0.35,
    persistence: int = 2,
    window: int = 8,
    min_valid_fraction: float = 0.10,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return a new detections payload with appearance-split local ids, plus a report.

    Pass precomputed ``features`` (from ``_collect_features``) to reuse one expensive video
    pass across a change-threshold sweep.
    """
    if featurizer is None:
        featurizer = _torso_featurizer
    track_boxes = _track_boxes(payload)
    if features is None:
        features = _collect_features(
            track_boxes,
            video_path,
            stride=stride,
            min_valid_fraction=min_valid_fraction,
            featurizer=featurizer,
        )

    # original local_id -> sorted boundary frame indices.
    boundaries_by_track: Dict[int, List[int]] = {}
    for local_id in sorted(track_boxes):
        samples = features.get(local_id, [])
        boundaries_by_track[local_id] = _change_points(
            samples,
            change_threshold=change_threshold,
            persistence=persistence,
            window=window,
        )

    # Assign a fresh contiguous id to every (original_id, segment) pair.
    next_id = 0
    remap: Dict[Tuple[int, int], int] = {}  # (original_id, segment_index) -> new id
    segments_report: List[Dict[str, Any]] = []
    for local_id in sorted(track_boxes):
        boundaries = boundaries_by_track[local_id]
        segment_count = len(boundaries) + 1
        for segment_index in range(segment_count):
            remap[(local_id, segment_index)] = next_id
            next_id += 1
        if segment_count > 1:
            segments_report.append(
                {
                    "original_local_track_id": int(local_id),
                    "segment_count": int(segment_count),
                    "boundary_frame_indices": [int(b) for b in boundaries],
                }
            )

    def _segment_index(local_id: int, frame_index: int) -> int:
        boundaries = boundaries_by_track.get(local_id, [])
        index = 0
        for boundary in boundaries:
            if frame_index >= boundary:
                index += 1
            else:
                break
        return index

    new_frames: List[Dict[str, Any]] = []
    for frame in payload.get("frames", []):
        if not isinstance(frame, dict):
            new_frames.append(frame)
            continue
        frame_index = _safe_int(frame.get("frame_index"), -1)
        new_tracks: List[Dict[str, Any]] = []
        for track in frame.get("tracks", []):
            if not isinstance(track, dict):
                new_tracks.append(track)
                continue
            local_id = _safe_int(track.get("local_track_id"), -1)
            if str(track.get("class_name", "")).lower() != "person" or local_id < 0:
                new_tracks.append(track)
                continue
            new_track = dict(track)
            segment_index = _segment_index(local_id, int(frame_index))
            new_track["local_track_id"] = int(remap[(local_id, segment_index)])
            new_track["source_local_track_id"] = int(local_id)
            new_tracks.append(new_track)
        new_frame = dict(frame)
        new_frame["tracks"] = new_tracks
        new_frames.append(new_frame)

    new_payload = dict(payload)
    new_payload["frames"] = new_frames

    report = {
        "input_local_track_count": int(len(track_boxes)),
        "output_local_track_count": int(next_id),
        "tracks_split_count": int(len(segments_report)),
        "new_segment_count": int(next_id - len(track_boxes)),
        "settings": {
            "feature": str(feature_name),
            "stride": int(stride),
            "change_threshold": float(change_threshold),
            "persistence": int(persistence),
            "window": int(window),
            "min_valid_fraction": float(min_valid_fraction),
        },
        "splits": segments_report,
    }
    return new_payload, report


def split_clip(
    detections_json: Path,
    *,
    out_json: Path,
    video: Optional[Path],
    repo_root: Path,
    stride: int,
    change_threshold: float,
    persistence: int,
    window: int,
    min_valid_fraction: float,
    featurizer: Optional[Callable[[Sequence[np.ndarray]], FeatureBatch]] = None,
    feature_name: str = "torso",
) -> Dict[str, Any]:
    payload = _load_payload(detections_json)
    video_path = _resolve_video_path(payload, explicit=video, repo_root=repo_root)
    new_payload, report = split_tracklets(
        payload,
        video_path,
        featurizer=featurizer,
        feature_name=feature_name,
        stride=stride,
        change_threshold=change_threshold,
        persistence=persistence,
        window=window,
        min_valid_fraction=min_valid_fraction,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(new_payload), encoding="utf-8")
    report["detections_json"] = str(detections_json)
    report["out_json"] = str(out_json)
    report["video_path"] = str(video_path)
    return report


def split_pack(
    manifest_json: Path,
    *,
    out_dir: Path,
    repo_root: Path,
    stride: int,
    change_threshold: float,
    persistence: int,
    window: int,
    min_valid_fraction: float,
    featurizer: Optional[Callable[[Sequence[np.ndarray]], FeatureBatch]] = None,
    feature_name: str = "torso",
) -> Dict[str, Any]:
    manifest = _load_payload(manifest_json)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_clips: List[Dict[str, Any]] = []
    clip_reports: List[Dict[str, Any]] = []
    for clip in manifest.get("clips", []):
        if not isinstance(clip, dict):
            continue
        clip_id = str(clip.get("clip_id", "clip"))
        detections_json = Path(str(clip.get("detections_json", "")))
        if not detections_json.is_absolute():
            detections_json = (repo_root / detections_json).resolve()
        if not detections_json.exists():
            continue
        out_json = out_dir / f"{clip_id}.split_tracks.json"
        report = split_clip(
            detections_json,
            out_json=out_json,
            video=None,
            repo_root=repo_root,
            stride=stride,
            change_threshold=change_threshold,
            persistence=persistence,
            window=window,
            min_valid_fraction=min_valid_fraction,
            featurizer=featurizer,
            feature_name=feature_name,
        )
        report["clip_id"] = clip_id
        clip_reports.append(report)
        new_clip = dict(clip)
        new_clip["detections_json"] = str(out_json)
        new_clips.append(new_clip)

    new_manifest = dict(manifest)
    new_manifest["clips"] = new_clips
    base_candidate = str(manifest.get("candidate_id", "candidate"))
    new_manifest["candidate_id"] = f"{base_candidate}_split_{feature_name}"
    manifest_out = out_dir / "manifest.json"
    manifest_out.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")

    summary = {
        "manifest_json": str(manifest_json),
        "out_manifest_json": str(manifest_out),
        "clip_reports": clip_reports,
        "total_input_tracks": int(sum(r["input_local_track_count"] for r in clip_reports)),
        "total_output_tracks": int(sum(r["output_local_track_count"] for r in clip_reports)),
        "total_tracks_split": int(sum(r["tracks_split_count"] for r in clip_reports)),
    }
    (out_dir / "split_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Split impure local tracks at appearance change-points (GT-free de-crossing)."
    )
    parser.add_argument("--detections-json", type=Path, default=None)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--manifest-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--feature", choices=["torso", "cnn", "osnet"], default="torso")
    parser.add_argument("--cnn-backbone", choices=sorted(_CNN_BACKBONES), default="mobilenet_v3_small")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--change-threshold", type=float, default=0.35)
    parser.add_argument("--persistence", type=int, default=2)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--min-valid-fraction", type=float, default=0.10)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    featurizer = _make_featurizer(
        args.feature,
        cnn_backbone=args.cnn_backbone,
        num_threads=int(args.num_threads),
    )
    common = dict(
        repo_root=args.repo_root,
        featurizer=featurizer,
        feature_name=str(args.feature),
        stride=int(args.stride),
        change_threshold=float(args.change_threshold),
        persistence=int(args.persistence),
        window=int(args.window),
        min_valid_fraction=float(args.min_valid_fraction),
    )
    if args.manifest_json is not None:
        if args.out_dir is None:
            raise SystemExit("--manifest-json requires --out-dir")
        summary = split_pack(args.manifest_json, out_dir=args.out_dir, **common)
        print("== Player Tracklet Appearance Split (pack) ==")
        print(
            f"clips={len(summary['clip_reports'])} "
            f"tracks {summary['total_input_tracks']} -> {summary['total_output_tracks']} "
            f"(split {summary['total_tracks_split']})"
        )
        print(f"Saved candidate manifest: {summary['out_manifest_json']}")
        return 0

    if args.detections_json is None:
        raise SystemExit("Provide either --manifest-json/--out-dir or --detections-json/--out-json")
    out_json = args.out_json or args.detections_json.with_suffix(".split_tracks.json")
    report = split_clip(args.detections_json, out_json=out_json, video=args.video, **common)
    print("== Player Tracklet Appearance Split (clip) ==")
    print(
        f"tracks {report['input_local_track_count']} -> {report['output_local_track_count']} "
        f"(split {report['tracks_split_count']})"
    )
    print(f"Saved split detections: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
