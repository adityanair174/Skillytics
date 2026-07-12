"""Appearance-aware merge of (de-crossed) local tracks into global player identities.

De-crossing produces pure but over-fragmented tracks. The existing geometry-only associator
cannot rejoin them, so actual global IDF1 drops below baseline even though the oracle ceiling
rises. This tool closes that ceiling-vs-actual gap by merging tracks with:

- appearance similarity (a per-track ReID embedding; pluggable torso/cnn, OSNet-ready),
- a hard constraint that two tracks overlapping in time within the *same camera* are
  different players and may never merge,
- field-space proximity gating for cross-camera links (same player seen by both cameras
  sits at the same field position at co-observed frames).

Merging is greedy agglomerative over candidate pairs ordered by cost, with union-find that
rejects any merge violating the same-camera temporal-overlap constraint. Each resulting
cluster is one ``global_player_id``; reassociated detections + a candidate manifest are
written for the standard global-identity evaluator.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from product_pipeline.evaluate_player_tracking_gt_pack import _load_manifest
from product_pipeline.split_player_impure_tracklets import (
    FeatureBatch,
    _collect_features,
    _load_payload,
    _make_featurizer,
    _resolve_video_path,
    _safe_int,
    _track_boxes,
)
from product_pipeline.stitch_player_tracklets import _feature_distance


# Person-ReID embedding: OSNet-IBN trained on MSMT17 (combineall) — the most
# domain-generalizable public OSNet, fetched via huggingface_hub (no venv install).
_OSNET_DEFAULT_REPO = "kaiyangzhou/osnet"
_OSNET_DEFAULT_FILE = (
    "osnet_ibn_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_"
    "softmax_labelsmooth_flip_jitter.pth"
)
_OSNET_NUM_CLASSES = 4101  # MSMT17-combineall identity count (matches the classifier head)


class _OsnetFeaturizer:
    """Per-crop OSNet person-ReID embedding (CPU, batched). Vendored arch + HF weights."""

    def __init__(
        self,
        repo: str = _OSNET_DEFAULT_REPO,
        weight_file: str = _OSNET_DEFAULT_FILE,
        *,
        num_threads: int = 4,
        min_box_hw: Tuple[int, int] = (24, 12),
        size_hw: Tuple[int, int] = (256, 128),
    ) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        from product_pipeline.vendor.osnet import osnet_ibn_x1_0

        self._torch = torch
        torch.set_num_threads(int(num_threads))
        # Product runs are offline-first. Avoid a network HEAD request when the
        # validated checkpoint is already cached; fall back to the normal
        # downloader only for a first-time setup.
        try:
            weight_path = hf_hub_download(repo, weight_file, local_files_only=True)
        except LocalEntryNotFoundError:
            weight_path = hf_hub_download(repo, weight_file)
        model = osnet_ibn_x1_0(num_classes=_OSNET_NUM_CLASSES, pretrained=False, loss="softmax")
        state = torch.load(weight_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
        model.eval()
        self._model = model
        self._size_hw = size_hw
        self._min_box_hw = min_box_hw
        self._mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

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
            with torch.no_grad():
                embeddings = self._model(batch).cpu().numpy().astype(np.float32)
            for row, index in enumerate(valid_index):
                vector = embeddings[row]
                norm = float(np.linalg.norm(vector))
                if norm > 1e-8:
                    vector = (vector / norm).astype(np.float32)
                results[index] = (vector.astype(np.float32), 1.0)
        return results


def _merge_featurizer(
    feature: str,
    *,
    cnn_backbone: str,
    num_threads: int,
    osnet_repo: str = _OSNET_DEFAULT_REPO,
    osnet_weight_file: str = _OSNET_DEFAULT_FILE,
) -> Callable[[Sequence[np.ndarray]], FeatureBatch]:
    if feature == "osnet":
        return _OsnetFeaturizer(osnet_repo, osnet_weight_file, num_threads=num_threads)
    return _make_featurizer(feature, cnn_backbone=cnn_backbone, num_threads=num_threads)


@dataclass
class TrackRecord:
    key: Tuple[str, int]  # (clip_id, local_track_id)
    clip_id: str
    camera: str
    frames: set  # frame indices
    start_frame: int
    end_frame: int
    embedding: Optional[np.ndarray]
    field_xy_by_frame: Dict[int, Tuple[float, float]]
    detection_count: int


@dataclass
class _Cluster:
    members: List[int] = field(default_factory=list)
    frames_by_camera: Dict[str, set] = field(default_factory=dict)


def _field_xy_by_track(payload: Dict[str, Any]) -> Dict[int, Dict[int, Tuple[float, float]]]:
    out: Dict[int, Dict[int, Tuple[float, float]]] = {}
    for frame in payload.get("frames", []):
        if not isinstance(frame, dict):
            continue
        frame_index = _safe_int(frame.get("frame_index"), -1)
        if frame_index < 0:
            continue
        for track in frame.get("tracks", []):
            if not isinstance(track, dict) or str(track.get("class_name", "")).lower() != "person":
                continue
            local_id = _safe_int(track.get("local_track_id"), -1)
            if local_id < 0:
                continue
            xy = track.get("field_xy_m")
            if xy is None or len(xy) != 2:
                continue
            out.setdefault(local_id, {})[int(frame_index)] = (float(xy[0]), float(xy[1]))
    return out


def _build_track_records(
    manifest: Dict[str, Any],
    *,
    repo_root: Path,
    featurizer: Callable[[Sequence[np.ndarray]], FeatureBatch],
    stride: int,
    min_valid_fraction: float,
    min_track_frames: int,
    features_cache: Optional[Dict[str, Dict[int, List[Tuple[int, np.ndarray]]]]] = None,
) -> List[TrackRecord]:
    records: List[TrackRecord] = []
    for clip in manifest.get("clips", []):
        if not isinstance(clip, dict):
            continue
        clip_id = str(clip.get("clip_id", "clip"))
        camera = str(clip.get("camera", clip.get("side", "unknown")))
        det = Path(str(clip.get("detections_json", "")))
        if not det.is_absolute():
            det = (repo_root / det).resolve()
        if not det.exists():
            continue
        payload = _load_payload(det)
        track_boxes = _track_boxes(payload)
        field_xy = _field_xy_by_track(payload)
        if features_cache is not None and clip_id in features_cache:
            feats = features_cache[clip_id]
        else:
            video = _resolve_video_path(payload, explicit=None, repo_root=repo_root)
            feats = _collect_features(
                track_boxes,
                video,
                stride=stride,
                min_valid_fraction=min_valid_fraction,
                featurizer=featurizer,
            )
            if features_cache is not None:
                features_cache[clip_id] = feats
        for local_id, rows in track_boxes.items():
            if len(rows) < int(min_track_frames):
                continue
            frame_indices = {int(fi) for fi, _bbox in rows}
            samples = feats.get(local_id, [])
            embedding = None
            if samples:
                embedding = _normalize(np.mean(np.stack([v for _f, v in samples], 0), axis=0))
            records.append(
                TrackRecord(
                    key=(clip_id, int(local_id)),
                    clip_id=clip_id,
                    camera=camera,
                    frames=frame_indices,
                    start_frame=min(frame_indices),
                    end_frame=max(frame_indices),
                    embedding=embedding,
                    field_xy_by_frame=field_xy.get(local_id, {}),
                    detection_count=len(rows),
                )
            )
    return records


def _normalize(vec: np.ndarray) -> np.ndarray:
    vec = vec.astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 1e-8 else vec


def _median_field_distance(a: TrackRecord, b: TrackRecord) -> Optional[float]:
    shared = set(a.field_xy_by_frame) & set(b.field_xy_by_frame)
    if not shared:
        return None
    dists = []
    for frame_index in shared:
        ax, ay = a.field_xy_by_frame[frame_index]
        bx, by = b.field_xy_by_frame[frame_index]
        dists.append(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5)
    return float(np.median(dists)) if dists else None


def _candidate_pairs(
    records: Sequence[TrackRecord],
    *,
    appearance_distance_max: float,
    field_distance_max_m: float,
    appearance_weight: float,
    min_cooccurrence_frames: int,
) -> List[Tuple[float, int, int]]:
    pairs: List[Tuple[float, int, int]] = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            a, b = records[i], records[j]
            same_camera = a.camera == b.camera
            if same_camera and (a.frames & b.frames):
                continue  # simultaneous in one camera -> different players
            app = (
                _feature_distance(a.embedding, b.embedding)
                if a.embedding is not None and b.embedding is not None
                else None
            )
            if same_camera:
                # temporal re-id within a camera: appearance must agree.
                if app is None or app > appearance_distance_max:
                    continue
                cost = app
            else:
                field_distance = _median_field_distance(a, b)
                shared = len(set(a.field_xy_by_frame) & set(b.field_xy_by_frame))
                if field_distance is None or shared < int(min_cooccurrence_frames):
                    continue
                if field_distance > field_distance_max_m:
                    continue
                if app is not None and app > appearance_distance_max:
                    continue
                field_term = field_distance / max(field_distance_max_m, 1e-6)
                app_term = app if app is not None else 0.5
                cost = appearance_weight * app_term + (1.0 - appearance_weight) * field_term
            pairs.append((float(cost), i, j))
    pairs.sort(key=lambda row: row[0])
    return pairs


def _merge_clusters(
    records: Sequence[TrackRecord],
    pairs: Sequence[Tuple[float, int, int]],
    *,
    same_camera_overlap_tolerance_frames: int = 0,
) -> List[int]:
    parent = list(range(len(records)))
    clusters: Dict[int, _Cluster] = {}
    for idx, rec in enumerate(records):
        clusters[idx] = _Cluster(members=[idx], frames_by_camera={rec.camera: set(rec.frames)})

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _cost, i, j in pairs:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        ci, cj = clusters[ri], clusters[rj]
        # Reject a merge if it would put two same-camera tracks at the same time in one
        # cluster. A tiny tolerance can admit tracker handoffs whose old/new ids coexist
        # for one boundary frame, while sustained overlaps remain a hard contradiction.
        conflict = False
        for camera, frames in cj.frames_by_camera.items():
            overlap = ci.frames_by_camera.get(camera, set()) & frames
            if len(overlap) > int(same_camera_overlap_tolerance_frames):
                conflict = True
                break
        if conflict:
            continue
        parent[rj] = ri
        ci.members.extend(cj.members)
        for camera, frames in cj.frames_by_camera.items():
            ci.frames_by_camera.setdefault(camera, set()).update(frames)
        del clusters[rj]

    labels = [0] * len(records)
    next_global = 1
    root_to_global: Dict[int, int] = {}
    for idx in range(len(records)):
        root = find(idx)
        if root not in root_to_global:
            root_to_global[root] = next_global
            next_global += 1
        labels[idx] = root_to_global[root]
    return labels


def _write_reassociated(
    manifest: Dict[str, Any],
    records: Sequence[TrackRecord],
    labels: Sequence[int],
    *,
    out_dir: Path,
    repo_root: Path,
) -> Dict[str, Any]:
    global_by_key = {rec.key: int(label) for rec, label in zip(records, labels)}
    detections_dir = out_dir / "detections"
    detections_dir.mkdir(parents=True, exist_ok=True)
    new_clips: List[Dict[str, Any]] = []
    for clip in manifest.get("clips", []):
        if not isinstance(clip, dict):
            continue
        clip_id = str(clip.get("clip_id", "clip"))
        det = Path(str(clip.get("detections_json", "")))
        if not det.is_absolute():
            det = (repo_root / det).resolve()
        payload = _load_payload(det)
        for frame in payload.get("frames", []):
            if not isinstance(frame, dict):
                continue
            for track in frame.get("tracks", []):
                if not isinstance(track, dict) or str(track.get("class_name", "")).lower() != "person":
                    continue
                local_id = _safe_int(track.get("local_track_id"), -1)
                gid = global_by_key.get((clip_id, local_id))
                if gid is not None:
                    track["global_player_id"] = int(gid)
        out_json = detections_dir / f"{clip_id}.merged.tracks.json"
        out_json.write_text(json.dumps(payload), encoding="utf-8")
        new_clip = dict(clip)
        new_clip["detections_json"] = str(out_json)
        new_clips.append(new_clip)
    new_manifest = dict(manifest)
    new_manifest["clips"] = new_clips
    new_manifest["candidate_id"] = f"{manifest.get('candidate_id', 'candidate')}_reid_merged"
    manifest_out = out_dir / "manifest.json"
    manifest_out.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
    return {"out_manifest_json": str(manifest_out)}


def merge_pack(
    manifest_json: Path,
    *,
    out_dir: Path,
    repo_root: Path,
    feature: str = "torso",
    cnn_backbone: str = "mobilenet_v3_small",
    osnet_repo: str = _OSNET_DEFAULT_REPO,
    osnet_weight_file: str = _OSNET_DEFAULT_FILE,
    num_threads: int = 4,
    stride: int = 3,
    min_valid_fraction: float = 0.10,
    min_track_frames: int = 5,
    appearance_distance_max: float = 0.5,
    field_distance_max_m: float = 2.5,
    appearance_weight: float = 0.6,
    min_cooccurrence_frames: int = 3,
    features_cache: Optional[Dict[str, Dict[int, List[Tuple[int, np.ndarray]]]]] = None,
) -> Dict[str, Any]:
    manifest = _load_manifest(manifest_json)
    featurizer = _merge_featurizer(
        feature,
        cnn_backbone=cnn_backbone,
        num_threads=num_threads,
        osnet_repo=osnet_repo,
        osnet_weight_file=osnet_weight_file,
    )
    records = _build_track_records(
        manifest,
        repo_root=repo_root,
        featurizer=featurizer,
        stride=stride,
        min_valid_fraction=min_valid_fraction,
        min_track_frames=min_track_frames,
        features_cache=features_cache,
    )
    pairs = _candidate_pairs(
        records,
        appearance_distance_max=appearance_distance_max,
        field_distance_max_m=field_distance_max_m,
        appearance_weight=appearance_weight,
        min_cooccurrence_frames=min_cooccurrence_frames,
    )
    labels = _merge_clusters(records, pairs)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = _write_reassociated(manifest, records, labels, out_dir=out_dir, repo_root=repo_root)
    summary = {
        "manifest_json": str(manifest_json),
        "feature": feature,
        "input_track_count": int(len(records)),
        "global_identity_count": int(len(set(labels))),
        "candidate_pair_count": int(len(pairs)),
        "settings": {
            "stride": int(stride),
            "min_track_frames": int(min_track_frames),
            "appearance_distance_max": float(appearance_distance_max),
            "field_distance_max_m": float(field_distance_max_m),
            "appearance_weight": float(appearance_weight),
            "min_cooccurrence_frames": int(min_cooccurrence_frames),
        },
        **written,
    }
    (out_dir / "merge_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge de-crossed local tracks into global identities by appearance + geometry."
    )
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--feature", choices=["torso", "cnn", "osnet"], default="torso")
    parser.add_argument("--cnn-backbone", default="mobilenet_v3_small")
    parser.add_argument("--osnet-repo", default=_OSNET_DEFAULT_REPO)
    parser.add_argument("--osnet-weight-file", default=_OSNET_DEFAULT_FILE)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--min-track-frames", type=int, default=5)
    parser.add_argument("--appearance-distance-max", type=float, default=0.5)
    parser.add_argument("--field-distance-max-m", type=float, default=2.5)
    parser.add_argument("--appearance-weight", type=float, default=0.6)
    parser.add_argument("--min-cooccurrence-frames", type=int, default=3)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary = merge_pack(
        args.manifest_json,
        out_dir=args.out_dir,
        repo_root=args.repo_root,
        feature=str(args.feature),
        cnn_backbone=str(args.cnn_backbone),
        osnet_repo=str(args.osnet_repo),
        osnet_weight_file=str(args.osnet_weight_file),
        num_threads=int(args.num_threads),
        stride=int(args.stride),
        min_track_frames=int(args.min_track_frames),
        appearance_distance_max=float(args.appearance_distance_max),
        field_distance_max_m=float(args.field_distance_max_m),
        appearance_weight=float(args.appearance_weight),
        min_cooccurrence_frames=int(args.min_cooccurrence_frames),
    )
    print("== Player Tracklet ReID Merge ==")
    print(
        f"feature={summary['feature']} tracks={summary['input_track_count']} "
        f"-> global_ids={summary['global_identity_count']} (pairs={summary['candidate_pair_count']})"
    )
    print(f"Saved candidate manifest: {summary['out_manifest_json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
