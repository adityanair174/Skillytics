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
rejects any merge violating the same-camera temporal-overlap constraint or the configured
cross-camera cluster-consistency gate. Each resulting cluster is one ``global_player_id``;
reassociated detections + a candidate manifest are written for the standard global-identity
evaluator.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import threading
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
    "osnet_ibn_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth"
)
_OSNET_NUM_CLASSES = 4101  # MSMT17-combineall identity count (matches the classifier head)
_OSNET_EXPECTED_SHA256 = "2aca54945043301c82fe1a08bb22b045adb0c210673cb8319f0d4f44778f0566"
_OSNET_LOCAL_ALIAS = Path(__file__).resolve().parents[3] / "models" / "osnet-ibn-x1-0-msmt17.pth"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_osnet_checkpoint(path: Path, expected_sha256: str) -> Path:
    actual_sha256 = _sha256(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "OSNet checkpoint checksum mismatch: "
            f"path={path}, expected_sha256={expected_sha256}, "
            f"actual_sha256={actual_sha256}. Remove the invalid file and "
            "provision the requested checkpoint again."
        )
    return path


def resolve_osnet_checkpoint(
    *,
    allow_download: bool,
    local_alias: Path | None = None,
    repo: str = _OSNET_DEFAULT_REPO,
    weight_file: str = _OSNET_DEFAULT_FILE,
    expected_sha256: str | None = None,
) -> Path:
    """Resolve an OSNet checkpoint, pinning the product default by checksum.

    Product runs call this with downloads disabled during preflight so an
    unavailable ReID model cannot fail after detector/tracker work has finished.
    Standalone research tools retain custom repo/file overrides and their
    previous first-use download behavior.
    """
    pinned_default = repo == _OSNET_DEFAULT_REPO and weight_file == _OSNET_DEFAULT_FILE
    if expected_sha256 is None and pinned_default:
        expected_sha256 = _OSNET_EXPECTED_SHA256
    alias = Path(local_alias) if local_alias is not None else (_OSNET_LOCAL_ALIAS if pinned_default else None)
    if alias is not None and alias.is_file():
        if expected_sha256 is not None:
            return _validate_osnet_checkpoint(alias, expected_sha256)
        return alias

    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import LocalEntryNotFoundError
    except ImportError as exc:
        expected_location = f" at {alias}" if alias is not None else ""
        raise FileNotFoundError(
            "OSNet ReID checkpoint is not provisioned and huggingface_hub is "
            f"unavailable. Expected the requested checkpoint{expected_location}."
        ) from exc

    try:
        cached_path = Path(hf_hub_download(repo, weight_file, local_files_only=True))
    except LocalEntryNotFoundError as exc:
        if not allow_download:
            alias_instruction = (
                f"Copy or symlink the pinned checkpoint to {alias} before starting the pipeline. "
                if alias is not None
                else "Provision the requested checkpoint in the Hugging Face cache. "
            )
            checksum_instruction = f"Expected sha256: {expected_sha256}. " if expected_sha256 is not None else ""
            raise FileNotFoundError(
                "OSNet ReID checkpoint is not provisioned. "
                f"{alias_instruction}{checksum_instruction}Use "
                "--identity-mode geometry for an intentional offline run "
                "without ReID."
            ) from exc
        cached_path = Path(hf_hub_download(repo, weight_file))
    if expected_sha256 is not None:
        return _validate_osnet_checkpoint(cached_path, expected_sha256)
    return cached_path


class _OsnetFeaturizer:
    """Per-crop OSNet person-ReID embedding (batched; CPU unless the GPU compute profile asks for
    "cuda"). Vendored arch + HF weights."""

    def __init__(
        self,
        repo: str = _OSNET_DEFAULT_REPO,
        weight_file: str = _OSNET_DEFAULT_FILE,
        *,
        num_threads: int = 4,
        min_box_hw: Tuple[int, int] = (24, 12),
        size_hw: Tuple[int, int] = (256, 128),
        device: str = "cpu",
    ) -> None:
        import torch

        from product_pipeline.vendor.osnet import osnet_ibn_x1_0

        self._torch = torch
        torch.set_num_threads(int(num_threads))
        weight_path = resolve_osnet_checkpoint(
            allow_download=True,
            repo=repo,
            weight_file=weight_file,
        )
        model = osnet_ibn_x1_0(num_classes=_OSNET_NUM_CLASSES, pretrained=False, loss="softmax")
        state = torch.load(weight_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
        model.eval()
        self._device = torch.device(device)
        self._model = model.to(self._device)
        self._size_hw = size_hw
        self._min_box_hw = min_box_hw
        self._mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self._device)
        self._std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self._device)
        # One model call at a time, so cameras split at the same time can share the featurizer.
        self._lock = threading.Lock()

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
            batch = (torch.stack(tensors, dim=0).to(self._device) - self._mean) / self._std
            with self._lock, torch.no_grad():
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
    device: str = "cpu",
) -> Callable[[Sequence[np.ndarray]], FeatureBatch]:
    if feature == "osnet":
        return _OsnetFeaturizer(osnet_repo, osnet_weight_file, num_threads=num_threads, device=device)
    return _make_featurizer(feature, cnn_backbone=cnn_backbone, num_threads=num_threads, device=device)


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
class _FrameRuns:
    """A set of frame indices as sorted, disjoint, non-adjacent runs of frames [start, end]."""

    starts: List[int]
    ends: List[int]

    @classmethod
    def of(cls, frames: Any) -> "_FrameRuns":
        starts: List[int] = []
        ends: List[int] = []
        for frame in sorted(int(f) for f in frames):
            if ends and frame == ends[-1] + 1:
                ends[-1] = frame
            elif not ends or frame > ends[-1]:
                starts.append(frame)
                ends.append(frame)
        return cls(starts, ends)

    def shares_more_than(self, other: "_FrameRuns", limit: int) -> bool:
        """Whether the two sets have more than `limit` frames in common; stops counting there."""
        small, large = (self, other) if len(self.starts) <= len(other.starts) else (other, self)
        shared = 0
        for start, end in zip(small.starts, small.ends):
            k = bisect.bisect_left(large.ends, start)
            while k < len(large.starts) and large.starts[k] <= end:
                shared += min(end, large.ends[k]) - max(start, large.starts[k]) + 1
                if shared > limit:
                    return True
                k += 1
        return False

    def union(self, other: "_FrameRuns") -> "_FrameRuns":
        starts: List[int] = []
        ends: List[int] = []
        for start, end in sorted(zip(self.starts + other.starts, self.ends + other.ends)):
            if ends and start <= ends[-1] + 1:
                ends[-1] = max(ends[-1], end)
            else:
                starts.append(start)
                ends.append(end)
        return _FrameRuns(starts, ends)


@dataclass
class _Cluster:
    members: List[int] = field(default_factory=list)
    # Frames as runs: a cluster holds a player's frames over the whole match, and merge attempts
    # between two players present at once must find their 2nd shared frame fast, not count them all.
    frames_by_camera: Dict[str, _FrameRuns] = field(default_factory=dict)


@dataclass(frozen=True)
class _CrossCameraDistanceStats:
    median_distance_m: float
    max_distance_m: float
    bad_fraction: float
    longest_bad_run_frames: int


@dataclass(frozen=True)
class _CrossCameraViolation:
    max_median_distance_m: float
    max_distance_m: float
    max_bad_fraction: float
    max_bad_run_frames: int
    has_median_violation: bool
    has_sustained_tail: bool
    sustained_tail_member_pairs: Tuple[Tuple[int, int], ...]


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
    cross_camera_distance_max_m: Optional[float] = None,
    cross_camera_min_cooccurrence_frames: int = 3,
    cross_camera_tail_bad_fraction_min: float = 0.05,
    cross_camera_tail_min_consecutive_bad_frames: int = 15,
    relaxed_cross_camera_distance_max_m: Optional[float] = None,
    relaxed_cross_camera_member_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> List[int]:
    if int(cross_camera_min_cooccurrence_frames) < 1:
        raise ValueError("cross_camera_min_cooccurrence_frames must be at least 1")
    if not np.isfinite(float(cross_camera_tail_bad_fraction_min)) or not (
        0.0 < float(cross_camera_tail_bad_fraction_min) <= 1.0
    ):
        raise ValueError("cross_camera_tail_bad_fraction_min must be in (0, 1]")
    if int(cross_camera_tail_min_consecutive_bad_frames) < 1:
        raise ValueError("cross_camera_tail_min_consecutive_bad_frames must be at least 1")
    for setting_name, distance_m in (
        ("cross_camera_distance_max_m", cross_camera_distance_max_m),
        ("relaxed_cross_camera_distance_max_m", relaxed_cross_camera_distance_max_m),
    ):
        if distance_m is not None and (not np.isfinite(float(distance_m)) or float(distance_m) <= 0.0):
            raise ValueError(f"{setting_name} must be finite and greater than 0")

    parent = list(range(len(records)))
    clusters: Dict[int, _Cluster] = {}
    for idx, rec in enumerate(records):
        clusters[idx] = _Cluster(members=[idx], frames_by_camera={rec.camera: _FrameRuns.of(rec.frames)})

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    relaxed_member_pairs = {
        (min(int(a), int(b)), max(int(a), int(b))) for a, b in (relaxed_cross_camera_member_pairs or [])
    }

    cross_camera_distance_cache: Dict[Tuple[int, int, float], Optional[_CrossCameraDistanceStats]] = {}

    def cross_camera_member_distance_stats(
        a_index: int,
        b_index: int,
        *,
        distance_max_m: float,
    ) -> Optional[_CrossCameraDistanceStats]:
        member_pair = (min(a_index, b_index), max(a_index, b_index))
        cache_key = (member_pair[0], member_pair[1], float(distance_max_m))
        if cache_key in cross_camera_distance_cache:
            return cross_camera_distance_cache[cache_key]
        a = records[a_index]
        b = records[b_index]
        if a.camera == b.camera:
            cross_camera_distance_cache[cache_key] = None
            return None
        shared = sorted(set(a.field_xy_by_frame) & set(b.field_xy_by_frame))
        if len(shared) < int(cross_camera_min_cooccurrence_frames):
            cross_camera_distance_cache[cache_key] = None
            return None
        distances = [
            float(
                np.hypot(
                    a.field_xy_by_frame[frame][0] - b.field_xy_by_frame[frame][0],
                    a.field_xy_by_frame[frame][1] - b.field_xy_by_frame[frame][1],
                )
            )
            for frame in shared
        ]
        median_distance = float(np.median(distances))
        bad_flags = [distance > float(distance_max_m) for distance in distances]
        longest_bad_run = 0
        current_bad_run = 0
        previous_bad_frame: Optional[int] = None
        for frame, is_bad in zip(shared, bad_flags):
            if not is_bad:
                current_bad_run = 0
                previous_bad_frame = None
                continue
            if previous_bad_frame is not None and frame == previous_bad_frame + 1:
                current_bad_run += 1
            else:
                current_bad_run = 1
            longest_bad_run = max(longest_bad_run, current_bad_run)
            previous_bad_frame = frame
        stats = _CrossCameraDistanceStats(
            median_distance_m=median_distance,
            max_distance_m=float(max(distances)),
            bad_fraction=float(sum(bad_flags) / len(bad_flags)),
            longest_bad_run_frames=int(longest_bad_run),
        )
        cross_camera_distance_cache[cache_key] = stats
        return stats

    def cross_camera_distance_violation(
        left_member_indices: Sequence[int],
        right_member_indices: Sequence[int],
    ) -> Optional[_CrossCameraViolation]:
        if cross_camera_distance_max_m is None:
            return None
        violating_stats: List[Tuple[Tuple[int, int], _CrossCameraDistanceStats, bool, bool]] = []
        # Each existing cluster already passed this invariant. Check only new
        # member pairs crossing the proposed union, and cache immutable record
        # distances so rejected candidate edges remain cheap.
        for a_index in left_member_indices:
            for b_index in right_member_indices:
                distance_max_m = float(cross_camera_distance_max_m)
                member_pair = (min(a_index, b_index), max(a_index, b_index))
                if relaxed_cross_camera_distance_max_m is not None and member_pair in relaxed_member_pairs:
                    distance_max_m = float(relaxed_cross_camera_distance_max_m)
                stats = cross_camera_member_distance_stats(
                    a_index,
                    b_index,
                    distance_max_m=distance_max_m,
                )
                if stats is None:
                    continue
                has_sustained_tail = stats.bad_fraction >= float(
                    cross_camera_tail_bad_fraction_min
                ) and stats.longest_bad_run_frames >= int(cross_camera_tail_min_consecutive_bad_frames)
                has_median_violation = stats.median_distance_m > distance_max_m
                if has_median_violation or has_sustained_tail:
                    violating_stats.append((member_pair, stats, has_median_violation, has_sustained_tail))
        if not violating_stats:
            return None
        return _CrossCameraViolation(
            max_median_distance_m=max(
                stats.median_distance_m for _pair, stats, _is_median, _is_tail in violating_stats
            ),
            max_distance_m=max(stats.max_distance_m for _pair, stats, _is_median, _is_tail in violating_stats),
            max_bad_fraction=max(stats.bad_fraction for _pair, stats, _is_median, _is_tail in violating_stats),
            max_bad_run_frames=max(
                stats.longest_bad_run_frames for _pair, stats, _is_median, _is_tail in violating_stats
            ),
            has_median_violation=any(is_median for _pair, _stats, is_median, _is_tail in violating_stats),
            has_sustained_tail=any(is_tail for _pair, _stats, _is_median, is_tail in violating_stats),
            sustained_tail_member_pairs=tuple(
                sorted({pair for pair, _stats, _is_median, is_tail in violating_stats if is_tail})
            ),
        )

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
            mine = ci.frames_by_camera.get(camera)
            if mine is not None and mine.shares_more_than(frames, int(same_camera_overlap_tolerance_frames)):
                conflict = True
                break
        if conflict:
            continue
        # Pairwise gates alone are insufficient under transitive clustering:
        # A can be appearance-linked to B, while only A is physically compatible
        # with C. Validate every co-observed cross-camera member pair in the
        # proposed union so one permissive edge cannot merge simultaneous players.
        violation = cross_camera_distance_violation(ci.members, cj.members)
        if violation is not None:
            if diagnostics is not None:
                diagnostics["cross_camera_distance_rejections"] = (
                    int(diagnostics.get("cross_camera_distance_rejections", 0)) + 1
                )
                diagnostics["max_rejected_cross_camera_median_distance_m"] = max(
                    float(diagnostics.get("max_rejected_cross_camera_median_distance_m", 0.0)),
                    float(violation.max_median_distance_m),
                )
                diagnostics["max_rejected_cross_camera_distance_m"] = max(
                    float(diagnostics.get("max_rejected_cross_camera_distance_m", 0.0)),
                    float(violation.max_distance_m),
                )
                diagnostics["max_rejected_cross_camera_bad_fraction"] = max(
                    float(diagnostics.get("max_rejected_cross_camera_bad_fraction", 0.0)),
                    float(violation.max_bad_fraction),
                )
                diagnostics["max_rejected_cross_camera_bad_run_frames"] = max(
                    int(diagnostics.get("max_rejected_cross_camera_bad_run_frames", 0)),
                    int(violation.max_bad_run_frames),
                )
                if violation.has_sustained_tail:
                    diagnostics["cross_camera_tail_rejections"] = (
                        int(diagnostics.get("cross_camera_tail_rejections", 0)) + 1
                    )
                    tail_member_pairs = diagnostics.setdefault("_cross_camera_tail_violating_member_pairs", [])
                    for member_pair in violation.sustained_tail_member_pairs:
                        if member_pair not in tail_member_pairs:
                            tail_member_pairs.append(member_pair)
                    if not violation.has_median_violation:
                        diagnostics["cross_camera_tail_only_rejections"] = (
                            int(diagnostics.get("cross_camera_tail_only_rejections", 0)) + 1
                        )
            continue
        parent[rj] = ri
        ci.members.extend(cj.members)
        for camera, frames in cj.frames_by_camera.items():
            mine = ci.frames_by_camera.get(camera)
            ci.frames_by_camera[camera] = mine.union(frames) if mine is not None else frames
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
    cluster_cross_camera_distance_max_m: Optional[float] = None,
    cluster_cross_camera_min_cooccurrence_frames: int = 3,
    cluster_cross_camera_tail_bad_fraction_min: float = 0.05,
    cluster_cross_camera_tail_min_consecutive_bad_frames: int = 15,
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
    cluster_distance_max_m = (
        float(field_distance_max_m)
        if cluster_cross_camera_distance_max_m is None
        else float(cluster_cross_camera_distance_max_m)
    )
    merge_diagnostics: Dict[str, Any] = {}
    labels = _merge_clusters(
        records,
        pairs,
        cross_camera_distance_max_m=cluster_distance_max_m,
        cross_camera_min_cooccurrence_frames=int(cluster_cross_camera_min_cooccurrence_frames),
        cross_camera_tail_bad_fraction_min=float(cluster_cross_camera_tail_bad_fraction_min),
        cross_camera_tail_min_consecutive_bad_frames=int(cluster_cross_camera_tail_min_consecutive_bad_frames),
        diagnostics=merge_diagnostics,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    written = _write_reassociated(manifest, records, labels, out_dir=out_dir, repo_root=repo_root)
    summary = {
        "manifest_json": str(manifest_json),
        "feature": feature,
        "input_track_count": int(len(records)),
        "global_identity_count": int(len(set(labels))),
        "candidate_pair_count": int(len(pairs)),
        "cluster_consistency_rejected_pair_count": int(merge_diagnostics.get("cross_camera_distance_rejections", 0)),
        "cluster_consistency_tail_rejected_pair_count": int(merge_diagnostics.get("cross_camera_tail_rejections", 0)),
        "cluster_consistency_tail_only_rejected_candidate_count": int(
            merge_diagnostics.get("cross_camera_tail_only_rejections", 0)
        ),
        "cluster_consistency_distinct_tail_violating_member_pair_count": int(
            len(merge_diagnostics.get("_cross_camera_tail_violating_member_pairs", []))
        ),
        "max_rejected_cross_camera_median_distance_m": (
            float(merge_diagnostics["max_rejected_cross_camera_median_distance_m"])
            if "max_rejected_cross_camera_median_distance_m" in merge_diagnostics
            else None
        ),
        "max_rejected_cross_camera_distance_m": (
            float(merge_diagnostics["max_rejected_cross_camera_distance_m"])
            if "max_rejected_cross_camera_distance_m" in merge_diagnostics
            else None
        ),
        "max_rejected_cross_camera_bad_fraction": (
            float(merge_diagnostics["max_rejected_cross_camera_bad_fraction"])
            if "max_rejected_cross_camera_bad_fraction" in merge_diagnostics
            else None
        ),
        "max_rejected_cross_camera_bad_run_frames": (
            int(merge_diagnostics["max_rejected_cross_camera_bad_run_frames"])
            if "max_rejected_cross_camera_bad_run_frames" in merge_diagnostics
            else None
        ),
        "settings": {
            "stride": int(stride),
            "min_track_frames": int(min_track_frames),
            "appearance_distance_max": float(appearance_distance_max),
            "field_distance_max_m": float(field_distance_max_m),
            "appearance_weight": float(appearance_weight),
            "min_cooccurrence_frames": int(min_cooccurrence_frames),
            "cluster_cross_camera_distance_max_m": cluster_distance_max_m,
            "cluster_cross_camera_min_cooccurrence_frames": int(cluster_cross_camera_min_cooccurrence_frames),
            "cluster_cross_camera_tail_bad_fraction_min": float(cluster_cross_camera_tail_bad_fraction_min),
            "cluster_cross_camera_tail_min_consecutive_bad_frames": int(
                cluster_cross_camera_tail_min_consecutive_bad_frames
            ),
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
    parser.add_argument(
        "--cluster-cross-camera-distance-max-m",
        type=float,
        default=None,
        help="Proposed-cluster consistency ceiling (defaults to --field-distance-max-m).",
    )
    parser.add_argument("--cluster-cross-camera-min-cooccurrence-frames", type=int, default=3)
    parser.add_argument("--cluster-cross-camera-tail-bad-fraction-min", type=float, default=0.05)
    parser.add_argument("--cluster-cross-camera-tail-min-consecutive-bad-frames", type=int, default=15)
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
        cluster_cross_camera_distance_max_m=args.cluster_cross_camera_distance_max_m,
        cluster_cross_camera_min_cooccurrence_frames=int(args.cluster_cross_camera_min_cooccurrence_frames),
        cluster_cross_camera_tail_bad_fraction_min=float(args.cluster_cross_camera_tail_bad_fraction_min),
        cluster_cross_camera_tail_min_consecutive_bad_frames=int(
            args.cluster_cross_camera_tail_min_consecutive_bad_frames
        ),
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
