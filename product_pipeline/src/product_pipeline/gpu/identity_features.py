"""Identity appearance features computed ahead of the identity stage, inside match chunks.

The identity stage (`associate_global_reid`) samples every `stride`-th box of each person track and
crops it from the video for an appearance feature: one pass over each camera's video, the stage's
main cost (81 min of a 60-min match on a T4). A match chunk already decodes its stretch of video, so
it stores a feature for every tracked person box in it, keyed by frame and box (a chunk cannot know
where in a stitched track its boxes fall). The identity stage then takes exactly the boxes it would
have sampled from the store instead of the video.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from ..split_player_impure_tracklets import FeatureBatch
from ..stitch_player_tracklets import _crop_frame
from ..video_frames import frame_reader

INVALID = np.zeros(1, dtype=np.float32)  # what featurizers return for a crop too small to use


def person_boxes_by_frame(payload: Dict[str, Any], start: int, end: int) -> Dict[int, List[List[float]]]:
    """The boxes the identity stage could sample: tracked person rows, frames `start` to `end`."""
    boxes: Dict[int, List[List[float]]] = {}
    for frame in payload.get("frames", []):
        frame_index = int(frame["frame_index"])
        if not start <= frame_index < end:
            continue
        for row in frame.get("tracks", []):
            if str(row.get("class_name", "")).lower() == "person" and int(row.get("local_track_id", -1)) >= 0:
                boxes.setdefault(frame_index, []).append([float(v) for v in row["bbox_xyxy"]])
    return boxes


class FeatureStore:
    """Appearance features of person boxes, looked up by (frame, box)."""

    def __init__(self, feature: str, frames: np.ndarray, boxes: np.ndarray, valid: np.ndarray, vectors: np.ndarray):
        frames = np.asarray(frames, dtype=np.int64)
        self.feature = feature
        self.frames = frames
        self.boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        self.valid = np.asarray(valid, dtype=np.float32)
        self.vectors = vectors
        if (frames[1:] < frames[:-1]).any():
            # Saved stores are in frame order already: reordering those would copy a memory-mapped
            # table into memory (about 1.2 GB a camera for a 24-min match) in the same order.
            order = np.argsort(frames, kind="stable")
            self.frames, self.boxes, self.valid = self.frames[order], self.boxes[order], self.valid[order]
            self.vectors = vectors[order]

    def __len__(self) -> int:
        return int(len(self.frames))

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "frames.npy", self.frames)
        np.save(folder / "boxes.npy", self.boxes)
        np.save(folder / "valid.npy", self.valid)
        np.save(folder / "vectors.npy", self.vectors)
        (folder / "store.json").write_text(json.dumps({"feature": self.feature, "rows": len(self)}), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "FeatureStore":
        meta = json.loads((folder / "store.json").read_text(encoding="utf-8"))
        # The vectors are memory-mapped: the identity stage reads about a third of them.
        return cls(
            meta["feature"],
            np.load(folder / "frames.npy"),
            np.load(folder / "boxes.npy"),
            np.load(folder / "valid.npy"),
            np.load(folder / "vectors.npy", mmap_mode="r"),
        )

    @classmethod
    def concatenate(cls, stores: Sequence["FeatureStore"]) -> "FeatureStore":
        features = {store.feature for store in stores}
        if len(features) != 1:
            raise ValueError(f"Cannot join feature stores of different features: {sorted(features)}")
        dim = max(int(np.asarray(s.vectors).shape[1]) if len(s) else 1 for s in stores)
        tables = []
        for store in stores:
            table = np.asarray(store.vectors, dtype=np.float32).reshape(len(store), -1)
            if table.shape[1] != dim:
                # A chunk whose every box was too small to featurize has no vector width of its own.
                if (store.valid > 0.0).any():
                    raise ValueError(f"Feature stores of different widths: {table.shape[1]} and {dim}")
                table = np.zeros((len(store), dim), dtype=np.float32)
            tables.append(table)
        return cls(
            features.pop(),
            np.concatenate([s.frames for s in stores]),
            np.concatenate([s.boxes for s in stores]),
            np.concatenate([s.valid for s in stores]),
            np.concatenate(tables),
        )

    def lookup(self, frame_index: int, bbox: Sequence[float]) -> Tuple[np.ndarray, float]:
        lo, hi = np.searchsorted(self.frames, [frame_index, frame_index + 1])
        if hi > lo:
            hits = np.flatnonzero((self.boxes[lo:hi] == np.asarray(bbox, dtype=np.float64)).all(axis=1))
            if hits.size:
                row = lo + int(hits[0])
                if self.valid[row] <= 0.0:
                    return INVALID, 0.0
                return np.asarray(self.vectors[row], dtype=np.float32), float(self.valid[row])
        raise KeyError(f"No stored feature for frame {frame_index} box {list(bbox)}")

    def collect(
        self,
        track_boxes: Dict[int, List[Tuple[int, List[float]]]],
        *,
        stride: int,
        min_valid_fraction: float,
    ) -> Dict[int, List[Tuple[int, np.ndarray]]]:
        """What `_collect_features` returns for these tracks, read from the store, not the video."""
        stride = max(1, int(stride))
        features: Dict[int, List[Tuple[int, np.ndarray]]] = {}
        for local_id, rows in track_boxes.items():
            for position, (frame_index, bbox) in enumerate(rows):
                if position % stride != 0:
                    continue
                vector, valid_fraction = self.lookup(int(frame_index), bbox)
                if valid_fraction >= float(min_valid_fraction):
                    features.setdefault(int(local_id), []).append((int(frame_index), vector))
        for local_id in features:
            features[local_id].sort(key=lambda row: row[0])
        return features


def compute_feature_store(
    video_path: Path,
    boxes_by_frame: Dict[int, List[List[float]]],
    start_frame: int,
    end_frame: int,
    featurizer: Callable[[Sequence[np.ndarray]], FeatureBatch],
    feature: str,
) -> FeatureStore:
    """Read frames `start_frame` to `end_frame` once and featurize every given box in them."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    frames: List[int] = []
    boxes: List[List[float]] = []
    valid: List[float] = []
    vectors: List[np.ndarray] = []
    try:
        read = frame_reader(cap, video_path, start_frame, end_frame)
        frame_index = int(start_frame)
        last = max(boxes_by_frame) if boxes_by_frame else start_frame - 1
        while frame_index <= last:
            ok, frame = read()
            if not ok:
                break
            wanted = boxes_by_frame.get(frame_index)
            if wanted:
                for bbox, (vector, valid_fraction) in zip(wanted, featurizer([_crop_frame(frame, b) for b in wanted])):
                    frames.append(frame_index)
                    boxes.append(bbox)
                    valid.append(float(valid_fraction))
                    vectors.append(np.asarray(vector, dtype=np.float32))
            frame_index += 1
    finally:
        cap.release()
    dim = max((v.size for v, ok in zip(vectors, valid) if ok > 0.0), default=1)
    table = np.zeros((len(vectors), dim), dtype=np.float32)
    for row, (vector, ok) in enumerate(zip(vectors, valid)):
        if ok > 0.0:
            table[row] = vector
    return FeatureStore(feature, np.asarray(frames), np.asarray(boxes).reshape(-1, 4), np.asarray(valid), table)
