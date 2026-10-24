"""Pair the two cameras' frames by when they were taken, not by frame number.

The Pi stamps every frame with the time it left the sensor: each segment's sidecar lists `pts_us`
(deploy/ground/skillytics_ground/segments.py), and `sensor_origin_us` puts both cameras of one Pi on
the same clock. A constant `right_offset_frames` pairs left frame N with right frame N + offset for
the whole match, so a frame one camera drops and the other keeps shifts every later pair by a frame.
With the frame times, each left frame is paired with the right frame taken nearest to it: a dropped
frame costs that one pair at most one frame interval, and nothing after it.

The left camera stays the clock. Aligned frame i is still left frame left_start + i, so every stage
that counts time in aligned frames is unchanged; only which right frame goes with it can differ.
When neither camera drops a frame, the pairs are exactly those of the constant offset.

A frame-times file (`run_game --frame-times`):

    {"schema": "skillytics.frame_times/1", "clock": "pi_sensor_us",
     "cameras": {"left": {"camera": "cam0", "times_us": [...]},
                 "right": {"camera": "cam1", "times_us": [...]}}}

one time per decoded frame of each camera's video, in order, on the shared sensor clock.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

FRAME_TIMES_SCHEMA = "skillytics.frame_times/1"
FRAME_TIMES_CLOCK = "pi_sensor_us"


def frame_times_payload(
    left_camera: str, left_times_us: Sequence[int], right_camera: str, right_times_us: Sequence[int]
) -> Dict[str, Any]:
    return {
        "schema": FRAME_TIMES_SCHEMA,
        "clock": FRAME_TIMES_CLOCK,
        "cameras": {
            "left": {"camera": str(left_camera), "times_us": [int(t) for t in left_times_us]},
            "right": {"camera": str(right_camera), "times_us": [int(t) for t in right_times_us]},
        },
    }


def load_frame_times(path: Path) -> Dict[str, np.ndarray]:
    """{"left": times, "right": times} in microseconds, each strictly increasing."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != FRAME_TIMES_SCHEMA:
        raise ValueError(f"{path}: unsupported frame-times schema {payload.get('schema')!r}")
    out: Dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        times = np.asarray(((payload.get("cameras") or {}).get(side) or {}).get("times_us") or [], dtype=np.int64)
        if times.size < 2:
            raise ValueError(f"{path}: the {side} camera has fewer than two frame times")
        if np.any(np.diff(times) <= 0):
            raise ValueError(f"{path}: the {side} camera's frame times do not increase")
        out[side] = times
    return out


def _nearest(sorted_times: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Index of the nearest value in `sorted_times` for each query (the earlier one on a tie)."""
    hi = np.clip(np.searchsorted(sorted_times, queries), 0, sorted_times.size - 1)
    lo = np.clip(hi - 1, 0, sorted_times.size - 1)
    return np.where(np.abs(sorted_times[hi] - queries) < np.abs(sorted_times[lo] - queries), hi, lo)


@dataclass(frozen=True)
class FrameMap:
    left_start: int
    right_frames: Tuple[int, ...]  # the right frame paired with each aligned frame
    right_aligned: Tuple[int, ...]  # the aligned frame nearest in time to each right frame
    summary: Dict[str, Any]


def build_frame_map(left_times_us: np.ndarray, right_times_us: np.ndarray) -> FrameMap:
    """Pair every left frame taken while the right camera was recording with its nearest right frame."""
    left = np.asarray(left_times_us, dtype=np.int64)
    right = np.asarray(right_times_us, dtype=np.int64)
    left_interval = float(np.median(np.diff(left)))
    right_interval = float(np.median(np.diff(right)))
    half = right_interval / 2
    inside = np.flatnonzero((left >= right[0] - half) & (left <= right[-1] + half))
    if inside.size == 0:
        raise ValueError("the cameras' frame times do not overlap")
    first, last = int(inside[0]), int(inside[-1])
    paired = _nearest(right, left[first : last + 1])
    errors_us = np.abs(right[paired] - left[first : last + 1])
    offsets = paired - np.arange(first, last + 1)
    used = np.zeros(int(paired[-1]) - int(paired[0]) + 1, dtype=bool)
    used[paired - paired[0]] = True
    right_aligned = _nearest(left, right) - first
    summary = {
        "source": "frame_times",
        "left_interval_ms": round(left_interval / 1000, 3),
        "right_interval_ms": round(right_interval / 1000, 3),
        "offset_at_start_frames": int(offsets[0]),
        "offset_at_end_frames": int(offsets[-1]),
        # How far a constant offset (the first pair's) would have paired frames apart.
        "max_shift_from_start_offset_frames": int(np.max(np.abs(offsets - offsets[0]))),
        "max_pair_error_ms": round(float(errors_us.max()) / 1000, 3),
        "median_pair_error_ms": round(float(np.median(errors_us)) / 1000, 3),
        "pairs_over_half_a_frame_apart": int(np.sum(errors_us > half)),
        "right_frames_used_twice": int(np.sum(np.diff(paired) == 0)),
        "right_frames_unused": int(used.size - used.sum()),
    }
    return FrameMap(
        left_start=first,
        right_frames=tuple(int(v) for v in paired),
        right_aligned=tuple(int(v) for v in right_aligned),
        summary=summary,
    )


def check_frame_counts(frame_times: Dict[str, np.ndarray], left_frames: int, right_frames: int) -> Optional[str]:
    """Why these frame times cannot describe these videos, or None if they can."""
    for side, frames in (("left", left_frames), ("right", right_frames)):
        if int(frame_times[side].size) != int(frames):
            return f"{side} camera: {frame_times[side].size} frame times for {frames} decoded frames"
    return None
