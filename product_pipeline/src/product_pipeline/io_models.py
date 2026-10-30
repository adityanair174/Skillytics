from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class AlignmentPlan:
    """Which right frame goes with each aligned frame. Aligned frame i is left frame
    left_start_frame + i. Without `right_frames` the right frame is right_start_frame + i (one
    offset for the whole match); with them (frame_alignment.py, from the frames' sensor times) it is
    right_frames[i], so frames one camera dropped do not shift the pairs after them."""

    left_start_frame: int
    right_start_frame: int
    aligned_frames: int
    right_offset_frames: int
    right_frames: Optional[Tuple[int, ...]] = field(default=None, repr=False)
    right_aligned: Optional[Tuple[int, ...]] = field(default=None, repr=False)
    pairing: Optional[Dict[str, Any]] = field(default=None, compare=False, hash=False)

    def left_frame(self, aligned: int) -> int:
        return self.left_start_frame + int(aligned)

    def right_frame(self, aligned: int) -> int:
        if self.right_frames is None:
            return self.right_start_frame + int(aligned)
        return self.right_frames[int(aligned)]

    def aligned_index(self, camera: str, frame_index: int) -> int:
        """The aligned frame a camera's frame belongs to (it can fall outside the aligned range)."""
        if camera == "left":
            return int(frame_index) - self.left_start_frame
        if self.right_aligned is not None and 0 <= int(frame_index) < len(self.right_aligned):
            return self.right_aligned[int(frame_index)]
        return int(frame_index) - self.right_start_frame

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "left_start_frame": self.left_start_frame,
            "right_start_frame": self.right_start_frame,
            "aligned_frames": self.aligned_frames,
            "right_offset_frames": self.right_offset_frames,
        }
        if self.pairing is not None:
            out["pairing"] = dict(self.pairing)
        return out


@dataclass(frozen=True)
class FieldSpec:
    length_m: float
    width_m: float

    def to_dict(self) -> Dict[str, float]:
        return {"length_m": float(self.length_m), "width_m": float(self.width_m)}


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def to_float_list(values: Any) -> list[float]:
    return [float(v) for v in values]
