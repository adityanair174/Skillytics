from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict


@dataclass(frozen=True)
class AlignmentPlan:
    left_start_frame: int
    right_start_frame: int
    aligned_frames: int
    right_offset_frames: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "left_start_frame": self.left_start_frame,
            "right_start_frame": self.right_start_frame,
            "aligned_frames": self.aligned_frames,
            "right_offset_frames": self.right_offset_frames,
        }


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
