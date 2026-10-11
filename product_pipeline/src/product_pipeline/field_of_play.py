"""Which pixels of a raw camera frame look at the pitch, from that camera's calibration.

The ball tracker searches whole frames for a ball it has lost. On a ground with another pitch
behind the fence it finds that game's ball and follows it (2026-10-10 Pro Kick practice: 18% of
the right camera's ball frames). The mask lets the broad searches skip what lies wholly off the
pitch and drop any candidate more than ``margin_m`` outside it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .io_models import FieldSpec
from .metric_projection import ImagePointTransform, transform_points


@dataclass(frozen=True)
class FieldOfPlayMask:
    """Grid over the raw frame, True where the ground point is on the pitch or within the margin.

    Cell ``(row, col)`` covers raw pixels ``[col * cell_px, (col + 1) * cell_px)`` by
    ``[row * cell_px, (row + 1) * cell_px)``.
    """

    inside: np.ndarray
    cell_px: int
    margin_m: float

    @property
    def coverage(self) -> float:
        return float(self.inside.mean()) if self.inside.size else 0.0

    def contains(self, x: float, y: float) -> bool:
        row, col = int(y // self.cell_px), int(x // self.cell_px)
        rows, cols = self.inside.shape
        return bool(0 <= row < rows and 0 <= col < cols and self.inside[row, col])

    def overlaps_box(self, box_xyxy: Sequence[float]) -> bool:
        x0, y0, x1, y1 = (float(v) for v in box_xyxy[:4])
        rows, cols = self.inside.shape
        c0, c1 = max(0, int(x0 // self.cell_px)), min(cols, int(np.ceil(x1 / self.cell_px)))
        r0, r1 = max(0, int(y0 // self.cell_px)), min(rows, int(np.ceil(y1 / self.cell_px)))
        return bool(c0 < c1 and r0 < r1 and self.inside[r0:r1, c0:c1].any())

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, inside=self.inside, cell_px=self.cell_px, margin_m=self.margin_m)


def load_field_of_play_mask(path: str | Path) -> FieldOfPlayMask:
    with np.load(path) as data:
        return FieldOfPlayMask(
            inside=data["inside"].astype(bool), cell_px=int(data["cell_px"]), margin_m=float(data["margin_m"])
        )


def build_field_of_play_mask(
    frame_width: int,
    frame_height: int,
    homography_img_to_field: np.ndarray,
    field_spec: FieldSpec,
    image_point_transform: ImagePointTransform | None = None,
    margin_m: float = 3.0,
    cell_px: int = 8,
) -> FieldOfPlayMask:
    """Project the centre of every ``cell_px`` cell to the ground and keep the on-pitch ones.

    Pixels above the horizon go through the homography to the far side of the projective line
    (the homogeneous scale changes sign) and could land inside the pitch rectangle once divided
    through, so they are excluded by that sign.
    """
    cols = int(np.ceil(frame_width / cell_px))
    rows = int(np.ceil(frame_height / cell_px))
    gx, gy = np.meshgrid((np.arange(cols) + 0.5) * cell_px, (np.arange(rows) + 0.5) * cell_px)
    ground = transform_points(np.stack([gx.ravel(), gy.ravel()], axis=1), image_point_transform)
    homography = np.asarray(homography_img_to_field, dtype=np.float64)
    # macOS Accelerate raises spurious floating-point flags inside matmuls; non-finite results
    # (and the divide at the horizon) are rejected below.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        projected = np.c_[ground.astype(np.float64), np.ones(len(ground))] @ homography.T
        xy = projected[:, :2] / projected[:, 2:3]
    pitch_centre = np.linalg.solve(homography, [field_spec.length_m / 2.0, field_spec.width_m / 2.0, 1.0])
    in_front = np.sign(projected[:, 2]) == np.sign(pitch_centre[2])
    outside_x = np.maximum(np.maximum(-xy[:, 0], xy[:, 0] - field_spec.length_m), 0.0)
    outside_y = np.maximum(np.maximum(-xy[:, 1], xy[:, 1] - field_spec.width_m), 0.0)
    inside = in_front & np.isfinite(xy).all(axis=1) & (np.hypot(outside_x, outside_y) <= margin_m)
    return FieldOfPlayMask(inside=inside.reshape(rows, cols), cell_px=int(cell_px), margin_m=float(margin_m))
