from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np

from .io_models import FieldSpec


def project_point_to_field(point_xy: Tuple[float, float], homography: np.ndarray) -> Tuple[float, float]:
    src = np.asarray([[[float(point_xy[0]), float(point_xy[1])]]], dtype=np.float32)
    dst = cv2.perspectiveTransform(src, homography.astype(np.float32))
    xy = dst[0, 0]
    return float(xy[0]), float(xy[1])


def clamp_to_field(xy_m: Tuple[float, float], field_spec: FieldSpec) -> Tuple[float, float]:
    x = min(max(float(xy_m[0]), 0.0), field_spec.length_m)
    y = min(max(float(xy_m[1]), 0.0), field_spec.width_m)
    return x, y


def project_detections_to_field(
    detections: Dict[str, Any],
    homography_img_to_field: np.ndarray,
    field_spec: FieldSpec,
    clamp: bool = True,
) -> Dict[str, Any]:
    frames = detections.get("frames", [])
    for frame in frames:
        tracks = frame.get("tracks", [])
        for track in tracks:
            bc = track.get("bottom_center_px")
            if not bc:
                track["field_xy_m"] = None
                continue
            projected = project_point_to_field((bc[0], bc[1]), homography_img_to_field)
            if clamp:
                projected = clamp_to_field(projected, field_spec)
            track["field_xy_m"] = [float(projected[0]), float(projected[1])]
    return detections
