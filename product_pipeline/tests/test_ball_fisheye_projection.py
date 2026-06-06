"""Guard: ball projection must work under fisheye calibration (B), not just pinhole (A).

Regression context: ball tracking used pinhole-only intrinsics parsing and crashed
with KeyError('K') when run together with the fisheye calibration-B profile, because
the ball projection path was never exercised with B until a full players+ball run.
The fix routes the ball's detected pixel through the same ImagePointTransform the
player projection path uses.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from product_pipeline.ball_tracking import _observation_to_frame_entry
from product_pipeline.io_models import FieldSpec
from product_pipeline.metric_projection import (
    make_image_point_transform,
    transform_point,
    undistort_point,
)

REPO = Path(__file__).resolve().parents[2]
B_INTRINSICS = REPO / "product_pipeline" / "calibration" / "camera_intrinsics_fisheye_runtime_b.json"

# Identity homography -> field xy equals (undistorted) pixel xy, easy to reason about.
IDENTITY_H = np.eye(3, dtype=np.float64)
FIELD = FieldSpec(length_m=10000.0, width_m=10000.0)  # large so clamp never interferes


def _obs(px: float, py: float):
    return SimpleNamespace(
        confirmed=True,
        center_xy=np.array([px, py], dtype=np.float64),
        score=0.9,
        source="detection",
        mode=SimpleNamespace(value="visible"),
    )


def _fisheye_left_transform():
    payload = json.loads(B_INTRINSICS.read_text())
    cam = payload["cameras"]["left_camera"]
    return make_image_point_transform("fisheye", cam, fisheye_balance=0.0)


def test_ball_projects_under_fisheye_without_error():
    """The exact regression: fisheye intrinsics must not raise and must undistort."""
    transform = _fisheye_left_transform()
    assert transform.mode == "fisheye"

    entry = _observation_to_frame_entry(
        observation=_obs(1500.0, 950.0),  # near a distorted edge
        frame_index=0,
        camera_id="left",
        homography=IDENTITY_H,
        field_spec=FIELD,
        image_point_transform=transform,
    )
    assert entry["ball_detected"] is True
    # With identity homography, field xy == fisheye-undistorted pixel; must differ from raw.
    fx, fy = entry["ball_xy_m"]
    assert (abs(fx - 1500.0) > 1.0) or (abs(fy - 950.0) > 1.0)


def test_ball_pinhole_path_matches_legacy_undistort():
    """A's behavior is preserved: pinhole transform == old undistort_point result."""
    K = np.array([[826.8, 0, 959.5], [0, 826.8, 539.5], [0, 0, 1]], dtype=np.float64)
    dist = np.array([-0.148, 0, 0, 0, 0], dtype=np.float64)
    transform = make_image_point_transform("pinhole", {"K": K.tolist(), "dist": dist.tolist()})

    entry = _observation_to_frame_entry(
        observation=_obs(1200.0, 800.0),
        frame_index=0,
        camera_id="left",
        homography=IDENTITY_H,
        field_spec=FIELD,
        image_point_transform=transform,
    )
    legacy = undistort_point((1200.0, 800.0), K, dist)
    assert np.allclose(entry["ball_xy_m"], legacy, atol=1e-3)


def test_ball_no_transform_is_identity():
    """No transform (mode none / None) leaves the pixel unprojected by distortion."""
    entry = _observation_to_frame_entry(
        observation=_obs(640.0, 360.0),
        frame_index=0,
        camera_id="left",
        homography=IDENTITY_H,
        field_spec=FIELD,
        image_point_transform=None,
    )
    assert np.allclose(entry["ball_xy_m"], [640.0, 360.0], atol=1e-3)
