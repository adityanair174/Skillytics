"""The field-of-play mask keeps pixels that look at the pitch (plus a margin) and nothing else."""

from __future__ import annotations

import numpy as np
from product_pipeline.field_of_play import build_field_of_play_mask
from product_pipeline.io_models import FieldSpec

FIELD = FieldSpec(length_m=37.25, width_m=27.75)


def test_pitch_and_margin_are_kept_and_the_next_ground_is_not() -> None:
    # 0.1 m per pixel; the pitch starts 50 px down and runs past the bottom of a 400 x 300 frame,
    # like a camera looking across from the near touchline.
    homography = np.array([[0.1, 0.0, -2.0], [0.0, 0.1, -5.0], [0.0, 0.0, 1.0]])
    mask = build_field_of_play_mask(400, 300, homography, FIELD, margin_m=3.0)

    assert mask.contains(200, 100)  # on the pitch
    assert mask.contains(200, 26)  # 2.4 m beyond the far touchline: inside the margin
    assert not mask.contains(200, 10)  # 4 m beyond it: the next ground over
    assert not mask.contains(-5, 100)  # outside the frame
    assert not mask.overlaps_box([0, 0, 400, 15])
    assert mask.overlaps_box([0, 0, 400, 40])
    assert 0.9 < mask.coverage < 0.95


def _camera_homography(camera_xyz, tilt_deg, focal_px, centre_px):
    """Image-to-ground homography of a pinhole camera looking towards -y, tilted down."""
    s, c = np.sin(np.radians(tilt_deg)), np.cos(np.radians(tilt_deg))
    forward, right, down = np.array([0, -c, -s]), np.array([-1.0, 0, 0]), np.array([0, s, -c])
    rotation = np.stack([right, down, forward])
    translation = -rotation @ np.asarray(camera_xyz, float)
    intrinsics = np.array([[focal_px, 0, centre_px[0]], [0, focal_px, centre_px[1]], [0, 0, 1.0]])
    ground_to_image = intrinsics @ np.c_[rotation[:, 0], rotation[:, 1], translation]
    return np.linalg.inv(ground_to_image)


def test_sky_pixels_never_count_as_pitch() -> None:
    # A wide camera standing on the pitch: rays above the horizon, traced backwards, meet the
    # ground behind the camera, which is still pitch. Dividing through would call the sky pitch.
    homography = _camera_homography((18.625, 20.0, 5.0), tilt_deg=5.0, focal_px=300.0, centre_px=(400, 300))
    mask = build_field_of_play_mask(800, 600, homography, FIELD, margin_m=3.0)

    sky = homography @ np.array([400.0, 4.0, 1.0])
    naive_x, naive_y = sky[:2] / sky[2]
    assert 0 <= naive_x <= FIELD.length_m and 0 <= naive_y <= FIELD.width_m, (
        "the test needs a sky pixel that divides into the pitch"
    )
    assert not mask.contains(400, 4)
    assert mask.contains(400, 500)  # the pitch in front of the camera
