from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline.overlay_export import _draw_dedicated_ball_track


def test_draw_dedicated_ball_track_marks_selected_camera_green() -> None:
    frame = np.zeros((80, 160, 3), dtype=np.uint8)
    ball = {
        "ball_detected": True,
        "bbox_xyxy": [20, 30, 40, 50],
        "track_id": 100001,
        "source": "detection",
        "score": 0.8,
    }

    _draw_dedicated_ball_track(frame, ball, selected=True)

    assert tuple(int(v) for v in frame[30, 20]) == (80, 255, 80)


def test_draw_dedicated_ball_track_marks_unselected_camera_amber() -> None:
    frame = np.zeros((80, 160, 3), dtype=np.uint8)
    ball = {
        "ball_detected": True,
        "bbox_xyxy": [20, 30, 40, 50],
        "track_id": 100001,
        "source": "detection",
        "score": 0.8,
    }

    _draw_dedicated_ball_track(frame, ball, selected=False)

    assert tuple(int(v) for v in frame[30, 20]) == (30, 180, 255)
