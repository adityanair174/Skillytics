from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline.ball_tracking import fuse_ball_timelines


def test_fuse_picks_higher_confidence():
    left = {
        "frames": [
            {"frame_index": 0, "camera_id": "left", "ball_detected": True, "ball_xy_m": [10, 10], "score": 0.8, "source": "detection", "mode": "visible"},
            {"frame_index": 1, "camera_id": "left", "ball_detected": False},
        ],
    }
    right = {
        "frames": [
            {"frame_index": 0, "camera_id": "right", "ball_detected": True, "ball_xy_m": [11, 11], "score": 0.9, "source": "detection", "mode": "visible"},
            {"frame_index": 1, "camera_id": "right", "ball_detected": True, "ball_xy_m": [11.5, 11.5], "score": 0.7, "source": "detection", "mode": "visible"},
        ],
    }

    timeline = fuse_ball_timelines(
        left_ball=left,
        right_ball=right,
        alignment_left_start=0,
        alignment_right_start=0,
        aligned_frames=2,
    )

    assert len(timeline) == 2
    # Frame 0: right has higher score (0.9 > 0.8)
    assert timeline[0]["ball_detected"] is True
    assert timeline[0]["ball_xy_m"] == [11, 11]
    assert timeline[0]["camera_id"] == "right"
    # Frame 1: only right detected
    assert timeline[1]["ball_detected"] is True
    assert timeline[1]["camera_id"] == "right"


def test_fuse_preserves_winning_camera_raw_pixel_metadata():
    left = {
        "frames": [
            {
                "frame_index": 4,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [10, 10],
                "score": 0.8,
                "source": "detection",
                "center_px": [100, 200],
                "raw_center_px": [100, 200],
                "projection_input_px": [98, 198],
                "projection_undistort_mode": "fisheye",
                "bbox_xyxy": [90, 190, 110, 210],
                "track_id": 100001,
            }
        ],
    }
    right = {"frames": [{"frame_index": 4, "camera_id": "right", "ball_detected": False}]}

    timeline = fuse_ball_timelines(
        left_ball=left,
        right_ball=right,
        alignment_left_start=4,
        alignment_right_start=4,
        aligned_frames=1,
    )

    assert timeline[0]["ball_detected"] is True
    assert timeline[0]["camera_id"] == "left"
    assert timeline[0]["camera_frame_index"] == 4
    assert timeline[0]["raw_center_px"] == [100, 200]
    assert timeline[0]["projection_input_px"] == [98, 198]
    assert timeline[0]["projection_undistort_mode"] == "fisheye"
    assert timeline[0]["bbox_xyxy"] == [90, 190, 110, 210]
    assert timeline[0]["track_id"] == 100001


def test_fuse_no_detection():
    left = {"frames": [{"frame_index": 0, "camera_id": "left", "ball_detected": False}]}
    right = {"frames": [{"frame_index": 0, "camera_id": "right", "ball_detected": False}]}

    timeline = fuse_ball_timelines(
        left_ball=left, right_ball=right,
        alignment_left_start=0, alignment_right_start=0, aligned_frames=1,
    )

    assert len(timeline) == 1
    assert timeline[0]["ball_detected"] is False


def test_fuse_with_offset():
    left = {
        "frames": [
            {"frame_index": 5, "camera_id": "left", "ball_detected": True, "ball_xy_m": [10, 10], "score": 0.8, "source": "detection", "mode": "visible"},
        ],
    }
    right = {
        "frames": [
            {"frame_index": 10, "camera_id": "right", "ball_detected": True, "ball_xy_m": [11, 11], "score": 0.7, "source": "detection", "mode": "visible"},
        ],
    }

    timeline = fuse_ball_timelines(
        left_ball=left, right_ball=right,
        alignment_left_start=5, alignment_right_start=10, aligned_frames=1,
    )

    assert len(timeline) == 1
    assert timeline[0]["ball_detected"] is True
    # Left has higher score
    assert timeline[0]["camera_id"] == "left"
