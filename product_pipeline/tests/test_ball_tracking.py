from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline.ball_tracking import (
    annotate_ball_projection_metadata,
    fuse_ball_timelines,
    gate_ball_ground_projections,
    interpolate_ball_timeline,
)
from product_pipeline.io_models import FieldSpec


def test_saved_ball_tracks_gain_unclamped_and_support_metadata() -> None:
    tracks = {
        "frames": [
            {
                "frame_index": 0,
                "ball_detected": True,
                "projection_input_px": [12.0, 5.0],
                "ball_xy_m": [10.0, 5.0],
            }
        ]
    }
    support = {
        "hull_px": cv2.convexHull(
            np.asarray([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], dtype=np.float32)
        ),
        "max_anchor_y_px": 10.0,
    }

    annotate_ball_projection_metadata(
        tracks,
        np.eye(3, dtype=np.float64),
        FieldSpec(length_m=10.0, width_m=10.0),
        support,
    )

    frame = tracks["frames"][0]
    assert frame["ball_xy_m_unclamped"] == [12.0, 5.0]
    assert frame["ball_xy_m"] == [10.0, 5.0]
    assert frame["projection_clamped"] is True
    assert frame["projection_clamp_distance_m"] == 2.0
    assert frame["projection_quality"] == "degraded"


def test_ground_projection_gate_suppresses_clamped_and_unsupported_positions() -> None:
    tracks = {
        "frames": [
            {
                "frame_index": 0,
                "ball_detected": True,
                "ball_xy_m": [10.0, 5.0],
                "projection_clamp_distance_m": 0.1,
                "projection_quality": "exact",
                "source": "detection",
            },
            {
                "frame_index": 1,
                "ball_detected": True,
                "ball_xy_m": [5.0, 5.0],
                "projection_clamp_distance_m": 0.0,
                "projection_quality": "unsupported",
                "source": "detection",
            },
            {
                "frame_index": 2,
                "ball_detected": True,
                "ball_xy_m": [5.0, 5.0],
                "projection_clamp_distance_m": 0.0,
                "projection_quality": "degraded",
                "source": "detection",
            },
        ]
    }

    gated = gate_ball_ground_projections(tracks, boundary_tolerance_m=0.5)

    assert gated["frames"][0]["ball_detected"] is False
    assert gated["frames"][0]["ground_projection_state"] == "boundary_uncertain"
    assert gated["frames"][1]["ball_detected"] is False
    assert gated["frames"][1]["ground_projection_state"] == "unsupported"
    assert gated["frames"][2]["ball_detected"] is True
    assert gated["frames"][2]["ground_position_trusted"] is True
    assert tracks["frames"][0]["ball_detected"] is True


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


def test_consistency_fusion_recovers_real_ball_over_higher_score_ghost():
    """Naive 'higher score wins' grabs a far ghost (then the velocity gate drops it),
    losing the ball even though the other camera had it. Consistency keeps the real ball."""
    left = {"frames": [
        {"frame_index": 0, "camera_id": "left", "ball_detected": True, "ball_xy_m": [10.0, 10.0], "score": 0.8, "source": "detection"},
        {"frame_index": 1, "camera_id": "left", "ball_detected": True, "ball_xy_m": [10.8, 10.0], "score": 0.6, "source": "detection"},
    ]}
    right = {"frames": [
        {"frame_index": 0, "camera_id": "right", "ball_detected": True, "ball_xy_m": [10.0, 10.0], "score": 0.7, "source": "detection"},
        {"frame_index": 1, "camera_id": "right", "ball_detected": True, "ball_xy_m": [25.0, 25.0], "score": 0.95, "source": "detection"},
    ]}
    kw = dict(left_ball=left, right_ball=right, alignment_left_start=0, alignment_right_start=0, aligned_frames=2)

    naive = fuse_ball_timelines(**kw)
    assert naive[1]["ball_detected"] is False  # ghost grabbed, then velocity-rejected -> ball lost

    fixed = fuse_ball_timelines(**kw, cross_camera_consistency=True)
    assert fixed[1]["ball_detected"] is True
    assert fixed[1]["camera_id"] == "left"
    assert fixed[1]["ball_xy_m"] == [10.8, 10.0]


def test_fuse_pick_consistent_unit():
    import numpy as np
    from product_pipeline.ball_tracking import _fuse_pick_consistent
    L = {"camera_id": "left", "ball_xy_m": [10.0, 10.0], "score": 0.6}
    R_near = {"camera_id": "right", "ball_xy_m": [10.5, 10.0], "score": 0.9}
    R_far = {"camera_id": "right", "ball_xy_m": [25.0, 25.0], "score": 0.95}
    # positions agree -> higher score wins
    assert _fuse_pick_consistent(L, R_near, None, 1, 1.5, 2.0, 8)["camera_id"] == "right"
    # disagree + trajectory anchored near left -> left wins despite lower score
    assert _fuse_pick_consistent(L, R_far, np.array([10.0, 10.0]), 1, 1.5, 2.0, 8)["camera_id"] == "left"
    # disagree but no recent trajectory -> fall back to higher score
    assert _fuse_pick_consistent(L, R_far, None, 1, 1.5, 2.0, 8)["camera_id"] == "right"


def test_fuse_rejects_low_score_prediction_clamped_to_field_edge():
    left = {"frames": [
        {
            "frame_index": 0,
            "camera_id": "left",
            "ball_detected": True,
            "ball_xy_m": [36.8, 10.0],
            "score": 0.74,
            "source": "detection",
        },
        {
            "frame_index": 1,
            "camera_id": "left",
            "ball_detected": True,
            "ball_xy_m": [37.25, 10.4],
            "score": 0.22,
            "source": "prediction",
        },
    ]}
    right = {"frames": [
        {"frame_index": 0, "camera_id": "right", "ball_detected": False},
        {"frame_index": 1, "camera_id": "right", "ball_detected": False},
    ]}

    timeline = fuse_ball_timelines(
        left_ball=left,
        right_ball=right,
        alignment_left_start=0,
        alignment_right_start=0,
        aligned_frames=2,
        interpolate_max_gap=0,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
    )

    assert timeline[0]["ball_detected"] is True
    assert timeline[1]["ball_detected"] is False
    assert timeline[1]["source"] == "rejected_edge_prediction"


def test_interpolation_only_bridges_short_same_camera_detection_track() -> None:
    timeline = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [10.0, 10.0],
            "score": 0.8,
            "source": "detection",
            "camera_id": "left",
            "track_id": 100001,
        },
        {"aligned_frame_index": 1, "ball_detected": False},
        {"aligned_frame_index": 2, "ball_detected": False},
        {
            "aligned_frame_index": 3,
            "ball_detected": True,
            "ball_xy_m": [11.5, 10.0],
            "score": 0.7,
            "source": "detection",
            "camera_id": "left",
            "track_id": 100001,
        },
    ]

    out = interpolate_ball_timeline(timeline, max_gap=3, max_speed_mps=25.0)

    assert out[1]["source"] == "interpolated"
    assert out[2]["source"] == "interpolated"
    assert out[1]["camera_id"] == "left"
    assert out[1]["track_id"] == 100001


def test_interpolation_does_not_bridge_camera_track_or_prediction_transition() -> None:
    base = {
        "aligned_frame_index": 0,
        "ball_detected": True,
        "ball_xy_m": [10.0, 10.0],
        "score": 0.8,
        "source": "detection",
        "camera_id": "left",
        "track_id": 100001,
    }
    end = {
        "aligned_frame_index": 2,
        "ball_detected": True,
        "ball_xy_m": [10.5, 10.0],
        "score": 0.7,
        "source": "detection",
        "camera_id": "right",
        "track_id": 100002,
    }

    camera_switch = interpolate_ball_timeline(
        [base, {"aligned_frame_index": 1, "ball_detected": False}, end],
        max_gap=3,
    )
    assert camera_switch[1]["ball_detected"] is False

    prediction_end = interpolate_ball_timeline(
        [
            base,
            {"aligned_frame_index": 1, "ball_detected": False},
            {**base, "aligned_frame_index": 2, "source": "prediction"},
        ],
        max_gap=3,
    )
    assert prediction_end[1]["ball_detected"] is False


def test_interpolation_respects_pilot_ball_speed_ceiling() -> None:
    timeline = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [0.0, 0.0],
            "score": 0.8,
            "source": "detection",
            "camera_id": "left",
            "track_id": 100001,
        },
        {"aligned_frame_index": 1, "ball_detected": False},
        {
            "aligned_frame_index": 2,
            "ball_detected": True,
            "ball_xy_m": [2.0, 0.0],
            "score": 0.8,
            "source": "detection",
            "camera_id": "left",
            "track_id": 100001,
        },
    ]

    out = interpolate_ball_timeline(timeline, max_gap=3, fps=30.0, max_speed_mps=25.0)

    assert out[1]["ball_detected"] is False
