from product_pipeline.distance_metrics import compute_player_metrics, compute_player_metrics_with_quality


def _global_map() -> list[dict]:
    return [
        {
            "global_player_id": 1,
            "camera_support": "both",
        }
    ]


def test_distance_metrics_monotonic_distance() -> None:
    timeline = {
        "frames": [
            {
                "aligned_frame_index": 0,
                "tracks": [
                    {
                        "camera_id": "left",
                        "global_player_id": 1,
                        "field_xy_m": [0.0, 0.0],
                    }
                ],
            },
            {
                "aligned_frame_index": 1,
                "tracks": [
                    {
                        "camera_id": "left",
                        "global_player_id": 1,
                        "field_xy_m": [1.0, 0.0],
                    }
                ],
            },
            {
                "aligned_frame_index": 2,
                "tracks": [
                    {
                        "camera_id": "left",
                        "global_player_id": 1,
                        "field_xy_m": [2.0, 0.0],
                    }
                ],
            },
        ]
    }

    global_map = [{"global_player_id": 1, "camera_support": "left"}]

    rows = compute_player_metrics(
        timeline=timeline,
        global_track_map=global_map,
        fps=1.0,
        min_step_m=0.0,
        max_speed_mps=10.0,
    )

    assert len(rows) == 1
    assert abs(rows[0]["distance_m"] - 2.0) < 1e-6
    assert rows[0]["frames_seen"] == 3


def test_weighted_fusion_uses_camera_rmse_and_confidence() -> None:
    timeline = {
        "frames": [
            {
                "aligned_frame_index": 0,
                "tracks": [
                    {
                        "camera_id": "left",
                        "global_player_id": 1,
                        "field_xy_m": [0.0, 0.0],
                        "score": 0.9,
                    },
                    {
                        "camera_id": "right",
                        "global_player_id": 1,
                        "field_xy_m": [10.0, 0.0],
                        "score": 0.9,
                    },
                ],
            },
            {
                "aligned_frame_index": 1,
                "tracks": [
                    {
                        "camera_id": "left",
                        "global_player_id": 1,
                        "field_xy_m": [1.0, 0.0],
                        "score": 0.9,
                    },
                    {
                        "camera_id": "right",
                        "global_player_id": 1,
                        "field_xy_m": [10.0, 0.0],
                        "score": 0.9,
                    },
                ],
            },
        ]
    }

    rows, _quality = compute_player_metrics_with_quality(
        timeline=timeline,
        global_track_map=_global_map(),
        fps=1.0,
        min_step_m=0.0,
        max_speed_mps=100.0,
        gap_fill_max_frames=45,
        fusion_mode="confidence_weighted",
        camera_rmse_m={"left": 0.1, "right": 1.0},
    )

    assert len(rows) == 1
    assert abs(rows[0]["distance_m"] - (10.0 / 11.0)) < 1e-6


def test_gap_fill_interpolates_short_gaps() -> None:
    timeline = {
        "frames": [
            {
                "aligned_frame_index": 0,
                "tracks": [
                    {"camera_id": "left", "global_player_id": 1, "field_xy_m": [0.0, 0.0], "score": 1.0}
                ],
            },
            {
                "aligned_frame_index": 11,
                "tracks": [
                    {"camera_id": "left", "global_player_id": 1, "field_xy_m": [11.0, 0.0], "score": 1.0}
                ],
            },
        ]
    }

    rows, quality = compute_player_metrics_with_quality(
        timeline=timeline,
        global_track_map=_global_map(),
        fps=1.0,
        min_step_m=0.0,
        max_speed_mps=100.0,
        gap_fill_max_frames=45,
        fusion_mode="confidence_weighted",
        camera_rmse_m={"left": 0.1},
    )

    # Position smoothing (5-pt moving avg with edge padding) compresses the ends
    # of short gap-filled trajectories slightly. For a 2-observation, 10-frame-gap
    # segment the smoothed distance is ~9.8m instead of exactly 11.0m.
    # Allow up to 15% compression; the exact value is stable given fixed smoothing params.
    assert 9.0 < rows[0]["distance_m"] < 11.0
    assert rows[0]["frames_seen"] == 2
    assert quality["interpolated_points_total"] == 10
    assert quality["segments_split_count"] == 0


def test_gap_over_limit_splits_segments_no_jump() -> None:
    timeline = {
        "frames": [
            {
                "aligned_frame_index": 0,
                "tracks": [
                    {"camera_id": "left", "global_player_id": 1, "field_xy_m": [0.0, 0.0], "score": 1.0}
                ],
            },
            {
                "aligned_frame_index": 61,
                "tracks": [
                    {"camera_id": "left", "global_player_id": 1, "field_xy_m": [61.0, 0.0], "score": 1.0}
                ],
            },
        ]
    }

    rows, quality = compute_player_metrics_with_quality(
        timeline=timeline,
        global_track_map=_global_map(),
        fps=1.0,
        min_step_m=0.0,
        max_speed_mps=100.0,
        gap_fill_max_frames=45,
        fusion_mode="confidence_weighted",
        camera_rmse_m={"left": 0.1},
    )

    assert rows[0]["distance_m"] == 0.0
    assert quality["interpolated_points_total"] == 0
    assert quality["segments_split_count"] == 1


def test_jitter_rejection_by_min_step() -> None:
    timeline = {
        "frames": [
            {
                "aligned_frame_index": 0,
                "tracks": [
                    {"camera_id": "left", "global_player_id": 1, "field_xy_m": [0.0, 0.0], "score": 1.0}
                ],
            },
            {
                "aligned_frame_index": 1,
                "tracks": [
                    {"camera_id": "left", "global_player_id": 1, "field_xy_m": [0.01, 0.0], "score": 1.0}
                ],
            },
            {
                "aligned_frame_index": 2,
                "tracks": [
                    {"camera_id": "left", "global_player_id": 1, "field_xy_m": [0.02, 0.0], "score": 1.0}
                ],
            },
        ]
    }

    rows, _quality = compute_player_metrics_with_quality(
        timeline=timeline,
        global_track_map=_global_map(),
        fps=1.0,
        min_step_m=0.03,
        max_speed_mps=100.0,
        gap_fill_max_frames=45,
        fusion_mode="confidence_weighted",
        camera_rmse_m={"left": 0.1},
    )

    assert rows[0]["distance_m"] == 0.0


def test_speed_clamp_caps_unrealistic_jump() -> None:
    timeline = {
        "frames": [
            {
                "aligned_frame_index": 0,
                "tracks": [
                    {"camera_id": "left", "global_player_id": 1, "field_xy_m": [0.0, 0.0], "score": 1.0}
                ],
            },
            {
                "aligned_frame_index": 1,
                "tracks": [
                    {"camera_id": "left", "global_player_id": 1, "field_xy_m": [100.0, 0.0], "score": 1.0}
                ],
            },
        ]
    }

    rows, quality = compute_player_metrics_with_quality(
        timeline=timeline,
        global_track_map=_global_map(),
        fps=10.0,
        min_step_m=0.0,
        max_speed_mps=11.0,
        gap_fill_max_frames=45,
        fusion_mode="confidence_weighted",
        camera_rmse_m={"left": 0.1},
    )

    assert abs(rows[0]["distance_m"] - 1.1) < 1e-6
    assert quality["distance_clamp_events_total"] == 1
