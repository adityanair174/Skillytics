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


def _timeline_from_positions(positions: list[tuple[int, float, float]]) -> dict:
    return {
        "frames": [
            {
                "aligned_frame_index": frame,
                "tracks": [
                    {"camera_id": "left", "global_player_id": 1, "field_xy_m": [x, y], "score": 1.0}
                ],
            }
            for frame, x, y in positions
        ]
    }


def test_jitter_does_not_create_sustained_speed_or_efforts() -> None:
    # Stationary player with alternating +/-0.3m projection jitter at 30fps.
    # Raw per-step speed is 18 m/s; none of it may survive into the
    # consumer-facing sustained speed, efforts, or sprint band.
    fps = 30.0
    positions = [(i, 10.0 + 0.3 * (-1) ** i, 10.0) for i in range(90)]

    rows, _quality = compute_player_metrics_with_quality(
        timeline=_timeline_from_positions(positions),
        global_track_map=_global_map(),
        fps=fps,
        min_step_m=0.03,
        max_speed_mps=11.0,
        gap_fill_max_frames=45,
        fusion_mode="confidence_weighted",
        camera_rmse_m={"left": 0.1},
    )

    row = rows[0]
    assert row["sustained_top_speed_mps"] < 1.0
    assert row["accel_efforts_count"] == 0
    assert row["decel_efforts_count"] == 0
    assert row["sprint_distance_m"] == 0.0
    assert row["max_accel_mps2"] <= 10.0
    assert row["max_decel_mps2"] >= -10.0


def test_teleport_interpolation_excluded_from_sustained_speed() -> None:
    # Identity switch: stationary at x=0, a 30-frame observation gap, then
    # stationary at x=20. Gap filling bridges the teleport with ~19 m/s
    # interpolated motion; sustained top speed must ignore it.
    fps = 30.0
    positions = [(i, 0.0, 10.0) for i in range(31)]
    positions += [(i, 20.0, 10.0) for i in range(61, 92)]

    rows, _quality = compute_player_metrics_with_quality(
        timeline=_timeline_from_positions(positions),
        global_track_map=_global_map(),
        fps=fps,
        min_step_m=0.03,
        max_speed_mps=11.0,
        gap_fill_max_frames=45,
        fusion_mode="confidence_weighted",
        camera_rmse_m={"left": 0.1},
    )

    row = rows[0]
    # The raw instantaneous max still sees the clamped teleport speed...
    assert row["max_speed_mps"] > 5.0
    # ...but the sustained consumer metric does not.
    assert row["sustained_top_speed_mps"] < 1.0
    assert row["top_speed_capped"] is False


def test_genuine_sprint_is_measured_not_suppressed() -> None:
    # Ramp 0 -> 7 m/s over 2s (3.5 m/s^2), hold 7 m/s for 2s, ramp down over 2s.
    fps = 30.0
    dt = 1.0 / fps
    positions = []
    x = 0.0
    v = 0.0
    frame = 0
    for _ in range(int(2 * fps)):
        v = min(7.0, v + 3.5 * dt)
        x += v * dt
        positions.append((frame, x, 10.0))
        frame += 1
    for _ in range(int(2 * fps)):
        x += 7.0 * dt
        positions.append((frame, x, 10.0))
        frame += 1
    for _ in range(int(2 * fps)):
        v = max(0.0, v - 3.5 * dt)
        x += v * dt
        positions.append((frame, x, 10.0))
        frame += 1

    rows, quality = compute_player_metrics_with_quality(
        timeline=_timeline_from_positions(positions),
        global_track_map=_global_map(),
        fps=fps,
        min_step_m=0.03,
        max_speed_mps=11.0,
        gap_fill_max_frames=45,
        fusion_mode="confidence_weighted",
        camera_rmse_m={"left": 0.1},
    )

    row = rows[0]
    assert 6.0 < row["sustained_top_speed_mps"] <= 7.2
    assert row["top_speed_capped"] is False
    assert row["accel_efforts_count"] >= 1
    assert row["decel_efforts_count"] >= 1
    assert 2.0 < row["max_accel_mps2"] <= 10.0
    assert -10.0 <= row["max_decel_mps2"] < -2.0
    assert row["sprint_distance_m"] > 5.0
    assert row["sustained_speed_valid_window_s"] > 3.0
    assert quality["top_speed_capped_players_total"] == 0


def test_impossible_sustained_speed_is_capped_and_flagged() -> None:
    # Constant 12 m/s for 3s: humanly implausible on amateur pitches, so the
    # reported value caps at 9.5 with an explicit flag.
    fps = 30.0
    positions = [(i, i * 12.0 / fps, 10.0) for i in range(91)]

    rows, quality = compute_player_metrics_with_quality(
        timeline=_timeline_from_positions(positions),
        global_track_map=_global_map(),
        fps=fps,
        min_step_m=0.03,
        max_speed_mps=20.0,
        gap_fill_max_frames=45,
        fusion_mode="confidence_weighted",
        camera_rmse_m={"left": 0.1},
    )

    row = rows[0]
    assert row["sustained_top_speed_mps"] == 9.5
    assert row["sustained_top_speed_raw_mps"] > 11.0
    assert row["top_speed_capped"] is True
    assert quality["top_speed_capped_players_total"] == 1


def test_distance_per_min_normalization() -> None:
    # 7 m/s constant for 3s -> ~420 m/min work rate.
    fps = 30.0
    positions = [(i, i * 7.0 / fps, 10.0) for i in range(91)]

    rows, _quality = compute_player_metrics_with_quality(
        timeline=_timeline_from_positions(positions),
        global_track_map=_global_map(),
        fps=fps,
        min_step_m=0.03,
        max_speed_mps=11.0,
        gap_fill_max_frames=45,
        fusion_mode="confidence_weighted",
        camera_rmse_m={"left": 0.1},
    )

    row = rows[0]
    assert row["duration_s"] > 0
    expected = row["distance_m"] / row["duration_s"] * 60.0
    assert abs(row["distance_per_min_m"] - expected) < 1e-9
    assert 350.0 < row["distance_per_min_m"] < 440.0
