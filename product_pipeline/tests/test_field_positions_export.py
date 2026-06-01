from product_pipeline.report_export import _build_field_positions_timeline


def test_build_field_positions_timeline_basic_schema() -> None:
    timeline = {
        "alignment": {"aligned_frames": 1},
        "frames": [
            {
                "aligned_frame_index": 0,
                "left_frame_index": 10,
                "right_frame_index": 11,
                "tracks": [
                    {
                        "global_player_id": 7,
                        "camera_id": "left",
                        "field_xy_m": [12.5, 4.0],
                        "field_xy_m_unclamped": [13.1, 4.0],
                        "score": 0.93,
                        "projection_quality": "degraded",
                        "projection_support_score": 0.7,
                        "inside_anchor_hull": False,
                        "distance_to_anchor_hull_px": -15.0,
                        "below_anchor_band_px": 55.0,
                        "team_id": "team_a",
                        "team_assignment_source": "seed",
                        "team_assignment_margin": 0.42,
                        "is_core_player": True,
                    }
                ],
            }
        ],
    }

    out = _build_field_positions_timeline(timeline)
    assert out["alignment"]["aligned_frames"] == 1
    assert len(out["frames"]) == 1
    assert out["frames"][0]["aligned_frame_index"] == 0
    assert len(out["frames"][0]["players"]) == 1

    player = out["frames"][0]["players"][0]
    assert player["global_player_id"] == 7
    assert abs(player["x_m"] - 12.5) < 1e-9
    assert abs(player["y_m"] - 4.0) < 1e-9
    assert abs(player["x_m_unclamped"] - 13.1) < 1e-9
    assert player["projection_quality"] == "degraded"
    assert player["projection_support_score"] == 0.7
    assert player["inside_anchor_hull"] is False
    assert player["team_id"] == "team_a"
    assert player["team_assignment_source"] == "seed"
    assert player["team_assignment_margin"] == 0.42
    assert player["is_core_player"] is True


def test_build_field_positions_timeline_can_filter_camera_and_quality() -> None:
    timeline = {
        "alignment": {"aligned_frames": 1},
        "frames": [
            {
                "aligned_frame_index": 0,
                "left_frame_index": 0,
                "right_frame_index": 0,
                "tracks": [
                    {
                        "global_player_id": 7,
                        "camera_id": "left",
                        "field_xy_m": [10.0, 4.0],
                        "projection_quality": "exact",
                    },
                    {
                        "global_player_id": 8,
                        "camera_id": "left",
                        "field_xy_m": [11.0, 4.5],
                        "projection_quality": "degraded",
                    },
                    {
                        "global_player_id": 9,
                        "camera_id": "right",
                        "field_xy_m": [12.0, 5.0],
                        "projection_quality": "exact",
                    },
                ],
            }
        ],
    }

    out = _build_field_positions_timeline(
        timeline,
        camera_filter="left",
        allowed_projection_qualities={"exact"},
    )

    players = out["frames"][0]["players"]
    assert len(players) == 1
    assert players[0]["global_player_id"] == 7
    assert players[0]["camera_id"] == "left"
