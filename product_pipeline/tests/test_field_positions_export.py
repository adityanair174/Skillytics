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


def test_outputs_are_streamed_to_disk_as_the_same_text_json_dumps_gives(tmp_path) -> None:
    """A whole match's outputs are GBs of JSON: they are written as they are encoded (and the field
    positions as they are derived) instead of as one string, byte for byte the same file."""
    import json

    from product_pipeline.report_export import (
        _field_positions_frames,
        _framed_json_chunks,
        _write_chunks_atomic,
        _write_json,
    )

    values = [
        {"frames": [{"tracks": []}, {"tracks": [{"x": 1.5, "s": 'é\n"q', "n": None, "b": True}]}], "meta": {}},
        [],
        {},
        "text",
        [float("nan"), float("inf"), 0.1 + 0.2, list(range(70_000))],
    ]
    for index, value in enumerate(values):
        path = tmp_path / f"v{index}.json"
        _write_json(path, value)
        assert path.read_text(encoding="utf-8") == json.dumps(value, indent=2)

    timeline = {
        "alignment": {"aligned_frames": 2, "pairing": {"dropped": []}},
        "frames": [
            {"aligned_frame_index": 0, "left_frame_index": 1, "right_frame_index": 0, "tracks": []},
            {
                "aligned_frame_index": 1,
                "left_frame_index": 2,
                "right_frame_index": 1,
                "tracks": [{"global_player_id": 3, "camera_id": "right", "field_xy_m": [1.0, 2.0], "score": 0.5}],
            },
        ],
    }
    for head, frames in (
        ({"alignment": timeline["alignment"]}, list(_field_positions_frames(timeline))),
        ({"alignment": {}}, []),
        ({}, [1, {"a": [[], {}]}]),
    ):
        path = tmp_path / "framed.json"
        _write_chunks_atomic(path, _framed_json_chunks(head, iter(frames)))
        assert path.read_text(encoding="utf-8") == json.dumps({**head, "frames": frames}, indent=2)
