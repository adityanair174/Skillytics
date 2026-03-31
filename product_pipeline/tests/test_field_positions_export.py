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
                        "score": 0.93,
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
