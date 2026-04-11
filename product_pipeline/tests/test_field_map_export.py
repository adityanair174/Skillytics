from pathlib import Path

from product_pipeline.field_map_export import (
    build_field_map_timeline,
    export_field_map_overlay,
    filter_field_map_timeline,
    field_map_timeline_to_track_timeline,
)
from product_pipeline.io_models import FieldSpec


def test_build_field_map_timeline_fuses_same_frame_observations() -> None:
    timeline = {
        "alignment": {"aligned_frames": 1},
        "frames": [
            {
                "aligned_frame_index": 0,
                "left_frame_index": 5,
                "right_frame_index": 5,
                "tracks": [
                    {
                        "camera_id": "left",
                        "global_player_id": 7,
                        "field_xy_m": [0.0, 0.0],
                        "score": 0.9,
                    },
                    {
                        "camera_id": "right",
                        "global_player_id": 7,
                        "field_xy_m": [1.0, 0.0],
                        "score": 0.9,
                    },
                ],
            }
        ],
    }

    out = build_field_map_timeline(
        global_timeline=timeline,
        camera_rmse_m={"left": 0.1, "right": 1.0},
    )
    assert out["frames"]
    players = out["frames"][0]["players"]
    assert len(players) == 1
    assert players[0]["global_player_id"] == 7
    assert abs(players[0]["x_m"] - (1.0 / 11.0)) < 1e-6
    assert abs(players[0]["y_m"]) < 1e-9


def test_export_field_map_overlay_writes_mp4(tmp_path: Path) -> None:
    timeline = {
        "alignment": {"aligned_frames": 2},
        "frames": [
            {
                "aligned_frame_index": 0,
                "left_frame_index": 0,
                "right_frame_index": 0,
                "players": [{"global_player_id": 1, "x_m": 1.0, "y_m": 1.0}],
            },
            {
                "aligned_frame_index": 1,
                "left_frame_index": 1,
                "right_frame_index": 1,
                "players": [{"global_player_id": 1, "x_m": 3.0, "y_m": 2.0}],
            },
        ],
    }
    out_path = tmp_path / "field_map_overlay.mp4"

    info = export_field_map_overlay(
        field_map_timeline=timeline,
        field_spec=FieldSpec(length_m=10.0, width_m=5.0),
        out_path=out_path,
        fps=5.0,
        trail_frames=10,
        pixels_per_meter=20.0,
    )

    assert out_path.exists()
    assert out_path.stat().st_size > 0
    assert info["frames"] == 2
    assert info["fps"] == 5.0


def test_build_field_map_timeline_prefers_exact_and_drops_unsupported() -> None:
    timeline = {
        "alignment": {"aligned_frames": 2},
        "frames": [
            {
                "aligned_frame_index": 0,
                "left_frame_index": 0,
                "right_frame_index": 0,
                "tracks": [
                    {
                        "camera_id": "left",
                        "global_player_id": 7,
                        "field_xy_m": [1.0, 1.0],
                        "score": 0.9,
                        "projection_quality": "exact",
                        "projection_support_score": 1.0,
                    },
                    {
                        "camera_id": "right",
                        "global_player_id": 7,
                        "field_xy_m": [8.0, 1.0],
                        "score": 0.99,
                        "projection_quality": "degraded",
                        "projection_support_score": 0.5,
                    },
                    {
                        "camera_id": "left",
                        "global_player_id": 8,
                        "field_xy_m": [3.0, 2.0],
                        "score": 0.8,
                        "projection_quality": "unsupported",
                        "projection_support_score": 0.0,
                    },
                ],
            },
            {
                "aligned_frame_index": 1,
                "left_frame_index": 1,
                "right_frame_index": 1,
                "tracks": [
                    {
                        "camera_id": "left",
                        "global_player_id": 9,
                        "field_xy_m": [4.0, 2.0],
                        "score": 0.6,
                        "projection_quality": "degraded",
                        "projection_support_score": 0.5,
                    },
                    {
                        "camera_id": "right",
                        "global_player_id": 9,
                        "field_xy_m": [6.0, 2.0],
                        "score": 0.9,
                        "projection_quality": "degraded",
                        "projection_support_score": 0.7,
                    },
                ],
            },
        ],
    }

    out = build_field_map_timeline(global_timeline=timeline, camera_rmse_m={"left": 0.1, "right": 0.1})

    frame0 = out["frames"][0]
    assert len(frame0["players"]) == 1
    assert frame0["players"][0]["global_player_id"] == 7
    assert frame0["players"][0]["projection_quality"] == "exact"
    assert abs(frame0["players"][0]["x_m"] - 1.0) < 1e-9
    assert frame0["player_counts"] == {"exact": 1, "degraded": 0, "unsupported": 1, "total_groups": 2}

    frame1 = out["frames"][1]
    assert len(frame1["players"]) == 1
    assert frame1["players"][0]["projection_quality"] == "degraded"
    assert abs(frame1["players"][0]["x_m"] - 6.0) < 1e-9

    exact_only = filter_field_map_timeline(out, {"exact"})
    assert len(exact_only["frames"][0]["players"]) == 1
    assert exact_only["frames"][1]["players"] == []

    track_timeline = field_map_timeline_to_track_timeline(exact_only)
    assert track_timeline["frames"][0]["tracks"][0]["projection_quality"] == "exact"


def test_build_field_map_timeline_can_filter_single_camera() -> None:
    timeline = {
        "alignment": {"aligned_frames": 1},
        "frames": [
            {
                "aligned_frame_index": 0,
                "left_frame_index": 0,
                "right_frame_index": 0,
                "tracks": [
                    {
                        "camera_id": "left",
                        "global_player_id": 7,
                        "field_xy_m": [1.0, 2.0],
                        "score": 0.8,
                        "projection_quality": "exact",
                        "projection_support_score": 1.0,
                    },
                    {
                        "camera_id": "right",
                        "global_player_id": 7,
                        "field_xy_m": [9.0, 2.0],
                        "score": 0.9,
                        "projection_quality": "exact",
                        "projection_support_score": 1.0,
                    },
                ],
            }
        ],
    }

    out = build_field_map_timeline(
        global_timeline=timeline,
        camera_rmse_m={"left": 0.1, "right": 0.1},
        camera_filter="left",
    )

    players = out["frames"][0]["players"]
    assert len(players) == 1
    assert players[0]["camera_support"] == "left"
    assert abs(players[0]["x_m"] - 1.0) < 1e-9
