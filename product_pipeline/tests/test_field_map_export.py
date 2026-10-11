from pathlib import Path

import product_pipeline.field_map_export as field_map_export_module
import pytest
from product_pipeline.field_map_export import (
    build_field_map_timeline,
    compute_fusion_stats,
    compute_render_coverage_stats,
    export_field_map_overlay,
    field_map_timeline_to_track_timeline,
    filter_field_map_timeline,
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


def test_product_field_map_draws_present_team_role_legend_with_canonical_colors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline = {
        "alignment": {"aligned_frames": 1},
        "frames": [
            {
                "aligned_frame_index": 0,
                "left_frame_index": 0,
                "right_frame_index": 0,
                "players": [
                    {"global_player_id": 1, "x_m": 1.0, "y_m": 1.0, "team_id": "team_a"},
                    {"global_player_id": 2, "x_m": 2.0, "y_m": 1.0, "team_id": "team_b"},
                    {"global_player_id": 3, "x_m": 3.0, "y_m": 1.0, "team_id": "goalkeeper"},
                    {"global_player_id": 4, "x_m": 4.0, "y_m": 1.0, "team_id": "unassigned"},
                    {"global_player_id": 5, "x_m": 5.0, "y_m": 1.0, "team_id": "non_player"},
                ],
            }
        ],
    }
    text_calls: list[str] = []
    circle_calls: list[tuple[int, tuple[int, int, int]]] = []
    original_put_text = field_map_export_module.cv2.putText
    original_circle = field_map_export_module.cv2.circle

    def _record_put_text(image, text, *args, **kwargs):
        text_calls.append(str(text))
        return original_put_text(image, text, *args, **kwargs)

    def _record_circle(image, center, radius, color, thickness, *args, **kwargs):
        circle_calls.append((int(radius), tuple(int(channel) for channel in color)))
        return original_circle(image, center, radius, color, thickness, *args, **kwargs)

    monkeypatch.setattr(field_map_export_module.cv2, "putText", _record_put_text)
    monkeypatch.setattr(field_map_export_module.cv2, "circle", _record_circle)

    info = export_field_map_overlay(
        field_map_timeline=timeline,
        field_spec=FieldSpec(length_m=12.0, width_m=6.0),
        out_path=tmp_path / "field_map_team_legend.mp4",
        fps=5.0,
        pixels_per_meter=28.0,
        render_style="product",
    )

    expected_roles = [
        {"team_id": "team_a", "label": "Team A", "color_bgr": [255, 120, 60]},
        {"team_id": "team_b", "label": "Team B", "color_bgr": [60, 90, 255]},
        {"team_id": "goalkeeper", "label": "Goalkeeper", "color_bgr": [0, 215, 255]},
        {"team_id": "unassigned", "label": "Unassigned", "color_bgr": [110, 110, 110]},
    ]
    assert info["render_style"] == "product"
    assert info["team_legend"] == {
        "requested": True,
        "enabled": True,
        "roles": expected_roles,
    }
    assert [text for text in text_calls if text in {role["label"] for role in expected_roles}] == [
        role["label"] for role in expected_roles
    ]
    assert [(4, tuple(role["color_bgr"])) for role in expected_roles] == [call for call in circle_calls if call[0] == 4]
    assert "non_player" not in {role["team_id"] for role in info["team_legend"]["roles"]}


def test_product_field_map_omits_legend_for_teamless_legacy_timeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline = {
        "alignment": {"aligned_frames": 1},
        "frames": [
            {
                "aligned_frame_index": 0,
                "left_frame_index": 0,
                "right_frame_index": 0,
                "players": [{"global_player_id": 1, "x_m": 1.0, "y_m": 1.0}],
            }
        ],
    }
    text_calls: list[str] = []
    original_put_text = field_map_export_module.cv2.putText

    def _record_put_text(image, text, *args, **kwargs):
        text_calls.append(str(text))
        return original_put_text(image, text, *args, **kwargs)

    monkeypatch.setattr(field_map_export_module.cv2, "putText", _record_put_text)

    info = export_field_map_overlay(
        field_map_timeline=timeline,
        field_spec=FieldSpec(length_m=10.0, width_m=5.0),
        out_path=tmp_path / "field_map_teamless.mp4",
        fps=5.0,
        pixels_per_meter=20.0,
        render_style="product",
    )

    assert info["team_legend"] == {
        "requested": True,
        "enabled": False,
        "roles": [],
    }
    assert not ({"Team A", "Team B", "Goalkeeper", "Unassigned"} & set(text_calls))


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
    assert frame0["players"][0]["trust_state"] == "single_camera_exact"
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


def test_dual_camera_fusion_right_fills_gap_when_left_absent() -> None:
    """Right camera contributes a player that left camera doesn't see at all."""
    timeline = {
        "alignment": {"aligned_frames": 1},
        "frames": [
            {
                "aligned_frame_index": 0,
                "left_frame_index": 0,
                "right_frame_index": 0,
                "tracks": [
                    # Left camera sees player 3 (exact).
                    {
                        "camera_id": "left",
                        "global_player_id": 3,
                        "field_xy_m": [5.0, 10.0],
                        "score": 0.9,
                        "projection_quality": "exact",
                        "projection_support_score": 1.0,
                    },
                    # Right camera sees player 3 too (exact, close → should fuse).
                    {
                        "camera_id": "right",
                        "global_player_id": 3,
                        "field_xy_m": [5.2, 10.1],
                        "score": 0.85,
                        "projection_quality": "exact",
                        "projection_support_score": 0.9,
                    },
                    # Right camera also sees player 9 — left camera cannot see this player.
                    {
                        "camera_id": "right",
                        "global_player_id": 9,
                        "field_xy_m": [30.0, 20.0],
                        "score": 0.8,
                        "projection_quality": "exact",
                        "projection_support_score": 0.85,
                    },
                ],
            }
        ],
    }

    out = build_field_map_timeline(
        global_timeline=timeline,
        camera_rmse_m={"left": 0.313, "right": 0.141},
    )

    players = out["frames"][0]["players"]
    assert len(players) == 2, "Both player 3 and player 9 should appear in the field map"

    by_id = {p["global_player_id"]: p for p in players}

    # Player 3: fused from both cameras (they agree within 2.0m).
    p3 = by_id[3]
    assert p3["projection_quality"] == "exact"
    assert p3["fusion_decision"] == "fused_agree"
    assert p3["trust_state"] == "fused_agree"
    assert p3["camera_support"] == "both"
    assert p3["camera_ids"] == ["left", "right"]
    assert "source_cameras" not in p3
    assert p3["agreement_distance_m"] is not None
    assert p3["agreement_distance_m"] < 2.0

    # Player 9: right camera fill — left camera has no observation for this player.
    p9 = by_id[9]
    assert p9["projection_quality"] == "exact"
    assert p9["fusion_decision"] == "right_only"
    assert p9["trust_state"] == "single_camera_exact"
    assert p9["camera_support"] == "right"
    assert p9["camera_ids"] == ["right"]
    assert abs(p9["x_m"] - 30.0) < 1e-9
    assert p9["agreement_distance_m"] is None  # No second camera to compare

    # Fusion metadata reflects dual-camera mode.
    assert out["fusion"]["mode"] == "dual_camera_confidence_weighted"
    assert out["fusion"]["active_cameras"] == 2


def test_dual_camera_fusion_disagreement_prefers_lower_rmse_camera() -> None:
    """When both cameras give exact but disagreeing positions, lower-RMSE camera wins."""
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
                        "global_player_id": 1,
                        "field_xy_m": [5.0, 5.0],
                        "score": 0.9,
                        "projection_quality": "exact",
                        "projection_support_score": 1.0,
                    },
                    # Right camera disagrees substantially (>2.0m apart).
                    {
                        "camera_id": "right",
                        "global_player_id": 1,
                        "field_xy_m": [15.0, 5.0],
                        "score": 0.9,
                        "projection_quality": "exact",
                        "projection_support_score": 1.0,
                    },
                ],
            }
        ],
    }

    # Right has better RMSE (0.141 < 0.313), so right should win on disagreement.
    out = build_field_map_timeline(
        global_timeline=timeline,
        camera_rmse_m={"left": 0.313, "right": 0.141},
    )
    player = out["frames"][0]["players"][0]
    assert player["projection_quality"] == "exact"
    assert player["fusion_decision"] == "best_by_weight"
    assert player["trust_state"] == "best_by_weight_disagreement"
    assert player["agreement_distance_m"] == pytest.approx(10.0, abs=1e-6)
    # Right camera wins: lower RMSE → higher weight → position closer to right's estimate.
    assert abs(player["x_m"] - 15.0) < 1e-6

    polished = filter_field_map_timeline(
        out,
        {"exact"},
        allowed_trust_states={"fused_agree", "single_camera_exact"},
    )
    assert polished["frames"][0]["players"] == []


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
    assert players[0]["trust_state"] == "single_camera_exact"
    assert abs(players[0]["x_m"] - 1.0) < 1e-9


def test_fusion_stats_track_disagreement_distances() -> None:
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
                        "global_player_id": 1,
                        "field_xy_m": [1.0, 1.0],
                        "score": 0.9,
                        "projection_quality": "exact",
                        "projection_support_score": 1.0,
                    },
                    {
                        "camera_id": "right",
                        "global_player_id": 1,
                        "field_xy_m": [4.5, 1.0],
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
        camera_rmse_m={"left": 0.3, "right": 0.1},
    )
    stats = compute_fusion_stats(out)
    assert stats["disagreement_count"] == 1
    assert stats["median_disagreement_distance_m"] == pytest.approx(3.5, abs=1e-6)
    assert stats["trust_state_counts"]["best_by_weight_disagreement"] == 1


def test_render_coverage_stats_uses_total_groups_from_source() -> None:
    timeline = {
        "alignment": {"aligned_frames": 2},
        "frames": [
            {
                "aligned_frame_index": 0,
                "left_frame_index": 0,
                "right_frame_index": 0,
                "players": [{"global_player_id": 1, "x_m": 1.0, "y_m": 1.0}],
                "player_counts": {"exact": 1, "degraded": 0, "unsupported": 2, "total_groups": 3},
            },
            {
                "aligned_frame_index": 1,
                "left_frame_index": 1,
                "right_frame_index": 1,
                "players": [{"global_player_id": 2, "x_m": 2.0, "y_m": 2.0}],
                "player_counts": {"exact": 1, "degraded": 0, "unsupported": 1, "total_groups": 2},
            },
        ],
    }

    stats = compute_render_coverage_stats(timeline)
    assert stats["mean_rendered_players_per_frame"] == 1.0
    assert stats["mean_total_groups_per_frame"] == 2.5
    assert stats["mean_rendered_fraction"] == 0.4167


def test_export_field_map_overlay_draws_trails_for_allowed_degraded_players(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline = {
        "alignment": {"aligned_frames": 2},
        "frames": [
            {
                "aligned_frame_index": 0,
                "left_frame_index": 0,
                "right_frame_index": 0,
                "players": [
                    {
                        "global_player_id": 5,
                        "x_m": 1.0,
                        "y_m": 1.0,
                        "projection_quality": "degraded",
                    }
                ],
            },
            {
                "aligned_frame_index": 1,
                "left_frame_index": 1,
                "right_frame_index": 1,
                "players": [
                    {
                        "global_player_id": 5,
                        "x_m": 2.0,
                        "y_m": 1.5,
                        "projection_quality": "degraded",
                    }
                ],
            },
        ],
    }
    out_path = tmp_path / "field_map_degraded.mp4"
    polylines_calls: list[int] = []

    original_polylines = field_map_export_module.cv2.polylines

    def _count_polylines(*args, **kwargs):
        polylines_calls.append(1)
        return original_polylines(*args, **kwargs)

    monkeypatch.setattr(field_map_export_module.cv2, "polylines", _count_polylines)

    export_field_map_overlay(
        field_map_timeline=timeline,
        field_spec=FieldSpec(length_m=10.0, width_m=5.0),
        out_path=out_path,
        fps=5.0,
        trail_frames=10,
        pixels_per_meter=20.0,
        allowed_projection_qualities={"degraded"},
    )

    assert out_path.exists()
    assert out_path.stat().st_size > 0
    assert polylines_calls, "Expected degraded player trails to be drawn when degraded quality is allowed"


def test_export_field_map_overlay_persists_last_trusted_player_briefly(tmp_path: Path) -> None:
    timeline = {
        "alignment": {"aligned_frames": 4},
        "frames": [
            {
                "aligned_frame_index": 0,
                "left_frame_index": 0,
                "right_frame_index": 0,
                "players": [
                    {
                        "global_player_id": 2,
                        "x_m": 1.0,
                        "y_m": 1.0,
                        "projection_quality": "exact",
                        "trust_state": "single_camera_exact",
                    }
                ],
            },
            {"aligned_frame_index": 1, "left_frame_index": 1, "right_frame_index": 1, "players": []},
            {"aligned_frame_index": 2, "left_frame_index": 2, "right_frame_index": 2, "players": []},
            {"aligned_frame_index": 3, "left_frame_index": 3, "right_frame_index": 3, "players": []},
        ],
    }

    info = export_field_map_overlay(
        field_map_timeline=timeline,
        field_spec=FieldSpec(length_m=10.0, width_m=5.0),
        out_path=tmp_path / "field_map_persist.mp4",
        fps=10.0,
        trail_frames=10,
        pixels_per_meter=20.0,
        display_hold_frames=1,
        display_fade_frames=3,
        bridgeable_trust_states={"single_camera_exact"},
    )

    assert info["display_smoothing"]["enabled"] is True
    assert info["display_smoothing"]["ghost_player_frames"] == 3
    assert info["display_smoothing"]["ghost_player_fade_frames"] == 2


def test_export_field_map_overlay_resets_history_for_implausible_gap_jump(tmp_path: Path) -> None:
    timeline = {
        "alignment": {"aligned_frames": 4},
        "frames": [
            {
                "aligned_frame_index": 0,
                "left_frame_index": 0,
                "right_frame_index": 0,
                "players": [
                    {
                        "global_player_id": 9,
                        "x_m": 1.0,
                        "y_m": 1.0,
                        "projection_quality": "exact",
                        "trust_state": "fused_agree",
                    }
                ],
            },
            {"aligned_frame_index": 1, "left_frame_index": 1, "right_frame_index": 1, "players": []},
            {"aligned_frame_index": 2, "left_frame_index": 2, "right_frame_index": 2, "players": []},
            {
                "aligned_frame_index": 3,
                "left_frame_index": 3,
                "right_frame_index": 3,
                "players": [
                    {
                        "global_player_id": 9,
                        "x_m": 20.0,
                        "y_m": 1.0,
                        "projection_quality": "exact",
                        "trust_state": "fused_agree",
                    }
                ],
            },
        ],
    }

    info = export_field_map_overlay(
        field_map_timeline=timeline,
        field_spec=FieldSpec(length_m=30.0, width_m=10.0),
        out_path=tmp_path / "field_map_speed_guard.mp4",
        fps=10.0,
        trail_frames=10,
        pixels_per_meter=20.0,
        display_hold_frames=1,
        display_fade_frames=2,
        display_max_speed_mps=5.0,
        bridgeable_trust_states={"fused_agree"},
    )

    assert info["display_smoothing"]["history_speed_resets"] == 1


def test_export_field_map_overlay_expires_player_trail_by_frame_age(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline = {
        "alignment": {"aligned_frames": 20},
        "frames": [
            {
                "aligned_frame_index": idx,
                "left_frame_index": idx,
                "right_frame_index": idx,
                "players": (
                    [
                        {
                            "global_player_id": 9,
                            "x_m": 1.0 if idx == 0 else 8.0,
                            "y_m": 1.0,
                            "projection_quality": "exact",
                            "trust_state": "fused_agree",
                        }
                    ]
                    if idx in {0, 15}
                    else []
                ),
            }
            for idx in range(20)
        ],
    }

    polylines_calls: list[int] = []
    original_polylines = field_map_export_module.cv2.polylines

    def _count_polylines(*args, **kwargs):
        polylines_calls.append(1)
        return original_polylines(*args, **kwargs)

    monkeypatch.setattr(field_map_export_module.cv2, "polylines", _count_polylines)

    info = export_field_map_overlay(
        field_map_timeline=timeline,
        field_spec=FieldSpec(length_m=10.0, width_m=5.0),
        out_path=tmp_path / "field_map_player_trail_age.mp4",
        fps=10.0,
        trail_frames=10,
        pixels_per_meter=20.0,
        display_max_speed_mps=None,
    )

    assert info["display_smoothing"]["player_trail_points_appended"] == 2
    assert info["display_smoothing"]["player_trail_points_expired"] == 1
    assert info["display_smoothing"]["player_trail_points_remaining"] == 1
    assert polylines_calls == []


def test_export_field_map_overlay_counts_dense_player_trail_expiry(
    tmp_path: Path,
) -> None:
    timeline = {
        "alignment": {"aligned_frames": 20},
        "frames": [
            {
                "aligned_frame_index": idx,
                "left_frame_index": idx,
                "right_frame_index": idx,
                "players": [
                    {
                        "global_player_id": 9,
                        "x_m": 1.0 + 0.1 * idx,
                        "y_m": 1.0,
                        "projection_quality": "exact",
                        "trust_state": "fused_agree",
                    }
                ],
            }
            for idx in range(20)
        ],
    }

    info = export_field_map_overlay(
        field_map_timeline=timeline,
        field_spec=FieldSpec(length_m=10.0, width_m=5.0),
        out_path=tmp_path / "field_map_player_trail_dense.mp4",
        fps=10.0,
        trail_frames=10,
        pixels_per_meter=20.0,
    )

    stats = info["display_smoothing"]
    assert stats["player_trail_points_appended"] == 20
    assert stats["player_trail_points_expired"] == 10
    assert stats["player_trail_points_remaining"] == 10


def test_export_field_map_overlay_uses_aligned_frame_gap_for_player_state(
    tmp_path: Path,
) -> None:
    timeline = {
        "alignment": {"aligned_frames": 11},
        "frames": [
            {
                "aligned_frame_index": 0,
                "left_frame_index": 0,
                "right_frame_index": 0,
                "players": [
                    {
                        "global_player_id": 9,
                        "x_m": 1.0,
                        "y_m": 1.0,
                        "projection_quality": "exact",
                        "trust_state": "fused_agree",
                    }
                ],
            },
            {
                "aligned_frame_index": 10,
                "left_frame_index": 10,
                "right_frame_index": 10,
                "players": [
                    {
                        "global_player_id": 9,
                        "x_m": 8.0,
                        "y_m": 1.0,
                        "projection_quality": "exact",
                        "trust_state": "fused_agree",
                    }
                ],
            },
        ],
    }

    info = export_field_map_overlay(
        field_map_timeline=timeline,
        field_spec=FieldSpec(length_m=10.0, width_m=5.0),
        out_path=tmp_path / "field_map_aligned_gap.mp4",
        fps=10.0,
        trail_frames=20,
        pixels_per_meter=20.0,
        display_max_speed_mps=5.0,
    )

    assert info["display_smoothing"]["history_speed_resets"] == 1


def test_export_field_map_overlay_expires_ball_trail_by_frame_age(tmp_path: Path) -> None:
    timeline = {
        "alignment": {"aligned_frames": 20},
        "frames": [
            {
                "aligned_frame_index": idx,
                "left_frame_index": idx,
                "right_frame_index": idx,
                "players": [],
            }
            for idx in range(20)
        ],
    }
    ball_timeline = [
        {"aligned_frame_index": 0, "ball_detected": True, "ball_xy_m": [1.0, 1.0], "source": "detection"},
        {"aligned_frame_index": 19, "ball_detected": True, "ball_xy_m": [20.0, 1.0], "source": "detection"},
    ]

    info = export_field_map_overlay(
        field_map_timeline=timeline,
        field_spec=FieldSpec(length_m=30.0, width_m=10.0),
        out_path=tmp_path / "field_map_ball_gap.mp4",
        fps=10.0,
        trail_frames=10,
        pixels_per_meter=20.0,
        ball_timeline=ball_timeline,
    )

    stats = info["display_smoothing"]
    assert stats["ball_trail_resets"] == 0
    assert stats["ball_trail_reset_reasons"] == {}
    assert stats["ball_trail_points_expired"] == 1
    assert stats["ball_trail_points_remaining"] == 1


def test_export_field_map_overlay_removes_stale_trail_during_terminal_gap(
    tmp_path: Path,
) -> None:
    timeline = {
        "alignment": {"aligned_frames": 20},
        "frames": [
            {
                "aligned_frame_index": idx,
                "left_frame_index": idx,
                "right_frame_index": idx,
                "players": [],
            }
            for idx in range(20)
        ],
    }
    ball_timeline = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [1.0, 1.0],
            "source": "detection",
        },
        {
            "aligned_frame_index": 1,
            "ball_detected": True,
            "ball_xy_m": [1.2, 1.0],
            "source": "detection",
        },
    ]

    info = export_field_map_overlay(
        field_map_timeline=timeline,
        field_spec=FieldSpec(length_m=30.0, width_m=10.0),
        out_path=tmp_path / "field_map_ball_terminal_gap.mp4",
        fps=10.0,
        trail_frames=30,
        ball_trail_frames=3,
        pixels_per_meter=20.0,
        ball_timeline=ball_timeline,
    )

    stats = info["display_smoothing"]
    assert stats["ball_trail_points_appended"] == 2
    assert stats["ball_trail_points_expired"] == 2
    assert stats["ball_trail_points_remaining"] == 0


def test_export_field_map_overlay_uses_separate_ball_trail_and_speed_limits(
    tmp_path: Path,
) -> None:
    timeline = {
        "alignment": {"aligned_frames": 2},
        "frames": [
            {
                "aligned_frame_index": idx,
                "left_frame_index": idx,
                "right_frame_index": idx,
                "players": [],
            }
            for idx in range(2)
        ],
    }
    ball_timeline = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [1.0, 1.0],
            "source": "detection",
        },
        {
            "aligned_frame_index": 1,
            "ball_detected": True,
            "ball_xy_m": [20.0, 1.0],
            "source": "detection",
        },
    ]

    info = export_field_map_overlay(
        field_map_timeline=timeline,
        field_spec=FieldSpec(length_m=30.0, width_m=10.0),
        out_path=tmp_path / "field_map_ball_limits.mp4",
        fps=10.0,
        trail_frames=30,
        ball_trail_frames=3,
        pixels_per_meter=20.0,
        ball_timeline=ball_timeline,
        display_max_speed_mps=1_000.0,
        ball_display_max_speed_mps=5.0,
    )

    assert info["trail_frames"] == 30
    assert info["ball_trail_frames"] == 3
    assert info["display_smoothing"]["ball_trail_frames"] == 3
    assert info["display_smoothing"]["max_speed_mps"] == 1_000.0
    assert info["display_smoothing"]["ball_max_speed_mps"] == 5.0
    # The speed guard must also run between adjacent frames (delta == 1).
    assert info["display_smoothing"]["ball_trail_resets"] == 1
    assert info["display_smoothing"]["ball_trail_reset_reasons"] == {"speed": 1}


def test_product_renderer_falls_back_to_promoted_ball_limits(tmp_path: Path) -> None:
    timeline = {
        "alignment": {"aligned_frames": 1},
        "frames": [
            {
                "aligned_frame_index": 0,
                "left_frame_index": 0,
                "right_frame_index": 0,
                "players": [],
            }
        ],
    }

    info = export_field_map_overlay(
        field_map_timeline=timeline,
        field_spec=FieldSpec(length_m=30.0, width_m=10.0),
        out_path=tmp_path / "field_map_product_ball_defaults.mp4",
        fps=10.0,
        trail_frames=45,
        display_max_speed_mps=12.5,
        ball_timeline=[],
        render_style="product",
    )

    assert info["trail_frames"] == 45
    assert info["ball_trail_frames"] == 15
    assert info["display_smoothing"]["ball_max_speed_mps"] == 35.0


def test_export_field_map_overlay_breaks_trail_at_uncertain_ball_but_draws_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline = {
        "alignment": {"aligned_frames": 3},
        "frames": [
            {
                "aligned_frame_index": idx,
                "left_frame_index": idx,
                "right_frame_index": idx,
                "players": [],
            }
            for idx in range(3)
        ],
    }
    ball_timeline = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [1.0, 1.0],
            "source": "detection",
            "display_trail_eligible": True,
            "display_trail_reset": True,
            "display_trail_reset_reason": "segment_start",
        },
        {
            "aligned_frame_index": 1,
            "ball_detected": True,
            "ball_xy_m": [2.0, 1.0],
            "source": "detection",
            "display_trust": "uncertain_edge",
            "display_trail_eligible": False,
            "display_trail_reset": True,
        },
        {
            "aligned_frame_index": 2,
            "ball_detected": True,
            "ball_xy_m": [3.0, 1.0],
            "source": "detection",
            "display_trail_eligible": True,
            "display_trail_reset": True,
            "display_trail_reset_reason": "segment_start",
        },
    ]

    circle_calls = []
    original_circle = field_map_export_module.cv2.circle

    def _record_circle(image, center, radius, color, thickness, *args, **kwargs):
        circle_calls.append((center, radius, color, thickness))
        return original_circle(image, center, radius, color, thickness, *args, **kwargs)

    monkeypatch.setattr(field_map_export_module.cv2, "circle", _record_circle)

    info = export_field_map_overlay(
        field_map_timeline=timeline,
        field_spec=FieldSpec(length_m=10.0, width_m=5.0),
        out_path=tmp_path / "field_map_uncertain_ball.mp4",
        fps=10.0,
        trail_frames=30,
        ball_trail_frames=2,
        pixels_per_meter=20.0,
        ball_timeline=ball_timeline,
        render_style="product",
    )

    stats = info["display_smoothing"]
    assert stats["ball_uncertain_frames"] == 1
    assert stats["ball_trail_points_appended"] == 2
    assert stats["ball_explicit_trail_reset_frames"] == 3
    assert stats["ball_trail_resets"] == 1
    assert stats["ball_trail_reset_reasons"] == {"trail_ineligible": 1}
    assert stats["ball_uncertainty_reasons"] == {"uncertain_edge": 1}
    # Even product rendering keeps an excluded measurement visible, but hollow (positive thickness),
    # and at least as large as the trusted ball marker so it is never hidden under a player.
    assert any(
        radius >= 10 and color == (0, 165, 255) and thickness > 0 for _center, radius, color, thickness in circle_calls
    )


def test_export_field_map_overlay_does_not_persist_uncertain_ball_as_ghost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline = {
        "alignment": {"aligned_frames": 3},
        "frames": [
            {
                "aligned_frame_index": idx,
                "left_frame_index": idx,
                "right_frame_index": idx,
                "players": [],
            }
            for idx in range(3)
        ],
    }
    ball_timeline = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [1.0, 1.0],
            "source": "detection",
            "display_trail_eligible": True,
            "display_trail_reset": True,
            "display_trail_reset_reason": "segment_start",
        },
        {
            "aligned_frame_index": 1,
            "ball_detected": True,
            "ball_xy_m": [2.0, 1.0],
            "source": "detection",
            "display_trust": "uncertain_camera_disagreement",
            "display_trail_eligible": False,
            "display_trail_reset": True,
        },
    ]

    circle_centers = []
    original_circle = field_map_export_module.cv2.circle

    def _record_circle(image, center, radius, color, thickness, *args, **kwargs):
        circle_centers.append(center)
        return original_circle(image, center, radius, color, thickness, *args, **kwargs)

    monkeypatch.setattr(field_map_export_module.cv2, "circle", _record_circle)

    export_field_map_overlay(
        field_map_timeline=timeline,
        field_spec=FieldSpec(length_m=10.0, width_m=5.0),
        out_path=tmp_path / "field_map_uncertain_ball_no_ghost.mp4",
        fps=10.0,
        pixels_per_meter=20.0,
        margin_px=42,
        ball_timeline=ball_timeline,
    )

    # (2 m, 1 m) maps to (82 px, 62 px). It is drawn once as a hollow
    # uncertainty marker, then never re-used for the following ghost frame.
    assert circle_centers.count((82, 62)) == 1


def test_bridge_field_map_timeline_fills_gap_and_rejects_teleport() -> None:
    from product_pipeline.field_map_export import bridge_field_map_timeline

    def _frame(idx, players):
        return {
            "aligned_frame_index": idx,
            "left_frame_index": idx,
            "right_frame_index": idx,
            "players": players,
            "player_counts": {},
        }

    def _player(gid, x, y):
        return {"global_player_id": gid, "x_m": float(x), "y_m": float(y), "projection_quality": "exact"}

    frames = []
    for idx in range(10):
        players = []
        # gid 1: visible at 0-2 and 6-9 with a 3-frame hole, 1 m apart -> bridge.
        if idx <= 2 or idx >= 6:
            players.append(_player(1, 10.0 + (0.0 if idx <= 2 else 1.0), 5.0))
        # gid 2: visible at 0 and 9, 30 m apart -> implied sprint, do not bridge.
        if idx in (0, 9):
            players.append(_player(2, 1.0 if idx == 0 else 31.0, 5.0))
        frames.append(_frame(idx, players))

    bridged, stats = bridge_field_map_timeline(
        {"alignment": {}, "frames": frames, "fusion": {}},
        max_gap_frames=150,
        fps=30.0,
        max_bridge_speed_mps=12.5,
    )

    by_frame = {f["aligned_frame_index"]: f for f in bridged["frames"]}
    gid1_frames = [i for i in range(10) if any(p["global_player_id"] == 1 for p in by_frame[i]["players"])]
    assert gid1_frames == list(range(10)), "gap must be fully bridged"
    mid = [p for p in by_frame[4]["players"] if p["global_player_id"] == 1][0]
    assert mid["bridged"] is True
    assert 10.0 < mid["x_m"] < 11.0
    gid2_frames = [i for i in range(10) if any(p["global_player_id"] == 2 for p in by_frame[i]["players"])]
    assert gid2_frames == [0, 9], "teleport-speed gap must not be bridged"
    assert stats["bridged_gap_count"] == 1
    assert stats["gaps_skipped_speed"] == 1


def test_compute_production_readiness_gates() -> None:
    from product_pipeline.field_map_export import compute_production_readiness

    def _timeline(positions_by_frame):
        frames = []
        for idx, players in enumerate(positions_by_frame):
            frames.append(
                {
                    "aligned_frame_index": idx,
                    "players": [{"global_player_id": gid, "x_m": float(x), "y_m": float(y)} for gid, x, y in players],
                }
            )
        return {"frames": frames}

    # continuous identity + validated calibration -> passes
    good = _timeline([[(1, 10.0 + 0.01 * i, 5.0)] for i in range(100)])
    ready = compute_production_readiness(
        good,
        fps=30.0,
        min_identity_frames=50,
        calibration_validated=True,
        calibration_validation_status="held_out_validated",
    )
    assert ready["passes"] is True
    assert ready["teleport_count"] == 0

    # Perfect identity continuity must NOT confer readiness on its own: the
    # metres those identities sit at come from the homography, so unvalidated
    # calibration withholds readiness even with flawless tracking.
    unvalidated = compute_production_readiness(good, fps=30.0, min_identity_frames=50)
    assert unvalidated["gates"]["presence"] is True
    assert unvalidated["gates"]["teleports"] is True
    assert unvalidated["gates"]["calibration_validated"] is False
    assert unvalidated["passes"] is False
    assert unvalidated["calibration_validation"] == "unvalidated"

    # same identity with a 60-frame hole and a teleport -> fails both gates
    rows = []
    for i in range(100):
        if 20 <= i < 80:
            rows.append([])
        else:
            rows.append([(1, 10.0 if i < 20 else 30.0, 5.0)])
    bad = compute_production_readiness(_timeline(rows), fps=30.0, min_identity_frames=30)
    assert bad["passes"] is False
    assert bad["gates"]["max_gap"] is False


def test_reid_physics_filter_rejects_impossible_temporal_merge() -> None:
    from product_pipeline.associate_global_reid import _filter_physically_feasible_pairs
    from product_pipeline.merge_player_tracklets_reid import TrackRecord

    def _record(camera, local_id, frames, xy):
        return TrackRecord(
            key=(camera, local_id),
            clip_id=camera,
            camera=camera,
            frames=set(frames),
            start_frame=min(frames),
            end_frame=max(frames),
            embedding=None,
            field_xy_by_frame={f: xy for f in frames},
            detection_count=len(frames),
        )

    # A ends at (10,5) frame 9; B starts at (11,5) frame 20 -> feasible walk.
    # C starts at (35,5) frame 20 -> 25 m in 11 frames (~68 m/s) -> impossible.
    a = _record("left", 0, range(0, 10), (10.0, 5.0))
    b = _record("left", 1, range(20, 30), (11.0, 5.0))
    c = _record("left", 2, range(20, 30), (35.0, 5.0))
    records = [a, b, c]
    pairs = [(0.1, 0, 1), (0.1, 0, 2)]
    kept, rejected = _filter_physically_feasible_pairs(pairs, records, max_speed_mps=9.0, slack_m=2.0, fps=30.0)
    assert (0.1, 0, 1) in kept
    assert (0.1, 0, 2) not in kept
    assert rejected == 1


def test_practice_readiness_skips_continuity_but_still_catches_teleports() -> None:
    from product_pipeline.field_map_export import compute_production_readiness

    def _timeline(positions_by_frame):
        return {
            "frames": [
                {
                    "aligned_frame_index": idx,
                    "players": [{"global_player_id": g, "x_m": x, "y_m": y} for g, x, y in players],
                }
                for idx, players in enumerate(positions_by_frame)
            ]
        }

    # Player 1 steps off for 4 s and comes back: fails match continuity, fine for a practice.
    stepped_off = _timeline([[(1, 10.0, 5.0)] if not 100 <= i < 220 else [] for i in range(300)])
    match = compute_production_readiness(stepped_off, fps=30.0, calibration_validated=True)
    practice = compute_production_readiness(stepped_off, fps=30.0, calibration_validated=True, continuity_gates=False)
    assert match["passes"] is False
    assert practice["passes"] is True
    assert practice["gates"]["presence"] is None and practice["gates"]["max_gap"] is None
    assert practice["continuity_gates"] == "not_applicable_practice_session"

    # A 20 m jump within a second is still a teleport, practice or not.
    jumped = _timeline([[(1, 10.0 if i < 50 else 30.0, 5.0)] for i in range(100)])
    assert (
        compute_production_readiness(jumped, fps=30.0, calibration_validated=True, continuity_gates=False)["passes"]
        is False
    )
