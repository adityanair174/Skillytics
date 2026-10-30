from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline.analytics_visuals import export_analytics_visuals
from product_pipeline.game_analytics import compute_game_analytics
from product_pipeline.io_models import FieldSpec


def _field_map_timeline() -> dict:
    frames = []
    for i in range(8):
        frames.append(
            {
                "aligned_frame_index": i,
                "players": [
                    {
                        "global_player_id": 1,
                        "team_id": "team_a",
                        "x_m": 8.0 + i * 0.2,
                        "y_m": 10.0,
                        "trust_state": "fused_agree",
                    },
                    {
                        "global_player_id": 2,
                        "team_id": "team_a",
                        "x_m": 18.0 + i * 0.2,
                        "y_m": 12.0,
                        "trust_state": "fused_agree",
                    },
                ],
            }
        )
    return {"frames": frames}


def _ball_timeline() -> list[dict]:
    positions = [
        [8.1, 10.0],
        [8.0, 10.1],
        [8.2, 10.0],
        [18.1, 12.0],
        [18.2, 12.1],
        [18.3, 12.0],
        None,
        None,
    ]
    out = []
    for i, xy in enumerate(positions):
        if xy is None:
            out.append({"aligned_frame_index": i, "ball_detected": False})
        else:
            out.append({"aligned_frame_index": i, "ball_detected": True, "ball_xy_m": xy})
    return out


def test_export_analytics_visuals_writes_manifest_and_key_artifacts(tmp_path: Path) -> None:
    field_map = _field_map_timeline()
    ball = _ball_timeline()
    player_metrics = [
        {
            "global_player_id": 1,
            "team_id": "team_a",
            "distance_m": 42.0,
            "max_speed_mps": 5.5,
            "walk_distance_m": 10.0,
            "jog_distance_m": 20.0,
            "run_distance_m": 10.0,
            "sprint_distance_m": 2.0,
        },
        {
            "global_player_id": 2,
            "team_id": "team_a",
            "distance_m": 30.0,
            "max_speed_mps": 4.0,
            "walk_distance_m": 12.0,
            "jog_distance_m": 12.0,
            "run_distance_m": 6.0,
            "sprint_distance_m": 0.0,
        },
    ]
    analytics = compute_game_analytics(
        ball_timeline=ball,
        field_map_timeline=field_map,
        team_map={1: "team_a", 2: "team_a"},
        fps=30.0,
        min_possession_frames=3,
        max_pass_gap_frames=45,
    )

    result = export_analytics_visuals(
        tmp_path,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
        field_map_timeline=field_map,
        player_metrics=player_metrics,
        game_analytics=analytics,
        ball_timeline=ball,
    )

    manifest_path = Path(result["manifest_path"])
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_scope = {
        "audience": "operator_debug",
        "contains_raw_projection_values": True,
        "customer_publishable": False,
    }
    assert manifest["artifact_scope"] == expected_scope
    assert result["artifact_scope"] == expected_scope
    files = manifest["files"]
    for key in (
        "all_players_heatmap_png",
        "team_a_heatmap_png",
        "distance_leaderboard_png",
        "max_speed_leaderboard_png",
        "speed_zone_split_png",
        "possession_summary_png",
        "pass_map_png",
        "passing_network_png",
        "pass_events_csv",
        "touch_events_csv",
    ):
        assert Path(files[key]).exists(), key
    assert manifest["summary"]["trusted_position_count"] == 16
    assert manifest["summary"]["visual_summaries"]["pass_map"]["drawable_pass_count"] == 1


def test_player_heatmaps_exclude_non_team_roles(tmp_path: Path) -> None:
    timeline = _field_map_timeline()
    # Add a referee and a goalkeeper who out-run everyone.
    for frame in timeline["frames"]:
        frame["players"].append(
            {"global_player_id": 9, "team_id": "non_player", "x_m": 20.0, "y_m": 5.0, "trust_state": "fused_agree"}
        )
        frame["players"].append(
            {"global_player_id": 8, "team_id": "goalkeeper", "x_m": 2.0, "y_m": 14.0, "trust_state": "fused_agree"}
        )
    player_metrics = [
        {"global_player_id": 1, "team_id": "team_a", "distance_m": 100.0},
        {"global_player_id": 2, "team_id": "team_a", "distance_m": 90.0},
        {"global_player_id": 9, "team_id": "non_player", "distance_m": 500.0},
        {"global_player_id": 8, "team_id": "goalkeeper", "distance_m": 400.0},
    ]
    result = export_analytics_visuals(
        output_dir=tmp_path,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
        field_map_timeline=timeline,
        player_metrics=player_metrics,
        game_analytics=None,
        ball_timeline=None,
    )
    player_files = [name for name in result["files"] if name.startswith("player_")]
    assert "player_1_heatmap_png" in player_files
    assert "player_2_heatmap_png" in player_files
    assert "player_9_heatmap_png" not in player_files
    assert "player_8_heatmap_png" not in player_files
    # Stale heatmaps from a previous export are removed on regeneration.
    stale = tmp_path / "analytics_visuals" / "player_99_heatmap.png"
    stale.write_bytes(b"stale")
    export_analytics_visuals(
        output_dir=tmp_path,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
        field_map_timeline=timeline,
        player_metrics=player_metrics,
        game_analytics=None,
        ball_timeline=None,
    )
    assert not stale.exists()


def test_leaderboards_exclude_untrusted_identities(tmp_path: Path) -> None:
    timeline = _field_map_timeline()
    player_metrics = [
        {
            "global_player_id": 1,
            "team_id": "team_a",
            "distance_m": 100.0,
            "duration_s": 60.0,
            "distance_per_min_m": 100.0,
            "sustained_top_speed_mps": 6.5,
            "max_speed_mps": 9.0,
        },
        {
            "global_player_id": 2,
            "team_id": "team_b",
            "distance_m": 90.0,
            "duration_s": 45.0,
            "distance_per_min_m": 120.0,
            "sustained_top_speed_mps": 5.5,
            "max_speed_mps": 8.0,
        },
        # Referee: biggest raw numbers, must never chart.
        {
            "global_player_id": 9,
            "team_id": "non_player",
            "distance_m": 500.0,
            "duration_s": 90.0,
            "distance_per_min_m": 333.0,
            "sustained_top_speed_mps": 9.0,
            "max_speed_mps": 11.0,
        },
        # Unassigned identity (low team margin).
        {
            "global_player_id": 4,
            "team_id": None,
            "distance_m": 300.0,
            "duration_s": 80.0,
            "distance_per_min_m": 225.0,
            "sustained_top_speed_mps": 8.0,
            "max_speed_mps": 11.0,
        },
        # Goalkeeper: real person, but not a player-leaderboard row.
        {
            "global_player_id": 8,
            "team_id": "goalkeeper",
            "distance_m": 400.0,
            "duration_s": 88.0,
            "distance_per_min_m": 272.0,
            "sustained_top_speed_mps": 7.5,
            "max_speed_mps": 11.0,
        },
        # Team player observed too briefly for a trustworthy rate.
        {
            "global_player_id": 5,
            "team_id": "team_a",
            "distance_m": 22.0,
            "duration_s": 9.0,
            "distance_per_min_m": 146.0,
            "sustained_top_speed_mps": 4.0,
            "max_speed_mps": 9.0,
        },
    ]

    result = export_analytics_visuals(
        output_dir=tmp_path,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
        field_map_timeline=timeline,
        player_metrics=player_metrics,
        game_analytics=None,
        ball_timeline=None,
    )

    summary = result["summary"]
    distance_gids = [row["global_player_id"] for row in summary["distance_leaderboard"]]
    speed_gids = [row["global_player_id"] for row in summary["max_speed_leaderboard"]]
    rate_gids = [row["global_player_id"] for row in summary["work_rate_leaderboard"]]

    # Short-coverage player 5 (9s observed) is excluded from every board.
    assert distance_gids == [1, 2]
    assert set(speed_gids) == {1, 2}
    # Speed board ranks by sustained top speed, not the jittery raw max.
    assert speed_gids[0] == 1
    assert summary["max_speed_leaderboard"][0]["sustained_top_speed_mps"] == 6.5
    assert rate_gids == [2, 1]
    assert summary["trusted_player_count"] == 3
    assert summary["charted_player_count"] == 2
    assert summary["excluded_identity_counts"] == {
        "goalkeeper": 1,
        "non_player": 1,
        "unassigned": 1,
    }
    assert Path(result["files"]["work_rate_leaderboard_png"]).exists()


def test_leaderboard_coverage_gates_scale_with_match_duration(tmp_path: Path) -> None:
    timeline = _field_map_timeline()
    player_metrics = [
        {
            "global_player_id": 1,
            "team_id": "team_a",
            "distance_m": 100.0,
            "observed_time_s": 58.0,
            "duration_s": 60.0,
            "distance_per_min_m": 100.0,
            "sustained_top_speed_mps": 6.5,
            "top_speed_capped": False,
            "max_speed_mps": 9.0,
        },
        {
            # 50% coverage: enough for the speed board (40% gate) but not for
            # distance (70%) or work rate (60%).
            "global_player_id": 2,
            "team_id": "team_b",
            "distance_m": 90.0,
            "observed_time_s": 30.0,
            "duration_s": 40.0,
            "distance_per_min_m": 120.0,
            "sustained_top_speed_mps": 5.5,
            "top_speed_capped": False,
            "max_speed_mps": 8.0,
        },
        {
            # Full coverage but the sustained value hit the report cap: the
            # capped number must never chart as a performance.
            "global_player_id": 3,
            "team_id": "team_a",
            "distance_m": 95.0,
            "observed_time_s": 55.0,
            "duration_s": 60.0,
            "distance_per_min_m": 98.0,
            "sustained_top_speed_mps": 9.5,
            "top_speed_capped": True,
            "max_speed_mps": 11.0,
        },
        {
            # 31s observed in a long match would pass the legacy 30s gate but
            # fails every coverage gate.
            "global_player_id": 5,
            "team_id": "team_a",
            "distance_m": 60.0,
            "observed_time_s": 20.0,
            "duration_s": 22.0,
            "distance_per_min_m": 163.0,
            "sustained_top_speed_mps": 4.0,
            "top_speed_capped": False,
            "max_speed_mps": 9.0,
        },
    ]

    result = export_analytics_visuals(
        output_dir=tmp_path,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
        field_map_timeline=timeline,
        player_metrics=player_metrics,
        game_analytics=None,
        ball_timeline=None,
        analyzed_duration_s=60.0,
    )

    summary = result["summary"]
    distance_gids = [row["global_player_id"] for row in summary["distance_leaderboard"]]
    speed_gids = [row["global_player_id"] for row in summary["max_speed_leaderboard"]]
    rate_gids = [row["global_player_id"] for row in summary["work_rate_leaderboard"]]

    assert distance_gids == [1, 3]
    assert speed_gids == [1, 2]  # capped player 3 withheld, 50%-coverage 2 allowed
    assert rate_gids == [1, 3]
    assert summary["coverage_gates"]["analyzed_duration_s"] == 60.0
    assert summary["coverage_gates"]["gates_pct"]["distance"] == 70.0
    assert summary["coverage_gates"]["fallback_min_observed_s"] is None


def test_practice_core_players_get_charts_and_a_heatmap_each(tmp_path: Path) -> None:
    timeline = _field_map_timeline()
    for frame in timeline["frames"]:
        for player in frame["players"]:
            player["team_id"] = None
        frame["players"].append({"global_player_id": 7, "team_id": None, "x_m": 30.0, "y_m": 2.0})

    def practice_row(gid: int, distance: float, core: bool, reason: str | None = None) -> dict:
        return {
            "global_player_id": gid,
            "team_id": None,
            "team_assignment_source": "practice_session",
            "is_core_player": core,
            "practice_filtered_reason": reason,
            "distance_m": distance,
            "duration_s": 60.0,
            "distance_per_min_m": distance,
            "sustained_top_speed_mps": 3.0,
        }

    player_metrics = [
        practice_row(1, 100.0, True),
        practice_row(2, 90.0, True),
        practice_row(7, 300.0, False, "stationary_not_playing"),  # a spectator walking the sideline
    ]
    result = export_analytics_visuals(
        output_dir=tmp_path,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
        field_map_timeline=timeline,
        player_metrics=player_metrics,
        game_analytics=None,
        ball_timeline=None,
    )
    summary = json.loads((tmp_path / "analytics_visuals" / "analytics_visuals_manifest.json").read_text())["summary"]
    assert [row["global_player_id"] for row in summary["distance_leaderboard"]] == [1, 2]
    assert summary["trusted_player_count"] == 2
    assert summary["excluded_identity_counts"] == {"stationary_not_playing": 1}
    assert {"player_1_heatmap_png", "player_2_heatmap_png"} <= set(result["files"])
    assert "player_7_heatmap_png" not in result["files"]


def test_every_team_player_gets_a_heatmap(tmp_path: Path) -> None:
    timeline = _field_map_timeline()
    player_metrics = [{"global_player_id": gid, "team_id": "team_a", "distance_m": 100.0 - gid} for gid in range(1, 10)]
    result = export_analytics_visuals(
        output_dir=tmp_path,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
        field_map_timeline=timeline,
        player_metrics=player_metrics,
        game_analytics=None,
        ball_timeline=None,
    )
    assert {f"player_{gid}_heatmap_png" for gid in range(1, 10)} <= set(result["files"])
