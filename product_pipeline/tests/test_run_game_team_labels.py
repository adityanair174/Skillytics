from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline.run_game import _apply_team_labels_to_field_map_timeline, _apply_team_labels_to_tracks
from product_pipeline.team_detection import GOALKEEPER, NON_PLAYER, TEAM_A, TEAM_B, UNASSIGNED


def test_keeper_schedule_does_not_override_explicit_team_or_non_player_labels() -> None:
    player_reports = {
        7: {"team_id": TEAM_B, "assignment_source": "seed"},
        11: {"team_id": GOALKEEPER, "assignment_source": "gk_zone_inferred"},
        13: {"team_id": NON_PLAYER, "assignment_source": "non_player_seed"},
        14: {"team_id": TEAM_A, "assignment_source": "seed"},
    }
    keeper_intervals = {
        7: [(0, 10)],
        11: [(0, 10)],
        13: [(0, 10)],
        14: [(0, 10)],
    }
    tracks = [
        {"global_player_id": 7, "class_name": "person"},
        {"global_player_id": 11, "class_name": "person"},
        {"global_player_id": 13, "class_name": "person"},
        {"global_player_id": 14, "class_name": "person"},
    ]

    _apply_team_labels_to_tracks(tracks, player_reports, keeper_intervals, aligned_frame=5)

    labels = {int(track["global_player_id"]): track["team_id"] for track in tracks}
    assert labels == {7: TEAM_B, 11: GOALKEEPER, 13: NON_PLAYER, 14: TEAM_A}


def test_keeper_identity_renders_unassigned_outside_scheduled_interval() -> None:
    player_reports = {11: {"team_id": GOALKEEPER, "assignment_source": "gk_zone_inferred"}}
    tracks = [{"global_player_id": 11, "class_name": "person"}]

    _apply_team_labels_to_tracks(tracks, player_reports, {11: [(0, 10)]}, aligned_frame=15)

    assert tracks[0]["team_id"] == UNASSIGNED


def test_field_map_uses_same_frame_level_keeper_label_rules() -> None:
    player_reports = {
        7: {"team_id": TEAM_B, "assignment_source": "seed"},
        11: {"team_id": GOALKEEPER, "assignment_source": "gk_zone_inferred"},
    }
    timeline = {
        "frames": [
            {
                "aligned_frame_index": 5,
                "players": [
                    {"global_player_id": 7, "x_m": 1.0, "y_m": 10.0},
                    {"global_player_id": 11, "x_m": 1.5, "y_m": 14.0},
                ],
            },
            {
                "aligned_frame_index": 15,
                "players": [
                    {"global_player_id": 7, "x_m": 18.0, "y_m": 10.0},
                    {"global_player_id": 11, "x_m": 18.0, "y_m": 14.0},
                ],
            },
        ]
    }

    _apply_team_labels_to_field_map_timeline(timeline, player_reports, {7: [(0, 10)], 11: [(0, 10)]})

    first = {int(player["global_player_id"]): player["team_id"] for player in timeline["frames"][0]["players"]}
    second = {int(player["global_player_id"]): player["team_id"] for player in timeline["frames"][1]["players"]}
    assert first == {7: TEAM_B, 11: GOALKEEPER}
    assert second == {7: TEAM_B, 11: UNASSIGNED}
