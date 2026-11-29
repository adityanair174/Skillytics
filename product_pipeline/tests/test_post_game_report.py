from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline.post_game_report import (
    GATE_POLICY_VERSION,
    INSIGHT_POLICY_VERSION,
    REPORT_VERSION,
    SCHEMA_VERSION,
    build_post_game_report,
    main,
)


def _game4_like_manifest() -> dict:
    return {
        "created_at_utc": "2026-07-05T13:57:21+00:00",
        "alignment": {"aligned_frames": 2700},
        "field": {"length_m": 37.25, "width_m": 27.75},
        "settings": {"max_speed_mps": 11.0, "identity": {"fps": 30.0}},
        "runtime": {"args": {"output_dir": "output/game4_prokick_90s_production_v3"}},
        "distance_quality": {
            "calibration_gate_passed": True,
            "calibration_accuracy_validation": {"validated": True},
            "distance_clamp_events_total": 63,
            "quality_warnings": ["limited_length_coverage"],
        },
        "projection_support": {
            "exact_pct": 56.94,
            "degraded_pct": 32.44,
            "unsupported_pct": 10.62,
            "low_support_pct": 33.66,
            "clamped_projection_pct": 15.02,
        },
        "production_readiness": {
            "passes": False,
            "mean_presence_ratio": 0.8568,
            "worst_presence_ratio": 0.2957,
            "longest_gap_frames": 1124,
            "gates": {"presence": False, "max_gap": False, "teleports": True},
        },
        "bundle_quality": {"warnings": ["low_trusted_render_fraction", "implausible_pass_candidates_rejected"]},
    }


def _game4_like_players() -> dict:
    return {
        "players": [
            {
                "global_player_id": 7,
                "team_id": "team_b",
                "is_core_player": True,
                "frames_seen": 2186,
                "duration_s": 82.17,
                "distance_m": 102.41,
                "max_speed_mps": 11.0,
                "walk_distance_m": 31.3,
                "jog_distance_m": 42.6,
                "run_distance_m": 16.4,
                "sprint_distance_m": 12.1,
                "passes_attempted": 4,
                "passes_completed": 1,
                "pass_accuracy_pct": 25.0,
                "possession_time_s": 2.37,
                "touches": 8,
                "camera_support": "both",
            },
            {
                "global_player_id": 14,
                "team_id": "team_a",
                "is_core_player": True,
                "distance_m": 83.85,
                "max_speed_mps": 6.86,
                "walk_distance_m": 26.4,
                "jog_distance_m": 40.1,
                "run_distance_m": 16.4,
                "sprint_distance_m": 1.0,
                "passes_attempted": 0,
                "passes_completed": 0,
                "pass_accuracy_pct": 0.0,
                "possession_time_s": 2.6,
                "touches": 2,
            },
            {
                "global_player_id": 10,
                "team_id": "goalkeeper",
                "is_core_player": True,
                "distance_m": 120.24,
                "max_speed_mps": 11.0,
            },
            {
                "global_player_id": 13,
                "team_id": "non_player",
                "is_core_player": False,
                "distance_m": 96.59,
            },
            {
                "global_player_id": 1,
                "team_id": "team_a",
                "is_core_player": False,
                "distance_m": 1.84,
            },
        ]
    }


def _game4_like_analytics() -> dict:
    return {
        "summary": {
            "total_passes": 17,
            "successful_passes": 2,
            "unknown_team_passes": 15,
            "total_touches": 29,
            "ball_detected_frames": 2232,
            "low_confidence": True,
        },
        "quality": {
            "low_confidence": True,
            "team_stats_suppressed": False,
            "touch_events_count": 29,
            "labeled_touch_events_count": 14,
            "warnings": ["implausible_pass_candidates_rejected"],
        },
        "team_stats": {
            "team_a": {"possession_frames": 83, "possession_pct": 37.05},
            "team_b": {"possession_frames": 141, "possession_pct": 62.95},
        },
    }


def _visuals() -> dict:
    return {
        "files": {
            "all_players_heatmap_png": "analytics_visuals/all_players_heatmap.png",
            "player_7_heatmap_png": "analytics_visuals/player_7_heatmap.png",
            "player_14_heatmap_png": "analytics_visuals/player_14_heatmap.png",
        },
        "summary": {"trusted_position_count": 25628},
    }


def test_game4_like_report_filters_players_and_suppresses_fragile_claims() -> None:
    report = build_post_game_report(
        _game4_like_manifest(),
        _game4_like_players(),
        _game4_like_analytics(),
        _visuals(),
    )

    assert report["version"] == REPORT_VERSION
    assert report["schema_version"] == SCHEMA_VERSION
    assert report["gate_policy_version"] == GATE_POLICY_VERSION
    assert report["insight_policy_version"] == INSIGHT_POLICY_VERSION
    assert report["run_id"] == "game4_prokick_90s_production_v3"
    assert report["report_scope"]["audience"] == "operator_preview"
    assert report["report_scope"]["sharing_allowed"] is False
    assert report["match"]["match_id"] == "game4_prokick_90s_production_v3"
    assert report["match"]["analyzed_duration_s"] == 90.0
    assert report["data_quality"]["status"] == "directional"
    assert report["player_filter"]["confirmed_player_count"] == 2
    assert [player["global_player_id"] for player in report["players"]] == [7, 14]

    eligibility = report["metric_eligibility"]
    assert eligibility["movement_heatmap"]["status"] == "directional"
    assert eligibility["distance"]["status"] == "directional"
    assert eligibility["sustained_speed"]["status"] == "withheld"
    assert "speed_cap_saturation" in eligibility["sustained_speed"]["reason_codes"]
    assert "sustained_speed_unavailable" in eligibility["sustained_speed"]["reason_codes"]
    assert eligibility["possession"]["status"] == "withheld"
    assert "possession_coverage_insufficient" in eligibility["possession"]["reason_codes"]
    assert eligibility["passing"]["status"] == "withheld"
    assert "unknown_team_passes" in eligibility["passing"]["reason_codes"]

    player_14 = report["players"][1]
    assert player_14["metrics"]["passing"]["attempts"] is None
    assert player_14["metrics"]["passing"]["accuracy_pct"] is None
    assert {card["type"] for card in report["insight_cards"]} == {"movement"}
    assert report["insight_cards"][0]["status"] == "directional"
    assert report["insight_cards"][0]["confidence"] == {
        "status": "directional",
        "score": 0.65,
    }
    assert report["insight_cards"][0]["action"].startswith("Review")


def test_publishable_ball_metrics_keep_zero_attempt_accuracy_unavailable() -> None:
    manifest = {
        "alignment": {"aligned_frames": 1800},
        "settings": {"max_speed_mps": 11.0, "identity": {"fps": 30.0}},
        "distance_quality": {
            "calibration_gate_passed": True,
            "calibration_accuracy_validation": {"validated": True},
            "distance_clamp_events_total": 0,
        },
        "projection_support": {"exact_pct": 94.0},
        "production_readiness": {
            "passes": True,
            "gates": {"presence": True, "max_gap": True, "teleports": True},
        },
    }
    players = [
        {
            "global_player_id": 1,
            "display_name": "Asha",
            "team_id": "team_a",
            "is_core_player": True,
            "observed_time_s": 55.0,
            "distance_m": 900.0,
            "distance_per_min_m": 982.0,
            "walk_distance_m": 200.0,
            "jog_distance_m": 400.0,
            "run_distance_m": 250.0,
            "sprint_distance_m": 50.0,
            "passes_attempted": 4,
            "passes_completed": 3,
            "pass_accuracy_pct": 75.0,
            "touches": 9,
            "possession_time_s": 18.0,
        },
        {
            "global_player_id": 2,
            "display_name": "Bea",
            "team_id": "team_b",
            "is_core_player": True,
            "observed_time_s": 52.0,
            "distance_m": 850.0,
            "distance_per_min_m": 981.0,
            "walk_distance_m": 220.0,
            "jog_distance_m": 380.0,
            "run_distance_m": 220.0,
            "sprint_distance_m": 30.0,
            "passes_attempted": 0,
            "passes_completed": 0,
            "pass_accuracy_pct": 0.0,
            "touches": 5,
            "possession_time_s": 12.0,
        },
    ]
    analytics = {
        "summary": {
            "total_passes": 4,
            "unknown_team_passes": 0,
            "total_touches": 14,
            "ball_detected_frames": 1200,
            "low_confidence": False,
        },
        "quality": {
            "low_confidence": False,
            "team_stats_suppressed": False,
            "touch_events_count": 14,
            "labeled_touch_events_count": 14,
            # A touch model whose every stat passed its labelled-minutes check.
            "touch_model": {
                "detector": "classifier",
                "model": "touch_classifier.v1",
                "possession_share_validated": True,
                "touches_validated": True,
                "passing_validated": True,
            },
        },
        "team_stats": {
            "team_a": {"possession_frames": 550, "possession_pct": 55.0},
            "team_b": {"possession_frames": 450, "possession_pct": 45.0},
        },
    }

    report = build_post_game_report(manifest, players, analytics, _visuals())

    assert report["metric_eligibility"]["distance"]["status"] == "available"
    # Possession is checked to within 10 points per labelled window: an estimate at best.
    assert report["metric_eligibility"]["possession"]["status"] == "directional"
    assert report["metric_eligibility"]["possession"]["reason_codes"] == ["possession_share_estimate"]
    assert report["team_possession"]["teams"] == {
        "team_a": {"possession_pct": 55.0},
        "team_b": {"possession_pct": 45.0},
    }
    assert report["metric_eligibility"]["passing"]["status"] == "available"
    assert report["metric_eligibility"]["sustained_speed"]["status"] == "withheld"
    assert report["players"][0]["metrics"]["passing"]["accuracy_pct"] == 75.0
    assert report["players"][1]["metrics"]["passing"]["attempts"] == 0
    assert report["players"][1]["metrics"]["passing"]["accuracy_pct"] is None
    assert {card["type"] for card in report["insight_cards"]} == {
        "movement",
        "possession",
        "passing",
    }


def _ball_manifest() -> dict:
    return {
        "alignment": {"aligned_frames": 1800},
        "settings": {"identity": {"fps": 30.0}},
        "distance_quality": {"calibration_gate_passed": True, "calibration_accuracy_validation": {"validated": True}},
        "projection_support": {"exact_pct": 94.0},
        "production_readiness": {"passes": True},
    }


def _ball_analytics(touch_model: dict | None, warnings: list[str]) -> dict:
    quality = {
        "low_confidence": bool(warnings),
        "warnings": warnings,
        "team_stats_suppressed": False,
        "touch_events_count": 14,
        "labeled_touch_events_count": 14,
    }
    if touch_model is not None:
        quality["touch_model"] = touch_model
    return {
        "summary": {"total_passes": 4, "unknown_team_passes": 0, "total_touches": 14, "ball_detected_frames": 1200},
        "quality": quality,
        "team_stats": {
            "team_a": {"possession_frames": 550, "possession_pct": 55.0},
            "team_b": {"possession_frames": 450, "possession_pct": 45.0},
        },
    }


def test_ball_stats_in_a_match_need_a_touch_model_checked_against_labels() -> None:
    players = _metric_players()
    # The proximity rule, or a run from before touch models: nothing ball-derived is shown.
    for touch_model in (None, {"detector": "proximity"}):
        report = build_post_game_report(_ball_manifest(), players, _ball_analytics(touch_model, []), _visuals())
        for name in ("touches", "possession", "passing"):
            assert report["metric_eligibility"][name]["status"] == "withheld", (touch_model, name)
            assert report["metric_eligibility"][name]["reason_codes"] == ["ball_events_unvalidated"]
        assert report["team_possession"]["teams"] is None

    # The classifier, checked for possession only: possession is a directional estimate, the rest stays withheld.
    # Rejected pass candidates alone do not hold possession back; they still hold passing back.
    classifier = {"detector": "classifier", "model": "touch_classifier.v1", "possession_share_validated": True}
    analytics = _ball_analytics(classifier, ["implausible_pass_candidates_rejected"])
    report = build_post_game_report(_ball_manifest(), players, analytics, _visuals())
    eligibility = report["metric_eligibility"]
    assert eligibility["possession"]["status"] == "directional"
    assert eligibility["touches"]["reason_codes"] == ["analytics_low_confidence", "ball_events_unvalidated"]
    assert eligibility["passing"]["reason_codes"] == ["analytics_low_confidence", "ball_events_unvalidated"]
    assert report["team_possession"] == {
        "status": "directional",
        "reason_codes": ["possession_share_estimate"],
        "teams": {"team_a": {"possession_pct": 55.0}, "team_b": {"possession_pct": 45.0}},
        "edge": {"call": "even", "even_band_pct": 5.0, "segments": []},  # 55/45 is within 5 points of 50/50
        "touch_model": "touch_classifier.v1",
    }
    card = next(card for card in report["insight_cards"] if card["type"] == "possession")
    assert card["status"] == "directional" and "about 55%" in card["summary"]
    # A player's own time on the ball needs the right player, as touches do.
    assert {player["metrics"]["possession_time"]["status"] for player in report["players"]} == {"withheld"}

    # Any other warning (here team labels) still withholds possession.
    analytics = _ball_analytics(classifier, ["implausible_pass_candidates_rejected", "team_possession_collapsed"])
    report = build_post_game_report(_ball_manifest(), players, analytics, _visuals())
    assert report["metric_eligibility"]["possession"]["reason_codes"] == ["analytics_low_confidence"]


def test_only_who_had_more_of_the_ball_when_only_that_is_validated() -> None:
    edge_only = {
        "detector": "classifier",
        "model": "touch_classifier.v1",
        "possession_share_validated": False,
        "possession_edge_validated": True,
        "possession_edge_even_band_pct": 5.0,
    }
    analytics = _ball_analytics(edge_only, [])
    analytics["team_stats"]["team_a"]["possession_pct"] = 62.0
    analytics["team_stats"]["team_b"]["possession_pct"] = 38.0
    report = build_post_game_report(_ball_manifest(), _metric_players(), analytics, _visuals())
    assert report["metric_eligibility"]["possession"] == {
        "status": "directional",
        "reason_codes": ["possession_edge_only"],
        "explanation": report["metric_eligibility"]["possession"]["explanation"],
    }
    # The call, and no percentage anywhere.
    assert report["team_possession"]["edge"] == {"call": "team_a", "even_band_pct": 5.0, "segments": []}
    assert report["team_possession"]["teams"] is None
    card = next(card for card in report["insight_cards"] if card["type"] == "possession")
    assert card["summary"] == "team_a had more of the ball." and card["evidence"] == {"call": "team_a"}
    assert "%" not in json.dumps(card)

    analytics["team_stats"]["team_a"]["possession_pct"] = 53.0
    analytics["team_stats"]["team_b"]["possession_pct"] = 47.0
    report = build_post_game_report(_ball_manifest(), _metric_players(), analytics, _visuals())
    assert report["team_possession"]["edge"]["call"] == "even"
    assert (
        next(c for c in report["insight_cards"] if c["type"] == "possession")["summary"] == "Possession was about even."
    )


def test_who_had_the_ball_five_minutes_at_a_time_and_tackles_held_back() -> None:
    edge_only = {"detector": "classifier", "possession_edge_validated": True, "possession_edge_even_band_pct": 5.0}
    analytics = _ball_analytics(edge_only, [])
    analytics["possession_segments"] = [
        {"start_s": 0.0, "end_s": 300.0, "frames": 9000, "team_a_frames": 4000, "team_b_frames": 2000},
        {"start_s": 300.0, "end_s": 600.0, "frames": 9000, "team_a_frames": 2600, "team_b_frames": 2400},
        {"start_s": 600.0, "end_s": 900.0, "frames": 9000, "team_a_frames": 600, "team_b_frames": 3400},
        # half-time: the ball held for under a fifth of the stretch, so no call
        {"start_s": 900.0, "end_s": 1200.0, "frames": 9000, "team_a_frames": 900, "team_b_frames": 700},
    ]
    players = [dict(row, tackles_won=3, tackles_lost=1) for row in _metric_players()]
    report = build_post_game_report(_ball_manifest(), players, analytics, _visuals())
    segments = report["team_possession"]["edge"]["segments"]
    assert [s["call"] for s in segments] == ["team_a", "even", "team_b", None]
    assert [(s["start_s"], s["end_s"]) for s in segments][0] == (0.0, 300.0)
    # Tackles have their own gate: withheld until the touch model passes a tackles check, values null.
    assert report["metric_eligibility"]["tackles"]["reason_codes"] == ["ball_events_unvalidated"]
    tackles = report["players"][0]["metrics"]["tackles"]
    assert tackles == {"status": "withheld", "reason_codes": ["ball_events_unvalidated"], "won": None, "lost": None}
    validated = dict(edge_only, tackles_validated=True)
    report = build_post_game_report(_ball_manifest(), players, _ball_analytics(validated, []), _visuals())
    assert report["players"][0]["metrics"]["tackles"]["won"] == 3


def _team_ball_analytics(touch_model: dict) -> dict:
    analytics = _ball_analytics(touch_model, [])
    analytics["team_ball_stats"] = {
        "team_a": {"touches": 181, "passes": 92, "passes_completed": 55, "passes_intercepted": 30, "tackles_won": 9},
        "team_b": {"touches": 140, "passes": 70, "passes_completed": 38, "passes_intercepted": 25, "tackles_won": 12},
    }
    return analytics


def _cameras(left_removed: int, right_removed: int) -> dict:
    return {
        "post_filter": {
            "cameras": {
                "left": {"input_detected_frames": 1000, "removed_static_object_frames": left_removed},
                "right": {"input_detected_frames": 1000, "removed_static_object_frames": right_removed},
            }
        }
    }


def test_each_teams_ball_totals_wait_for_their_own_check() -> None:
    classifier = {"detector": "classifier", "model": "touch_classifier.v1", "possession_edge_validated": True}
    manifest = dict(_ball_manifest(), ball_tracking=_cameras(10, 12))
    report = build_post_game_report(manifest, _metric_players(), _team_ball_analytics(classifier), _visuals())
    block = report["team_ball_stats"]
    for stat in ("touches", "passing", "tackles"):
        assert report["metric_eligibility"][f"team_{stat}"]["reason_codes"] == ["ball_events_unvalidated"]
        assert block[stat]["status"] == "withheld" and block[stat]["teams"] is None
    assert block["checks"] == {
        "ball_coverage_pct": 66.7,
        "ball_coverage_min_pct": 60.0,
        "still_object_share_pct": {"left": 1.0, "right": 1.2},
        "still_object_share_max_pct": 25.0,
        "stuck_spot_share_pct": {},
        "stuck_spot_share_max_pct": 25.0,
        "stuck_spot_min_s": 120.0,
    }

    # Checked against labels: each team's totals are an estimate; a player's own numbers stay held back.
    validated = dict(classifier, team_touches_validated=True, team_passing_validated=True)
    report = build_post_game_report(manifest, _metric_players(), _team_ball_analytics(validated), _visuals())
    block = report["team_ball_stats"]
    assert report["metric_eligibility"]["team_touches"]["status"] == "directional"
    assert report["metric_eligibility"]["team_touches"]["reason_codes"] == ["team_ball_estimate"]
    assert block["touches"]["teams"] == {"team_a": 181, "team_b": 140}
    assert block["passing"]["teams"]["team_a"] == {"attempts": 92, "completed": 55, "completion_pct": 59.8}
    assert block["tackles"]["status"] == "withheld" and block["tackles"]["teams"] is None
    assert report["metric_eligibility"]["touches"]["status"] == "withheld"
    assert {p["metrics"]["touches"]["status"] for p in report["players"]} == {"withheld"}


def test_a_stuck_camera_or_a_lost_ball_holds_each_teams_totals_back() -> None:
    validated = {
        "detector": "classifier",
        "team_touches_validated": True,
        "team_passing_validated": True,
        "team_tackles_validated": True,
    }
    # QF-2's right camera: 76% of its detections on a spare ball behind the goal line.
    stuck = dict(_ball_manifest(), ball_tracking=_cameras(6, 756))
    report = build_post_game_report(stuck, _metric_players(), _team_ball_analytics(validated), _visuals())
    for stat in ("touches", "passing", "tackles"):
        assert report["metric_eligibility"][f"team_{stat}"]["reason_codes"] == ["camera_stuck_on_still_object"]
        assert report["team_ball_stats"][stat]["teams"] is None
    assert report["team_ball_stats"]["checks"]["still_object_share_pct"]["right"] == 75.6

    # Stuck for under half the match: the still-object filter removes nothing, but the tracker sat at one spot for a
    # third of the right camera's frames (QF-2's spliced research run: 28%).
    partly = dict(_ball_manifest(), ball_tracking=_cameras(6, 7))
    for camera, at_spot in (("left", 500), ("right", 6000)):
        stats = partly["ball_tracking"]["post_filter"]["cameras"][camera]
        stats.update(track_frames=18000, top_spot={"center_px": [271.1, 617.7], "frames": at_spot, "radius_px": 16.0})
    report = build_post_game_report(partly, _metric_players(), _team_ball_analytics(validated), _visuals())
    assert report["metric_eligibility"]["team_touches"]["reason_codes"] == ["camera_stuck_on_still_object"]
    assert report["team_ball_stats"]["checks"]["stuck_spot_share_pct"] == {"left": 2.8, "right": 33.3}
    # In a short clip a resting ball is a large share: a spot must also hold for two minutes.
    for stats in partly["ball_tracking"]["post_filter"]["cameras"].values():
        stats.update(track_frames=2700, top_spot={"center_px": [1494.7, 1055.3], "frames": 900, "radius_px": 16.0})
    report = build_post_game_report(partly, _metric_players(), _team_ball_analytics(validated), _visuals())
    assert "camera_stuck_on_still_object" not in report["metric_eligibility"]["team_touches"]["reason_codes"]

    # The ball found for half the match: too little to count each team's touches fairly.
    lost = dict(_ball_manifest(), ball_tracking=_cameras(6, 7))
    analytics = _team_ball_analytics(validated)
    analytics["summary"]["ball_detected_frames"] = 900
    report = build_post_game_report(lost, _metric_players(), analytics, _visuals())
    assert report["metric_eligibility"]["team_touches"]["reason_codes"] == ["ball_coverage_insufficient"]

    # A run from before team totals: nothing to show.
    old = _ball_analytics(validated, [])
    report = build_post_game_report(lost, _metric_players(), old, _visuals())
    assert "team_stats_unavailable" in report["metric_eligibility"]["team_touches"]["reason_codes"]
    assert report["team_ball_stats"]["touches"]["teams"] is None


def test_optional_analytics_and_visuals_are_safely_suppressed() -> None:
    manifest = {
        "alignment": {"aligned_frames": 300},
        "settings": {"identity": {"fps": 30.0}},
        "distance_quality": {
            "calibration_gate_passed": True,
            "calibration_accuracy_validation": {"validated": True},
        },
        "production_readiness": {"passes": True},
    }
    players = {
        "1": {
            "global_player_id": 1,
            "team_id": "team_a",
            "is_core_player": True,
            "distance_m": 50.0,
            "passes_attempted": None,
            "pass_accuracy_pct": 0.0,
        }
    }

    report = build_post_game_report(manifest, players)

    assert report["match"]["analyzed_duration_s"] == 10.0
    assert report["metric_eligibility"]["movement_heatmap"]["status"] == "withheld"
    assert report["metric_eligibility"]["touches"]["reason_codes"] == ["analytics_unavailable"]
    assert report["metric_eligibility"]["possession"]["reason_codes"] == ["analytics_unavailable"]
    assert report["metric_eligibility"]["passing"]["reason_codes"] == ["analytics_unavailable"]
    assert report["players"][0]["metrics"]["passing"]["attempts"] is None
    assert report["players"][0]["metrics"]["passing"]["accuracy_pct"] is None
    assert report["insight_cards"] == []


def test_cli_reads_available_artifacts_and_writes_report(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    visual_dir = run_dir / "analytics_visuals"
    visual_dir.mkdir(parents=True)
    (run_dir / "run_manifest.json").write_text(json.dumps(_game4_like_manifest()), encoding="utf-8")
    (run_dir / "player_metrics.json").write_text(json.dumps(_game4_like_players()["players"]), encoding="utf-8")
    (run_dir / "game_analytics.json").write_text(json.dumps(_game4_like_analytics()), encoding="utf-8")
    (visual_dir / "analytics_visuals_manifest.json").write_text(json.dumps(_visuals()), encoding="utf-8")
    out_path = tmp_path / "consumer" / "post_game_report.json"

    assert main(["--run-dir", str(run_dir), "--out", str(out_path)]) == 0

    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["version"] == REPORT_VERSION
    assert report["player_filter"]["confirmed_player_count"] == 2
    assert report["metric_eligibility"]["passing"]["status"] == "withheld"


def _players_with_sustained_metrics(capped: bool = False) -> dict:
    payload = _game4_like_players()
    for row in payload["players"]:
        if str(row.get("team_id")) in {"team_a", "team_b"}:
            row["sustained_top_speed_mps"] = 4.4 if not capped else 9.5
            row["sustained_top_speed_raw_mps"] = 4.4 if not capped else 12.1
            row["top_speed_capped"] = capped
            row["observed_time_s"] = 72.9
    return payload


def _tag_rows(manifest: dict, players: dict | list, only: set[int] | None = None) -> dict:
    """Name rows after their players' own tags, as `run_game --identity-seeds` records them in the manifest
    (identity.identity_seeds.player_global_ids). Every row with an id unless `only` picks some."""
    rows = players["players"] if isinstance(players, dict) else players
    ids = sorted(int(row["global_player_id"]) for row in rows if row.get("global_player_id") is not None)
    tagged = {f"tagger_{gid}": gid for gid in ids if only is None or gid in only}
    manifest.setdefault("identity", {})["identity_seeds"] = {"player_global_ids": tagged}
    return manifest


def test_sustained_speed_goes_directional_with_robust_metric() -> None:
    players = _players_with_sustained_metrics()
    report = build_post_game_report(
        _tag_rows(_game4_like_manifest(), players),
        players,
        _game4_like_analytics(),
        _visuals(),
    )

    eligibility = report["metric_eligibility"]["sustained_speed"]
    # Raw peaks still saturate the 11.0 clamp, but the sustained statistic is
    # built from observed-only windows, so the metric is directional now.
    assert eligibility["status"] == "directional"
    assert "speed_cap_saturation" not in eligibility["reason_codes"]
    assert "distance_speed_clamps_present" in eligibility["reason_codes"]

    player_7 = report["players"][0]
    speed = player_7["metrics"]["sustained_top_speed"]
    assert speed["status"] == "directional"
    assert speed["value"] == 4.4
    assert player_7["coverage"]["observed_time_s"] == 72.9


def test_sustained_speed_capped_players_still_suppress() -> None:
    report = build_post_game_report(
        _game4_like_manifest(),
        _players_with_sustained_metrics(capped=True),
        _game4_like_analytics(),
        _visuals(),
    )

    eligibility = report["metric_eligibility"]["sustained_speed"]
    assert eligibility["status"] == "withheld"
    assert "speed_cap_saturation" in eligibility["reason_codes"]


def test_partial_speed_cap_withholds_only_the_capped_player() -> None:
    payload = _game4_like_players()
    for row in payload["players"]:
        if str(row.get("team_id")) in {"team_a", "team_b"}:
            row["sustained_top_speed_mps"] = 4.4
            row["sustained_top_speed_raw_mps"] = 4.4
            row["sustained_speed_valid_window_s"] = 12.0
            row["top_speed_capped"] = False
            row["observed_time_s"] = 72.9
    payload["players"][0]["sustained_top_speed_mps"] = 9.5
    payload["players"][0]["sustained_top_speed_raw_mps"] = 12.1
    payload["players"][0]["top_speed_capped"] = True

    report = build_post_game_report(
        _tag_rows(_game4_like_manifest(), payload), payload, _game4_like_analytics(), _visuals()
    )

    # One clean player keeps the run-level metric alive.
    assert report["metric_eligibility"]["sustained_speed"]["status"] == "directional"

    capped = report["players"][0]["metrics"]["sustained_top_speed"]
    assert capped["status"] == "withheld"
    assert capped["value"] is None
    assert "player_speed_cap_hit" in capped["reason_codes"]
    # The cap event stays on record even though the value is withheld.
    assert report["players"][0]["quality"]["top_speed_capped"] is True
    assert report["data_quality"]["caps"]["top_speed_capped_players"] == 1

    clean = report["players"][1]["metrics"]["sustained_top_speed"]
    assert clean["status"] == "directional"
    assert clean["value"] == 4.4


def test_coverage_gates_withhold_low_coverage_player_metrics() -> None:
    # 60-minute match: 108000 aligned frames at 30 fps.
    manifest = {
        "alignment": {"aligned_frames": 108000},
        "settings": {"max_speed_mps": 11.0, "identity": {"fps": 30.0}},
        "distance_quality": {
            "calibration_gate_passed": True,
            "calibration_accuracy_validation": {"validated": True},
            "distance_clamp_events_total": 0,
        },
        "projection_support": {"exact_pct": 94.0},
        "production_readiness": {
            "passes": True,
            "gates": {"presence": True, "max_gap": True, "teleports": True},
        },
    }
    players = [
        {
            "global_player_id": 1,
            "team_id": "team_a",
            "is_core_player": True,
            "observed_time_s": 3060.0,  # 85% of the hour
            "distance_m": 8200.0,
            "distance_per_min_m": 161.0,
            "sustained_top_speed_mps": 7.1,
            "sustained_speed_valid_window_s": 40.0,
            "top_speed_capped": False,
            "accel_efforts_count": 9,
            "decel_efforts_count": 6,
            "walk_distance_m": 3000.0,
            "jog_distance_m": 3600.0,
            "run_distance_m": 1200.0,
            "sprint_distance_m": 400.0,
        },
        {
            # Observed for 31 seconds of a 60-minute match: must not appear
            # on any coverage-gated surface.
            "global_player_id": 2,
            "team_id": "team_b",
            "is_core_player": True,
            "observed_time_s": 31.0,
            "distance_m": 95.0,
            "distance_per_min_m": 183.0,
            "sustained_top_speed_mps": 6.0,
            "sustained_speed_valid_window_s": 8.0,
            "top_speed_capped": False,
            "accel_efforts_count": 2,
            "decel_efforts_count": 1,
            "walk_distance_m": 30.0,
            "jog_distance_m": 40.0,
            "run_distance_m": 20.0,
            "sprint_distance_m": 5.0,
        },
    ]

    report = build_post_game_report(_tag_rows(manifest, players), players, None, _visuals())

    assert report["coverage_policy"]["gates_pct"]["distance"] == 70.0

    full = report["players"][0]
    assert full["coverage"]["coverage_pct"] == 85.0
    assert full["coverage"]["coverage_basis"] == "observed_time_s"
    assert full["metrics"]["distance"]["status"] == "available"
    assert full["metrics"]["distance"]["value"] == 8200.0
    assert full["metrics"]["work_rate"]["status"] == "available"
    assert full["metrics"]["work_rate"]["value"] == 161.0
    assert full["metrics"]["sustained_top_speed"]["status"] == "available"
    assert full["metrics"]["accel_efforts"]["value"] == 9
    assert full["metrics"]["decel_efforts"]["value"] == 6

    fragment = report["players"][1]
    assert fragment["coverage"]["coverage_pct"] < 1.0
    for key in ("distance", "work_rate", "sustained_top_speed", "accel_efforts"):
        payload = fragment["metrics"][key]
        assert payload["status"] == "withheld"
        assert payload["value"] is None
        assert "coverage_below_minimum" in payload["reason_codes"]
    assert fragment["metrics"]["speed_zones"]["status"] == "withheld"
    assert fragment["metrics"]["speed_zones"]["walk_m"] is None
    assert fragment["metrics"]["movement_heatmap"]["status"] == "withheld"

    # The distance insight card must come from the full-coverage player.
    movement_cards = [card for card in report["insight_cards"] if card["type"] == "movement"]
    assert movement_cards and movement_cards[0]["evidence"]["global_player_id"] == 1


def test_unknown_coverage_withholds_gated_metrics() -> None:
    manifest = {
        "alignment": {"aligned_frames": 1800},
        "settings": {"identity": {"fps": 30.0}},
        "distance_quality": {
            "calibration_gate_passed": True,
            "calibration_accuracy_validation": {"validated": True},
        },
        "projection_support": {"exact_pct": 94.0},
        "production_readiness": {"passes": True},
    }
    players = [
        {
            "global_player_id": 3,
            "team_id": "team_a",
            "is_core_player": True,
            "distance_m": 500.0,
        }
    ]

    report = build_post_game_report(manifest, players)

    payload = report["players"][0]["metrics"]["distance"]
    assert payload["status"] == "withheld"
    assert payload["value"] is None
    assert "coverage_unknown" in payload["reason_codes"]
    assert report["players"][0]["coverage"]["coverage_pct"] is None


def test_insufficient_sustained_windows_withhold_player_speed() -> None:
    payload = _game4_like_players()
    for row in payload["players"]:
        if str(row.get("team_id")) in {"team_a", "team_b"}:
            row["sustained_top_speed_mps"] = 5.2
            row["sustained_top_speed_raw_mps"] = 5.2
            row["sustained_speed_valid_window_s"] = 12.0
            row["top_speed_capped"] = False
            row["observed_time_s"] = 72.9
    payload["players"][0]["sustained_speed_valid_window_s"] = 2.0

    report = build_post_game_report(
        _tag_rows(_game4_like_manifest(), payload), payload, _game4_like_analytics(), _visuals()
    )

    thin = report["players"][0]["metrics"]["sustained_top_speed"]
    assert thin["status"] == "withheld"
    assert "sustained_windows_insufficient" in thin["reason_codes"]
    solid = report["players"][1]["metrics"]["sustained_top_speed"]
    assert solid["status"] == "directional"
    assert solid["value"] == 5.2


def test_top_speed_waits_for_the_players_own_tags() -> None:
    """An untagged row can join several players' sightings, and a top speed is the row's single fastest moment
    (QF-1 hand labels: 7 of 13 rows passing every other gate mixed players, holding the fastest values). Only a
    row named by the player's own tags shows one; the rest are withheld with a reason a player can read."""
    payload = _players_with_sustained_metrics()
    confirmed = [int(row["global_player_id"]) for row in payload["players"] if row["team_id"] in {"team_a", "team_b"}]
    tagged_id = confirmed[1]

    untagged_report = build_post_game_report(_game4_like_manifest(), payload, _game4_like_analytics(), _visuals())
    for player in untagged_report["players"]:
        speed = player["metrics"]["sustained_top_speed"]
        assert speed["status"] == "withheld"
        assert speed["value"] is None
        assert "identity_not_tag_anchored" in speed["reason_codes"]
        assert "tags" in speed["user_message"]
        # Only the top speed waits: the other numbers keep their own gates.
        assert player["metrics"]["distance"]["status"] == "directional"
    # The run-level eligibility is unchanged; the hold is per player.
    assert untagged_report["metric_eligibility"]["sustained_speed"]["status"] == "directional"

    report = build_post_game_report(
        _tag_rows(_game4_like_manifest(), payload, only={tagged_id}),
        payload,
        _game4_like_analytics(),
        _visuals(),
    )
    shown = {
        p["global_player_id"]: p["metrics"]["sustained_top_speed"]["value"]
        for p in report["players"]
        if p["metrics"]["sustained_top_speed"]["status"] != "withheld"
    }
    assert shown == {tagged_id: 4.4}


def test_a_coverage_gap_still_explains_a_withheld_top_speed_first() -> None:
    """A row seen too little stays dark even after tags, so its message names the coverage, not the tags."""
    payload = _players_with_sustained_metrics()
    for row in payload["players"]:
        row["observed_time_s"] = 10.0  # of a 90-second match: under the 40% top-speed gate
    report = build_post_game_report(_game4_like_manifest(), payload, _game4_like_analytics(), _visuals())
    speed = report["players"][0]["metrics"]["sustained_top_speed"]
    assert {"coverage_below_minimum", "identity_not_tag_anchored"} <= set(speed["reason_codes"])
    assert speed["user_message"].startswith("Withheld because this player was visible for only")


def test_visibility_is_independent_of_metric_statuses() -> None:
    report = build_post_game_report(
        _game4_like_manifest(),
        _game4_like_players(),
        _game4_like_analytics(),
        _visuals(),
    )

    scope = report["report_scope"]
    assert scope["visibility"] == "operator_preview"
    assert scope["sharing_allowed"] is False
    # Metric statuses use the availability vocabulary, never a sharing verb.
    for entry in report["metric_eligibility"].values():
        assert entry["status"] in {"available", "directional", "withheld"}


def test_withheld_metrics_carry_plain_language_user_message() -> None:
    manifest = {
        "alignment": {"aligned_frames": 108000},
        "settings": {"max_speed_mps": 11.0, "identity": {"fps": 30.0}},
        "distance_quality": {
            "calibration_gate_passed": True,
            "calibration_accuracy_validation": {"validated": True},
            "distance_clamp_events_total": 0,
        },
        "projection_support": {"exact_pct": 94.0},
        "production_readiness": {
            "passes": True,
            "gates": {"presence": True, "max_gap": True, "teleports": True},
        },
    }
    players = [
        {
            "global_player_id": 2,
            "team_id": "team_b",
            "is_core_player": True,
            "observed_time_s": 2232.0,  # 62% of the hour
            "distance_m": 5100.0,
            "distance_per_min_m": 137.0,
            "sustained_top_speed_mps": 9.5,
            "sustained_speed_valid_window_s": 30.0,
            "top_speed_capped": True,
            "accel_efforts_count": 6,
            "decel_efforts_count": 4,
        }
    ]

    report = build_post_game_report(manifest, players, None, _visuals())
    metrics = report["players"][0]["metrics"]

    distance = metrics["distance"]
    assert distance["status"] == "withheld"
    assert "only 62%" in distance["user_message"]
    assert "at least 70%" in distance["user_message"]

    speed = metrics["sustained_top_speed"]
    assert speed["status"] == "withheld"
    assert "reliability cap" in speed["user_message"]

    # 62% passes the work-rate gate, so no message and the value shows.
    work_rate = metrics["work_rate"]
    assert work_rate["status"] == "available"
    assert work_rate["user_message"] is None


def test_effort_counts_carry_observation_basis() -> None:
    manifest = {
        "alignment": {"aligned_frames": 108000},
        "settings": {"identity": {"fps": 30.0}},
        "distance_quality": {
            "calibration_gate_passed": True,
            "calibration_accuracy_validation": {"validated": True},
        },
        "projection_support": {"exact_pct": 94.0},
        "production_readiness": {"passes": True},
    }
    players = [
        {
            "global_player_id": 1,
            "team_id": "team_a",
            "is_core_player": True,
            "observed_time_s": 3000.0,  # 50 observed minutes
            "distance_m": 8000.0,
            "distance_per_min_m": 160.0,
            "accel_efforts_count": 10,
            "decel_efforts_count": 5,
        }
    ]

    report = build_post_game_report(manifest, players, None, _visuals())
    accel = report["players"][0]["metrics"]["accel_efforts"]
    assert accel["value"] == 10
    assert accel["observed_time_s"] == 3000.0
    assert abs(accel["rate_per_10min_observed"] - 2.0) < 1e-9

    definitions = report["metric_definitions"]
    assert definitions["strong_efforts"]["accel_threshold_mps2"] == 2.5
    assert definitions["strong_efforts"]["min_duration_s"] == 0.4


def test_acceleration_magnitude_is_never_exposed() -> None:
    payload = _game4_like_players()
    for row in payload["players"]:
        row["max_accel_mps2"] = 8.7
        row["max_decel_mps2"] = -9.9
        row["accel_capped"] = False

    report = build_post_game_report(_game4_like_manifest(), payload, _game4_like_analytics(), _visuals())

    dumped = json.dumps(report["players"])
    assert "max_accel_mps2" not in dumped
    assert "max_decel_mps2" not in dumped
    assert "8.7" not in dumped
    assert "never displayed" in report["metric_definitions"]["acceleration_magnitude_policy"]


def _metric_manifest(distance_quality: dict) -> dict:
    return {
        "alignment": {"aligned_frames": 9000},
        "settings": {"identity": {"fps": 30.0}},
        "distance_quality": distance_quality,
        "production_readiness": {"passes": True},
        "projection_support": {"exact_pct": 95.0},
    }


def _metric_players() -> list[dict]:
    return [
        {
            "global_player_id": 1,
            "team_id": "team_a",
            "is_core_player": True,
            "observed_time_s": 290.0,
            "distance_m": 800.0,
            "distance_per_min_m": 160.0,
            "sustained_top_speed_mps": 7.2,
            "sustained_speed_valid_window_s": 60.0,
            "accel_efforts_count": 10,
            "decel_efforts_count": 5,
        }
    ]


def test_unvalidated_calibration_withholds_every_metre_denominated_metric() -> None:
    """Bridged/unvalidated calibration must not yield published distances."""
    report = build_post_game_report(
        _metric_manifest(
            {
                "calibration_gate_passed": True,
                "calibration_gate_semantics": "bridge_consistency",
                "calibration_accuracy_validation": {"status": "unvalidated", "validated": False},
            }
        ),
        _metric_players(),
        None,
        _visuals(),
    )

    metrics = report["players"][0]["metrics"]
    for name in ("distance", "work_rate", "sustained_top_speed", "accel_efforts", "decel_efforts"):
        assert metrics[name]["status"] == "withheld", name
        assert "calibration_accuracy_unvalidated" in metrics[name]["reason_codes"], name
        assert metrics[name]["value"] is None, name

    # Run-level eligibility must agree with the per-player verdict.
    eligibility = report["metric_eligibility"]
    for name in ("distance", "sustained_speed", "physical_efforts"):
        assert eligibility[name]["status"] == "withheld", name
        assert "calibration_accuracy_unvalidated" in eligibility[name]["reason_codes"], name

    # The residual bound was satisfied, so the report must not claim the gate
    # failed -- only that accuracy is unproven.
    assert "calibration_gate_failed" not in metrics["distance"]["reason_codes"]


def test_unvalidated_calibration_reason_is_explained_in_plain_language() -> None:
    report = build_post_game_report(
        _metric_manifest(
            {
                "calibration_gate_passed": True,
                "calibration_accuracy_validation": {"status": "unvalidated", "validated": False},
            }
        ),
        _metric_players(),
        None,
        _visuals(),
    )
    # A withheld metric must never be silent: operators read reason codes,
    # users read this sentence.
    message = report["players"][0]["metrics"]["distance"]["user_message"]
    assert message, "withheld metric must carry a plain-language user message"
    assert "ground truth" in message
    assert "calibration_accuracy_unvalidated" in report["metric_eligibility"]["distance"]["reason_codes"]


def test_validated_calibration_restores_metric_publication() -> None:
    """Control: the same inputs publish once accuracy is actually validated."""
    report = build_post_game_report(
        _metric_manifest(
            {
                "calibration_gate_passed": True,
                "calibration_accuracy_validation": {"status": "held_out_validated", "validated": True},
            }
        ),
        _metric_players(),
        None,
        _visuals(),
    )
    metrics = report["players"][0]["metrics"]
    assert metrics["distance"]["status"] != "withheld"
    assert "calibration_accuracy_unvalidated" not in metrics["distance"]["reason_codes"]


def test_missing_calibration_accuracy_block_defaults_to_unvalidated() -> None:
    """Legacy manifests predating the contract must not be assumed accurate."""
    report = build_post_game_report(
        _metric_manifest({"calibration_gate_passed": True}),
        _metric_players(),
        None,
        _visuals(),
    )
    metrics = report["players"][0]["metrics"]
    assert metrics["distance"]["status"] == "withheld"
    assert "calibration_accuracy_unvalidated" in metrics["distance"]["reason_codes"]


def test_unvalidated_calibration_withholds_touches_possession_and_passing() -> None:
    """Touch detection is a proximity test in metres, so it inherits the gate."""
    manifest = _metric_manifest(
        {
            "calibration_gate_passed": True,
            "calibration_accuracy_validation": {"status": "unvalidated", "validated": False},
        }
    )
    analytics = {
        "quality": {"low_confidence": False, "team_stats_suppressed": False},
        "summary": {
            "total_touches": 400,
            "total_passes": 120,
            "unknown_team_passes": 0,
            "labeled_touch_events": 400,
            "ball_coverage_pct": 90.0,
        },
        "team_stats": {"team_a": {"possession_pct": 55.0}, "team_b": {"possession_pct": 45.0}},
    }
    report = build_post_game_report(manifest, _metric_players(), analytics, _visuals())

    eligibility = report["metric_eligibility"]
    for name in ("touches", "possession", "passing"):
        assert eligibility[name]["status"] == "withheld", name
        assert "calibration_accuracy_unvalidated" in eligibility[name]["reason_codes"], name

    # Insight cards must not resurrect what the gates withheld.
    assert not [card for card in report["insight_cards"] if card["type"] in {"possession", "passing"}]


def test_validated_calibration_allows_touches_possession_and_passing() -> None:
    manifest = _metric_manifest(
        {
            "calibration_gate_passed": True,
            "calibration_accuracy_validation": {"status": "held_out_validated", "validated": True},
        }
    )
    analytics = {
        "quality": {"low_confidence": False, "team_stats_suppressed": False},
        "summary": {
            "total_touches": 400,
            "total_passes": 120,
            "unknown_team_passes": 0,
            "labeled_touch_events": 400,
            "ball_coverage_pct": 90.0,
        },
        "team_stats": {"team_a": {"possession_pct": 55.0}, "team_b": {"possession_pct": 45.0}},
    }
    report = build_post_game_report(manifest, _metric_players(), analytics, _visuals())
    for name in ("touches", "possession", "passing"):
        codes = report["metric_eligibility"][name]["reason_codes"]
        assert "calibration_accuracy_unvalidated" not in codes, name


def test_schema_and_gate_policy_versions_record_the_new_semantics() -> None:
    """Consumers must be able to detect that gating semantics changed."""
    from product_pipeline.post_game_report import GATE_POLICY_VERSION, SCHEMA_VERSION

    assert SCHEMA_VERSION == "post_game_report/0.10.0"
    assert GATE_POLICY_VERSION == "post_game_report_gates/0.10.0"

    report = build_post_game_report(
        _metric_manifest({"calibration_gate_passed": True}), _metric_players(), None, _visuals()
    )
    assert report["schema_version"] == SCHEMA_VERSION
    assert report["gate_policy_version"] == GATE_POLICY_VERSION
    assert report["match"]["session_type"] == "match"


def _validated_manifest(session_type: str) -> dict:
    manifest = _metric_manifest(
        {
            "calibration_gate_passed": True,
            "calibration_accuracy_validation": {"status": "held_out_validated", "validated": True},
        }
    )
    manifest["settings"]["session_type"] = session_type
    return manifest


def _practice_players() -> list[dict]:
    playing = dict(_metric_players()[0], team_id=None, is_core_player=True)
    sitting = dict(
        _metric_players()[0],
        global_player_id=2,
        team_id=None,
        is_core_player=False,
        practice_filtered_reason="stationary_not_playing",
    )
    return [playing, sitting]


def test_practice_session_confirms_players_without_teams() -> None:
    report = build_post_game_report(_validated_manifest("practice"), _practice_players(), None, _visuals())
    assert report["match"]["session_type"] == "practice"
    assert report["player_filter"]["confirmed_player_count"] == 1
    assert report["player_filter"]["excluded_by_reason"] == {"stationary_not_playing": 1}
    assert report["metric_eligibility"]["distance"]["status"] != "withheld"
    assert [player["global_player_id"] for player in report["players"]] == [1]


def test_match_session_still_requires_teams() -> None:
    report = build_post_game_report(_validated_manifest("match"), _practice_players(), None, _visuals())
    assert report["player_filter"]["confirmed_player_count"] == 0
    assert "confirmed_players_unavailable" in report["metric_eligibility"]["distance"]["reason_codes"]


def test_practice_touches_ignore_team_labels_and_team_stats_do_not_apply() -> None:
    analytics = {
        "quality": {"low_confidence": False, "team_stats_suppressed": True},
        "summary": {"total_touches": 120, "total_passes": 30, "labeled_touch_events": 0, "ball_coverage_pct": 90.0},
        "team_stats": {},
    }
    report = build_post_game_report(_validated_manifest("practice"), _practice_players(), analytics, _visuals())
    eligibility = report["metric_eligibility"]
    assert eligibility["touches"]["status"] == "available"
    for name in ("possession", "passing"):
        assert eligibility[name]["reason_codes"] == ["not_applicable_practice_session"]

    match_report = build_post_game_report(_validated_manifest("match"), _practice_players(), analytics, _visuals())
    assert "touch_team_labels_incomplete" in match_report["metric_eligibility"]["touches"]["reason_codes"]


def test_practice_projection_gate_grades_confirmed_players_only() -> None:
    manifest = _validated_manifest("practice")
    manifest["projection_support"] = {"exact_pct": 72.0}  # sideline spectators drag the overall figure
    manifest["projection_support_confirmed_players"] = {"exact_pct": 89.0}
    report = build_post_game_report(manifest, _practice_players(), None, _visuals())
    assert "projection_support_incomplete" not in report["metric_eligibility"]["distance"]["reason_codes"]
    assert report["data_quality"]["projection"]["publish_gate_basis"] == "confirmed_players"

    match = _validated_manifest("match")
    match["projection_support"] = {"exact_pct": 72.0}
    match["projection_support_confirmed_players"] = {"exact_pct": 89.0}
    match_report = build_post_game_report(match, _metric_players(), None, _visuals())
    assert "projection_support_incomplete" in match_report["metric_eligibility"]["distance"]["reason_codes"]


def test_practice_touches_ignore_team_and_pass_warnings_only() -> None:
    def analytics(warnings):
        return {
            "quality": {"low_confidence": bool(warnings), "warnings": warnings, "team_stats_suppressed": True},
            "summary": {"total_touches": 64, "total_passes": 18, "labeled_touch_events": 0},
            "team_stats": {},
        }

    team_and_pass = ["implausible_pass_candidates_rejected", "team_labels_missing_on_touches"]
    report = build_post_game_report(
        _validated_manifest("practice"), _practice_players(), analytics(team_and_pass), _visuals()
    )
    assert report["metric_eligibility"]["touches"]["status"] == "available"

    unknown = team_and_pass + ["ball_track_unstable"]
    report = build_post_game_report(
        _validated_manifest("practice"), _practice_players(), analytics(unknown), _visuals()
    )
    assert "analytics_low_confidence" in report["metric_eligibility"]["touches"]["reason_codes"]

    match = build_post_game_report(
        _validated_manifest("match"), _metric_players(), analytics(team_and_pass), _visuals()
    )
    assert "analytics_low_confidence" in match["metric_eligibility"]["touches"]["reason_codes"]
