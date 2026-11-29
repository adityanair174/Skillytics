from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import product_pipeline.team_detection as team_detection_module
from product_pipeline.team_detection import (
    AUTO_TEAM_SEEDS,
    DEFAULT_TEAM_DETECTION_CONFIG,
    GOALKEEPER,
    NON_PLAYER,
    TEAM_A,
    TEAM_B,
    _build_core_player_flags,
    _build_global_to_local_maps,
    _extract_torso_feature,
    _extract_torso_histogram,
    _grey_world_normalize,
    _load_and_validate_team_seeds,
    _sample_frame_indices,
    detect_teams,
)


def test_sample_frame_indices_evenly_spaced() -> None:
    indices = _sample_frame_indices(100, n_samples=5)
    assert len(indices) == 5
    assert indices[0] == 0
    assert indices[-1] == 80


def test_sample_frame_indices_fewer_than_requested() -> None:
    indices = _sample_frame_indices(3, n_samples=10)
    assert indices == [0, 1, 2]


def test_global_to_local_maps_include_every_reid_fragment() -> None:
    left, right = _build_global_to_local_maps(
        [
            {
                "global_player_id": 7,
                "left_track_id": 10,
                "right_track_id": 20,
                "left_member_track_ids": "10|11|12",
                "right_member_track_ids": [20, 21, 22],
            }
        ]
    )

    assert left == {7: [10, 11, 12]}
    assert right == {7: [20, 21, 22]}


def test_torso_histogram_and_feature_are_deterministic() -> None:
    crop = np.zeros((100, 60, 3), dtype=np.uint8)
    crop[:, :] = (0, 0, 220)

    hist = _extract_torso_histogram(crop, hue_bins=24)
    feature, valid_fraction = _extract_torso_feature(crop, hue_bins=24, saturation_bins=8)

    assert hist.shape == (24,)
    assert hist.sum() <= 1.01
    assert feature.shape == (38,)
    assert valid_fraction > 0.15


def test_extract_torso_feature_rejects_tiny_crop() -> None:
    crop = np.zeros((3, 3, 3), dtype=np.uint8)
    feature, valid_fraction = _extract_torso_feature(crop, hue_bins=24, saturation_bins=8)

    assert feature.shape == (38,)
    assert np.allclose(feature, 0.0)
    assert valid_fraction == 0.0


def test_grey_world_normalize_is_idempotent_on_gray_crop() -> None:
    crop = np.full((24, 24, 3), 127, dtype=np.uint8)
    normalized = _grey_world_normalize(crop)

    assert np.array_equal(normalized, crop)


def test_extract_torso_feature_preserves_lightness_signal_for_low_saturation_kits() -> None:
    light_crop = np.full((80, 48, 3), 220, dtype=np.uint8)
    dark_crop = np.full((80, 48, 3), 40, dtype=np.uint8)

    light_feature, light_valid = _extract_torso_feature(light_crop, hue_bins=24, saturation_bins=8)
    dark_feature, dark_valid = _extract_torso_feature(dark_crop, hue_bins=24, saturation_bins=8)

    assert light_valid > 0.15
    assert dark_valid > 0.15
    assert not np.allclose(light_feature, dark_feature)
    assert float(light_feature[-2]) > float(dark_feature[-2])


def test_load_and_validate_team_seeds_rejects_overlap(tmp_path: Path) -> None:
    seed_path = tmp_path / "team_seeds.json"
    seed_path.write_text(
        json.dumps(
            {
                "team_a_global_ids": [1],
                "team_b_global_ids": [1],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        _load_and_validate_team_seeds(
            seed_path,
            valid_global_ids={1, 2},
            profiles={1: {"embedding": np.ones(4, dtype=np.float32)}},
        )


def test_load_and_validate_team_seeds_requires_both_outfield_teams(tmp_path: Path) -> None:
    seed_path = tmp_path / "team_seeds.json"
    seed_path.write_text(json.dumps({"team_a_global_ids": [1], "team_b_global_ids": []}), encoding="utf-8")

    with pytest.raises(ValueError, match="at least one outfield player"):
        _load_and_validate_team_seeds(
            seed_path,
            valid_global_ids={1, 2},
            profiles={1: {"embedding": np.ones(4, dtype=np.float32)}},
        )


def test_load_and_validate_team_seeds_rejects_unknown_ids(tmp_path: Path) -> None:
    seed_path = tmp_path / "team_seeds.json"
    seed_path.write_text(
        json.dumps(
            {
                "team_a_global_ids": [1],
                "team_b_global_ids": [9],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="not found in global_track_map"):
        _load_and_validate_team_seeds(
            seed_path,
            valid_global_ids={1, 2, 3},
            profiles={1: {"embedding": np.ones(4, dtype=np.float32)}, 9: {"embedding": np.ones(4, dtype=np.float32)}},
        )


def test_build_core_player_flags_enforces_presence_and_bbox_thresholds() -> None:
    player_metrics = [
        {"global_player_id": 1, "frames_seen": 80},
        {"global_player_id": 2, "frames_seen": 80},
        {"global_player_id": 3, "frames_seen": 80},
        {"global_player_id": 4, "frames_seen": 80},
    ]
    presence_ratio_by_gid = {1: 0.4, 2: 0.05, 3: 0.4, 4: 0.5}
    profiles = {
        1: {"median_bbox_area_px2": 2400.0},
        2: {"median_bbox_area_px2": 2400.0},
        3: {"median_bbox_area_px2": 600.0},
        4: {"median_bbox_area_px2": 2600.0},
    }
    seeds = {
        TEAM_A: [1],
        TEAM_B: [],
        GOALKEEPER: [],
        NON_PLAYER: [4],
    }

    flags = _build_core_player_flags(
        player_metrics,
        presence_ratio_by_gid,
        profiles,
        seeds,
        dict(DEFAULT_TEAM_DETECTION_CONFIG),
    )

    assert flags[1]["is_core_player"] is True
    assert flags[1]["filtered_reason"] is None
    assert flags[2]["is_core_player"] is False
    assert flags[2]["filtered_reason"] == "low_polished_presence"
    assert flags[3]["is_core_player"] is False
    assert flags[3]["filtered_reason"] == "small_bbox_area"
    assert flags[4]["is_core_player"] is False
    assert flags[4]["filtered_reason"] == "special_seed"


def test_detect_teams_seeded_assignment_flow(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    feature_a = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    feature_a2 = np.asarray([0.92, 0.08, 0.0, 0.0], dtype=np.float32)
    feature_b = np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    feature_b2 = np.asarray([0.08, 0.92, 0.0, 0.0], dtype=np.float32)
    feature_gk = np.asarray([0.45, 0.45, 0.9, 0.0], dtype=np.float32)
    feature_np = np.asarray([0.45, 0.45, 0.0, 0.9], dtype=np.float32)

    def _fake_collect(*args, **kwargs):
        del args, kwargs
        return {
            1: [
                {
                    "feature": feature_a,
                    "weight": 1.0,
                    "bbox_area_px2": 2400.0,
                    "valid_mask_fraction": 0.9,
                    "camera_id": "left",
                }
            ],
            2: [
                {
                    "feature": feature_a2,
                    "weight": 1.0,
                    "bbox_area_px2": 2300.0,
                    "valid_mask_fraction": 0.85,
                    "camera_id": "left",
                }
            ],
            3: [
                {
                    "feature": feature_b,
                    "weight": 1.0,
                    "bbox_area_px2": 2500.0,
                    "valid_mask_fraction": 0.88,
                    "camera_id": "left",
                }
            ],
            4: [
                {
                    "feature": feature_b2,
                    "weight": 1.0,
                    "bbox_area_px2": 2200.0,
                    "valid_mask_fraction": 0.82,
                    "camera_id": "left",
                }
            ],
            5: [
                {
                    "feature": feature_gk,
                    "weight": 1.0,
                    "bbox_area_px2": 2600.0,
                    "valid_mask_fraction": 0.8,
                    "camera_id": "left",
                }
            ],
            6: [
                {
                    "feature": feature_np,
                    "weight": 1.0,
                    "bbox_area_px2": 1800.0,
                    "valid_mask_fraction": 0.7,
                    "camera_id": "left",
                }
            ],
        }

    monkeypatch.setattr(team_detection_module, "_collect_player_observations", _fake_collect)

    team_seeds_path = tmp_path / "team_seeds.json"
    team_seeds_path.write_text(
        json.dumps(
            {
                "match_label": "synthetic_match",
                "team_a_global_ids": [1],
                "team_b_global_ids": [3],
                "goalkeeper_global_ids": [5],
                "non_player_global_ids": [6],
                "holdout_labels": {
                    "team_a": [2],
                    "team_b": [4],
                },
            }
        ),
        encoding="utf-8",
    )

    global_track_map = [{"global_player_id": gid, "left_track_id": gid, "right_track_id": gid} for gid in range(1, 8)]
    player_metrics = [{"global_player_id": gid, "frames_seen": 60 if gid != 7 else 10} for gid in range(1, 8)]
    polished_field_map_timeline = {
        "frames": [
            {
                "aligned_frame_index": idx,
                "players": [{"global_player_id": gid, "x_m": float(gid), "y_m": float(gid)} for gid in range(1, 7)],
            }
            for idx in range(20)
        ]
    }

    result = detect_teams(
        left_detections={"camera_id": "left", "frames": []},
        right_detections={"camera_id": "right", "frames": []},
        left_video=tmp_path / "left.mp4",
        right_video=tmp_path / "right.mp4",
        global_track_map=global_track_map,
        team_seeds_path=team_seeds_path,
        player_metrics=player_metrics,
        polished_field_map_timeline=polished_field_map_timeline,
    )

    assert result["status"] == "ok"
    assert result["team_map"][1] == TEAM_A
    assert result["team_map"][2] == TEAM_A
    assert result["team_map"][3] == TEAM_B
    assert result["team_map"][4] == TEAM_B
    assert result["team_map"][5] == GOALKEEPER
    assert result["team_map"][6] == NON_PLAYER
    assert result["analytics_team_map"] == {1: TEAM_A, 2: TEAM_A, 3: TEAM_B, 4: TEAM_B}
    assert result["player_reports"][7]["team_id"] is None
    assert result["player_reports"][7]["filtered_reason"] == "no_usable_appearance"
    assert result["summary"]["assigned_team_a_count"] == 2
    assert result["summary"]["assigned_team_b_count"] == 2
    assert result["summary"]["goalkeeper_count"] == 1
    assert result["summary"]["non_player_count"] == 1
    assert result["holdout"]["accuracy"] == pytest.approx(1.0, abs=1e-9)
    assert "low_seed_count_team_a" in result["warning_flags"]


def test_detect_teams_skips_cleanly_without_team_seeds(tmp_path: Path) -> None:
    result = detect_teams(
        left_detections={"camera_id": "left", "frames": []},
        right_detections={"camera_id": "right", "frames": []},
        left_video=tmp_path / "left.mp4",
        right_video=tmp_path / "right.mp4",
        global_track_map=[],
        team_seeds_path=None,
        player_metrics=[],
        polished_field_map_timeline={"frames": []},
    )

    assert result["status"] == "skipped_no_team_seeds"
    assert result["team_map"] == {}
    assert result["analytics_team_map"] == {}


def test_color_for_unassigned_role_is_neutral_grey() -> None:
    from product_pipeline.team_detection import UNASSIGNED, color_for_player_assignment

    assert color_for_player_assignment(5, UNASSIGNED) == (110, 110, 110)
    # Without team identification, per-id fallback colors stay deterministic.
    assert color_for_player_assignment(5, None) == color_for_player_assignment(5, None)


def test_detect_teams_low_margin_unassigned_and_goal_zone_inference(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    feature_a = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    feature_a2 = np.asarray([0.92, 0.08, 0.0, 0.0], dtype=np.float32)
    feature_b = np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    feature_b2 = np.asarray([0.08, 0.92, 0.0, 0.0], dtype=np.float32)
    feature_ambiguous = np.asarray([0.5, 0.5, 0.0, 0.0], dtype=np.float32)

    def _fake_collect(*args, **kwargs):
        del args, kwargs

        def obs(feature):
            return [
                {
                    "feature": feature,
                    "weight": 1.0,
                    "bbox_area_px2": 2400.0,
                    "valid_mask_fraction": 0.9,
                    "camera_id": "left",
                }
            ]

        return {
            1: obs(feature_a),
            2: obs(feature_a2),
            3: obs(feature_b),
            4: obs(feature_b2),
            8: obs(feature_ambiguous),
            9: obs(feature_a2),
        }

    monkeypatch.setattr(team_detection_module, "_collect_player_observations", _fake_collect)

    team_seeds_path = tmp_path / "team_seeds.json"
    team_seeds_path.write_text(
        json.dumps(
            {
                "match_label": "synthetic_match",
                "team_a_global_ids": [1, 2],
                "team_b_global_ids": [3, 4],
            }
        ),
        encoding="utf-8",
    )

    global_track_map = [
        {"global_player_id": gid, "left_track_id": gid, "right_track_id": gid} for gid in (1, 2, 3, 4, 8, 9)
    ]
    player_metrics = [{"global_player_id": gid, "frames_seen": 60} for gid in (1, 2, 3, 4, 8, 9)]
    # gid 9 parks inside the left goal zone; everyone else lives at midfield.
    full_timeline = {
        "frames": [
            {
                "aligned_frame_index": idx,
                "players": (
                    [{"global_player_id": gid, "x_m": 18.0, "y_m": 10.0} for gid in (1, 2, 3, 4, 8)]
                    + [{"global_player_id": 9, "x_m": 1.5, "y_m": 14.0}]
                ),
            }
            for idx in range(20)
        ]
    }

    result = detect_teams(
        left_detections={"camera_id": "left", "frames": []},
        right_detections={"camera_id": "right", "frames": []},
        left_video=tmp_path / "left.mp4",
        right_video=tmp_path / "right.mp4",
        global_track_map=global_track_map,
        team_seeds_path=team_seeds_path,
        player_metrics=player_metrics,
        polished_field_map_timeline=full_timeline,
        config={"goal_zone_min_frames": 10},
        field_length_m=37.25,
        full_field_map_timeline=full_timeline,
    )

    assert result["status"] == "ok"
    # Ambiguous kit: no trusted label, distances retained for audit.
    report_8 = result["player_reports"][8]
    assert report_8["team_id"] is None
    assert report_8["assignment_source"] == "unassigned_low_margin"
    assert report_8["margin"] is not None
    assert 8 not in result["analytics_team_map"]
    assert 8 not in result["team_map"]
    # Goal-zone dweller: inferred goalkeeper from position, excluded from analytics.
    report_9 = result["player_reports"][9]
    assert report_9["team_id"] == GOALKEEPER
    assert report_9["assignment_source"] == "gk_zone_inferred"
    assert report_9["goal_zone_dwell_ratio"] == pytest.approx(1.0)
    assert 9 not in result["analytics_team_map"]
    assert result["summary"]["unassigned_low_margin_count"] == 1
    assert result["summary"]["auto_goalkeeper_count"] == 1


def test_detect_teams_warns_when_team_seed_parks_in_goal_zone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    feature_a = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    feature_b = np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    def _fake_collect(*args, **kwargs):
        del args, kwargs
        return {
            1: [
                {
                    "feature": feature_a,
                    "weight": 1.0,
                    "bbox_area_px2": 2400.0,
                    "valid_mask_fraction": 0.9,
                    "camera_id": "left",
                }
            ],
            3: [
                {
                    "feature": feature_b,
                    "weight": 1.0,
                    "bbox_area_px2": 2500.0,
                    "valid_mask_fraction": 0.88,
                    "camera_id": "left",
                }
            ],
        }

    monkeypatch.setattr(team_detection_module, "_collect_player_observations", _fake_collect)

    team_seeds_path = tmp_path / "team_seeds.json"
    team_seeds_path.write_text(
        json.dumps({"team_a_global_ids": [1], "team_b_global_ids": [3]}),
        encoding="utf-8",
    )

    global_track_map = [{"global_player_id": gid, "left_track_id": gid, "right_track_id": gid} for gid in (1, 3)]
    player_metrics = [{"global_player_id": gid, "frames_seen": 60} for gid in (1, 3)]
    # Seeded team player 1 spends the whole clip at the right goal mouth.
    full_timeline = {
        "frames": [
            {
                "aligned_frame_index": idx,
                "players": [
                    {"global_player_id": 1, "x_m": 36.0, "y_m": 14.0},
                    {"global_player_id": 3, "x_m": 18.0, "y_m": 10.0},
                ],
            }
            for idx in range(20)
        ]
    }

    result = detect_teams(
        left_detections={"camera_id": "left", "frames": []},
        right_detections={"camera_id": "right", "frames": []},
        left_video=tmp_path / "left.mp4",
        right_video=tmp_path / "right.mp4",
        global_track_map=global_track_map,
        team_seeds_path=team_seeds_path,
        player_metrics=player_metrics,
        polished_field_map_timeline=full_timeline,
        config={"goal_zone_min_frames": 10},
        field_length_m=37.25,
        full_field_map_timeline=full_timeline,
    )

    assert result["status"] == "ok"
    # Operator label wins, but the audit flag fires.
    assert result["team_map"][1] == TEAM_A
    assert "seeded_team_player_high_goal_zone_dwell_g1" in result["warning_flags"]


def test_detect_teams_warns_when_holdout_parks_in_goal_zone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    feature_a = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    feature_a2 = np.asarray([0.92, 0.08, 0.0, 0.0], dtype=np.float32)
    feature_b = np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    def _fake_collect(*args, **kwargs):
        del args, kwargs

        def obs(feature):
            return [
                {
                    "feature": feature,
                    "weight": 1.0,
                    "bbox_area_px2": 2400.0,
                    "valid_mask_fraction": 0.9,
                    "camera_id": "left",
                }
            ]

        return {1: obs(feature_a), 3: obs(feature_b), 5: obs(feature_a2)}

    monkeypatch.setattr(team_detection_module, "_collect_player_observations", _fake_collect)

    team_seeds_path = tmp_path / "team_seeds.json"
    team_seeds_path.write_text(
        json.dumps(
            {
                "team_a_global_ids": [1],
                "team_b_global_ids": [3],
                "holdout_labels": {"team_a": [5]},
            }
        ),
        encoding="utf-8",
    )
    global_track_map = [{"global_player_id": gid, "left_track_id": gid, "right_track_id": gid} for gid in (1, 3, 5)]
    player_metrics = [{"global_player_id": gid, "frames_seen": 60} for gid in (1, 3, 5)]
    # Holdout 5 lives at the left goal mouth.
    full_timeline = {
        "frames": [
            {
                "aligned_frame_index": idx,
                "players": [
                    {"global_player_id": 1, "x_m": 18.0, "y_m": 10.0},
                    {"global_player_id": 3, "x_m": 20.0, "y_m": 12.0},
                    {"global_player_id": 5, "x_m": 1.2, "y_m": 14.0},
                ],
            }
            for idx in range(20)
        ]
    }

    result = detect_teams(
        left_detections={"camera_id": "left", "frames": []},
        right_detections={"camera_id": "right", "frames": []},
        left_video=tmp_path / "left.mp4",
        right_video=tmp_path / "right.mp4",
        global_track_map=global_track_map,
        team_seeds_path=team_seeds_path,
        player_metrics=player_metrics,
        polished_field_map_timeline=full_timeline,
        config={"goal_zone_min_frames": 10},
        field_length_m=37.25,
        full_field_map_timeline=full_timeline,
    )

    assert result["status"] == "ok"
    assert "holdout_player_high_goal_zone_dwell_g5" in result["warning_flags"]
    # Holdout keeps its predicted team (labels don't change), only the audit flag fires.
    assert result["player_reports"][5]["team_id"] == TEAM_A


def test_schedule_based_gk_inference_ignores_unelected_loiterer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    feature_a = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    feature_b = np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    feature_c = np.asarray([0.9, 0.1, 0.0, 0.0], dtype=np.float32)

    def _fake_collect(*args, **kwargs):
        del args, kwargs

        def obs(feature):
            return [
                {
                    "feature": feature,
                    "weight": 1.0,
                    "bbox_area_px2": 2400.0,
                    "valid_mask_fraction": 0.9,
                    "camera_id": "left",
                }
            ]

        return {1: obs(feature_a), 3: obs(feature_b), 7: obs(feature_c), 9: obs(feature_c)}

    monkeypatch.setattr(team_detection_module, "_collect_player_observations", _fake_collect)

    team_seeds_path = tmp_path / "team_seeds.json"
    team_seeds_path.write_text(json.dumps({"team_a_global_ids": [1], "team_b_global_ids": [3]}), encoding="utf-8")
    global_track_map = [{"global_player_id": gid, "left_track_id": gid, "right_track_id": gid} for gid in (1, 3, 7, 9)]
    # 7 is seen only in these 20 frames, all of them elected to the left goal.
    player_metrics = [{"global_player_id": gid, "frames_seen": 20 if gid == 7 else 60} for gid in (1, 3, 7, 9)]
    # Both 7 and 9 park in the left goal zone, but the schedule elected only 7.
    full_timeline = {
        "frames": [
            {
                "aligned_frame_index": idx,
                "players": [
                    {"global_player_id": 1, "x_m": 18.0, "y_m": 10.0},
                    {"global_player_id": 3, "x_m": 20.0, "y_m": 12.0},
                    {"global_player_id": 7, "x_m": 1.5, "y_m": 14.0},
                    {"global_player_id": 9, "x_m": 1.0, "y_m": 20.0},
                ],
            }
            for idx in range(20)
        ]
    }
    schedule = {
        "segments": {"left_goal": [{"gid": 7, "start": 0, "end": 20}], "right_goal": []},
        "intervals_by_gid": {7: [(0, 20)]},
        "elected_frames_by_gid": {7: 20},
    }

    result = detect_teams(
        left_detections={"camera_id": "left", "frames": []},
        right_detections={"camera_id": "right", "frames": []},
        left_video=tmp_path / "left.mp4",
        right_video=tmp_path / "right.mp4",
        global_track_map=global_track_map,
        team_seeds_path=team_seeds_path,
        player_metrics=player_metrics,
        polished_field_map_timeline=full_timeline,
        config={"goal_zone_min_frames": 10},
        field_length_m=37.25,
        full_field_map_timeline=full_timeline,
        goalkeeper_schedule=schedule,
    )

    assert result["status"] == "ok"
    # Elected keeper -> goalkeeper; unelected loiterer -> plain candidate.
    assert result["player_reports"][7]["team_id"] == GOALKEEPER
    assert result["player_reports"][7]["assignment_source"] == "gk_zone_inferred"
    assert result["player_reports"][9]["team_id"] in (TEAM_A, TEAM_B, None)
    assert result["player_reports"][9]["assignment_source"] != "gk_zone_inferred"
    assert result["summary"]["goalkeeper_identity_count"] == 1
    assert result["summary"]["scheduled_goalkeeper_identity_count"] == 1
    assert result["summary"]["active_goalkeeper_slot_count_max"] == 1


def test_auto_goalkeeper_carries_appearance_base_team(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    feature_a = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    feature_a2 = np.asarray([0.92, 0.08, 0.0, 0.0], dtype=np.float32)
    feature_b = np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    def _fake_collect(*args, **kwargs):
        del args, kwargs

        def obs(feature):
            return [
                {
                    "feature": feature,
                    "weight": 1.0,
                    "bbox_area_px2": 2400.0,
                    "valid_mask_fraction": 0.9,
                    "camera_id": "left",
                }
            ]

        return {1: obs(feature_a), 3: obs(feature_b), 9: obs(feature_a2)}

    monkeypatch.setattr(team_detection_module, "_collect_player_observations", _fake_collect)
    team_seeds_path = tmp_path / "team_seeds.json"
    team_seeds_path.write_text(json.dumps({"team_a_global_ids": [1], "team_b_global_ids": [3]}), encoding="utf-8")
    global_track_map = [{"global_player_id": g, "left_track_id": g, "right_track_id": g} for g in (1, 3, 9)]
    player_metrics = [{"global_player_id": g, "frames_seen": 60} for g in (1, 3, 9)]
    # gid 9 (blue-kitted) keeps the left goal.
    timeline = {
        "frames": [
            {
                "aligned_frame_index": i,
                "players": [
                    {"global_player_id": 1, "x_m": 18.0, "y_m": 10.0},
                    {"global_player_id": 3, "x_m": 20.0, "y_m": 12.0},
                    {"global_player_id": 9, "x_m": 1.5, "y_m": 14.0},
                ],
            }
            for i in range(20)
        ]
    }
    result = detect_teams(
        left_detections={"camera_id": "left", "frames": []},
        right_detections={"camera_id": "right", "frames": []},
        left_video=tmp_path / "left.mp4",
        right_video=tmp_path / "right.mp4",
        global_track_map=global_track_map,
        team_seeds_path=team_seeds_path,
        player_metrics=player_metrics,
        polished_field_map_timeline=timeline,
        config={"goal_zone_min_frames": 10},
        field_length_m=37.25,
        full_field_map_timeline=timeline,
    )
    report = result["player_reports"][9]
    assert report["team_id"] == GOALKEEPER
    assert report["assignment_source"] == "gk_zone_inferred"
    # Appearance says blue: the keeper belongs to team_a between stints.
    assert report["base_team_id"] == TEAM_A
    # Keeper stays out of team analytics regardless.
    assert 9 not in result["analytics_team_map"]


def test_keeper_needs_most_of_its_own_frames_elected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Over a whole match a defender is elected to a goal slot for some windows; that alone must
    # not make the identity a goalkeeper (QF-1: keepers 0.74 and 0.85 of their frames, outfield <= 0.10).
    feature = {1: [1.0, 0.0, 0.0, 0.0], 3: [0.0, 1.0, 0.0, 0.0], 7: [0.9, 0.1, 0.0, 0.0]}

    def _fake_collect(*args, **kwargs):
        del args, kwargs
        row = {"weight": 1.0, "bbox_area_px2": 2400.0, "valid_mask_fraction": 0.9, "camera_id": "left"}
        return {gid: [dict(row, feature=np.asarray(f, dtype=np.float32))] for gid, f in feature.items()}

    monkeypatch.setattr(team_detection_module, "_collect_player_observations", _fake_collect)
    seeds = tmp_path / "team_seeds.json"
    seeds.write_text(json.dumps({"team_a_global_ids": [1], "team_b_global_ids": [3]}), encoding="utf-8")
    timeline = {
        "frames": [
            {
                "aligned_frame_index": i,
                "players": [{"global_player_id": g, "x_m": 18.0, "y_m": 10.0} for g in (1, 3, 7)],
            }
            for i in range(100)
        ]
    }
    schedule = {"segments": {}, "intervals_by_gid": {7: [(0, 150)]}, "elected_frames_by_gid": {7: 150}}

    def run(frames_seen_7: int) -> dict:
        return detect_teams(
            left_detections={"camera_id": "left", "frames": []},
            right_detections={"camera_id": "right", "frames": []},
            left_video=tmp_path / "left.mp4",
            right_video=tmp_path / "right.mp4",
            global_track_map=[{"global_player_id": g, "left_track_id": g, "right_track_id": g} for g in (1, 3, 7)],
            team_seeds_path=seeds,
            player_metrics=[
                {"global_player_id": g, "frames_seen": frames_seen_7 if g == 7 else 1000} for g in (1, 3, 7)
            ],
            polished_field_map_timeline=timeline,
            config={"goal_zone_min_frames": 90},
            field_length_m=37.25,
            full_field_map_timeline=timeline,
            goalkeeper_schedule=schedule,
        )

    assert run(200)["player_reports"][7]["assignment_source"] == "gk_zone_inferred"  # 0.75 of its frames
    defender = run(3000)["player_reports"][7]  # 0.05 of its frames
    assert defender["assignment_source"] != "gk_zone_inferred" and defender["team_id"] == TEAM_A


def _kit_profiles(kits: dict, frames: dict) -> tuple:
    """Profiles and core flags for players whose kit embedding is given (a small random wobble added)."""
    rng = np.random.default_rng(3)
    profiles, flags = {}, {}
    for gid, kit in kits.items():
        vector = np.asarray(kit, dtype=np.float32) + rng.normal(0.0, 0.02, len(kit)).astype(np.float32)
        profiles[gid] = {"embedding": vector}
        flags[gid] = {"is_core_player": True, "frames_seen": frames.get(gid, 1000)}
    return profiles, flags


def test_auto_team_seeds_split_two_kits_and_leave_keepers_out() -> None:
    from product_pipeline.team_detection import _auto_team_seeds

    red, white, keeper = [1.0, 0.1, 0.0, 0.0], [0.0, 0.1, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]
    kits = {**{g: red for g in range(1, 7)}, **{g: white for g in range(11, 17)}, 99: keeper}
    profiles, flags = _kit_profiles(kits, {12: 5000})  # a white player is seen the longest
    seeds, report = _auto_team_seeds(profiles, flags, {99}, min_separation=0.1, min_team_players=3, max_per_team=6)

    assert report["team_sizes"] == [6, 6] or sorted(report["team_sizes"]) == [6, 6]
    assert set(seeds[TEAM_A]) <= set(range(11, 17)) and 12 in seeds[TEAM_A]  # team A holds the longest-seen player
    assert set(seeds[TEAM_B]) <= set(range(1, 7)) and len(seeds[TEAM_B]) == 3  # at most half of each team
    assert 99 not in seeds[TEAM_A] + seeds[TEAM_B] and not seeds[GOALKEEPER] and not seeds[NON_PLAYER]


def test_auto_team_seeds_refuse_look_alike_kits_and_small_teams() -> None:
    from product_pipeline.team_detection import _auto_team_seeds

    same = [1.0, 0.2, 0.1, 0.0]
    profiles, flags = _kit_profiles({g: same for g in range(1, 13)}, {})
    seeds, report = _auto_team_seeds(profiles, flags, set(), min_separation=0.1, min_team_players=3, max_per_team=6)
    assert seeds is None and report["refused"] == "kits_too_similar"

    profiles, flags = _kit_profiles({1: same, 2: same, 3: [0.0, 0.0, 1.0, 0.0]}, {})
    seeds, report = _auto_team_seeds(profiles, flags, set(), min_separation=0.1, min_team_players=3, max_per_team=6)
    assert seeds is None and report["refused"] == "too_few_core_players"


def test_run_game_accepts_auto_team_seeds_without_a_file() -> None:
    from product_pipeline.run_game import build_parser

    args = build_parser().parse_args(
        ["--left-video", "l.mp4", "--right-video", "r.mp4", "--calibration-points", "c.yaml", "--field-spec", "f.yaml"]
        + ["--output-dir", "out", "--team-seeds", "auto"]
    )
    assert str(args.team_seeds) == "auto"


def test_ingest_keeps_team_identification_on_for_auto_seed_grounds() -> None:
    from product_pipeline.ground_ingest import run_settings

    assert run_settings({"settings": {}}, "match")["skip_team_detection"] is True
    auto = run_settings({"settings": {"team_seeds": "auto"}}, "match")
    assert "skip_team_detection" not in auto and auto["team_seeds"] == "auto"


def test_job_settings_pass_auto_team_seeds_to_run_game() -> None:
    from product_pipeline.job_worker import _settings_to_cli_args

    assert _settings_to_cli_args({"team_seeds": "auto"}) == ["--team-seeds", "auto"]


def _split_piece_inputs(tmp_path: Path):
    """Core players 1-4 (seeds 1 and 3) on the pitch in every frame, and split-off pieces 8-11 in two frames of 20:
    8 in team A's kit, 9 in B's, 10 in A's but sampled once, 11 halfway between the kits."""
    kits = {
        1: [1.0, 0.0, 0.0, 0.0],
        2: [0.95, 0.05, 0.0, 0.0],
        3: [0.0, 1.0, 0.0, 0.0],
        4: [0.05, 0.95, 0.0, 0.0],
        8: [0.9, 0.1, 0.0, 0.0],
        9: [0.1, 0.9, 0.0, 0.0],
        10: [1.0, 0.0, 0.0, 0.0],
        11: [0.5, 0.5, 0.0, 0.0],
    }
    samples = {gid: (1 if gid == 10 else 3) for gid in kits}

    def _fake_collect(detections, *args, **kwargs):  # the left camera's samples; the right camera has none
        del args, kwargs
        if detections.get("camera_id") != "left":
            return {}
        return {
            gid: [
                {
                    "feature": np.asarray(kit, dtype=np.float32),
                    "weight": 1.0,
                    "bbox_area_px2": 2400.0,
                    "valid_mask_fraction": 0.9,
                    "camera_id": "left",
                }
                for _ in range(samples[gid])
            ]
            for gid, kit in kits.items()
        }

    seeds = tmp_path / "team_seeds.json"
    seeds.write_text(json.dumps({"team_a_global_ids": [1], "team_b_global_ids": [3]}), encoding="utf-8")
    gids = sorted(kits)
    frames = [
        {
            "aligned_frame_index": i,
            "players": [{"global_player_id": g, "x_m": float(g), "y_m": 1.0} for g in gids if g <= 4 or i in (0, 1)],
        }
        for i in range(20)
    ]
    kwargs = dict(
        left_detections={"camera_id": "left", "frames": []},
        right_detections={"camera_id": "right", "frames": []},
        left_video=tmp_path / "left.mp4",
        right_video=tmp_path / "right.mp4",
        global_track_map=[{"global_player_id": g, "left_track_id": g, "right_track_id": g} for g in gids],
        team_seeds_path=seeds,
        player_metrics=[{"global_player_id": g, "frames_seen": 60} for g in gids],
        polished_field_map_timeline={"frames": frames},
    )
    return _fake_collect, kwargs


def test_split_off_pieces_get_a_team_for_touches_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_collect, kwargs = _split_piece_inputs(tmp_path)
    monkeypatch.setattr(team_detection_module, "_collect_player_observations", fake_collect)
    result = detect_teams(**kwargs, config={"touch_team_min_observations": 2})
    reports = result["player_reports"]
    assert reports[8]["filtered_reason"] == "low_polished_presence"
    assert result["touch_team_map"] == {8: TEAM_A, 9: TEAM_B}
    assert reports[8]["touch_team_source"] == "split_piece_inferred" and reports[8]["team_id"] is None
    assert reports[11]["touch_team_id"] is None and reports[11]["touch_team_source"] == "unassigned_low_margin"
    assert "touch_team_id" not in reports[10]  # one colour sample: not a candidate
    # The player's own team, the team maps and the counts are as without the option.
    assert set(result["team_map"]) == {1, 2, 3, 4} and result["analytics_team_map"] == {
        1: TEAM_A,
        2: TEAM_A,
        3: TEAM_B,
        4: TEAM_B,
    }
    assert result["summary"]["touch_team_count"] == 2 and result["summary"]["touch_team_candidates"] == 3


def test_without_the_option_nothing_about_touch_teams_is_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_collect, kwargs = _split_piece_inputs(tmp_path)
    monkeypatch.setattr(team_detection_module, "_collect_player_observations", fake_collect)
    result = detect_teams(**kwargs)
    assert "touch_team_map" not in result and "touch_team_count" not in result["summary"]
    assert not any("touch_team_id" in report for report in result["player_reports"].values())
    assert "touch_team_min_observations" not in result["config"]


def _close_kits_inputs(tmp_path: Path):
    """Auto seeds: six players in each of two close kits (0.118 apart, under the 0.15 display floor) and a referee
    in neither."""
    kit_a, kit_b, referee = [1.0, 0.6, 0.0, 0.0], [0.6, 1.0, 0.0, 0.0], [0.7, 0.7, 0.6, 0.0]
    kits = {g: kit_a for g in range(1, 7)} | {g: kit_b for g in range(11, 17)} | {20: referee}

    def _fake_collect(detections, *args, **kwargs):
        del args, kwargs
        if detections.get("camera_id") != "left":
            return {}
        return {
            gid: [
                {
                    "feature": np.asarray(kit, dtype=np.float32),
                    "weight": 1.0,
                    "bbox_area_px2": 2400.0,
                    "valid_mask_fraction": 0.9,
                    "camera_id": "left",
                }
            ]
            * 3
            for gid, kit in kits.items()
        }

    gids = sorted(kits)
    frames = [
        {"aligned_frame_index": i, "players": [{"global_player_id": g, "x_m": 10.0, "y_m": 1.0} for g in gids]}
        for i in range(20)
    ]
    kwargs = dict(
        left_detections={"camera_id": "left", "frames": []},
        right_detections={"camera_id": "right", "frames": []},
        left_video=tmp_path / "left.mp4",
        right_video=tmp_path / "right.mp4",
        global_track_map=[{"global_player_id": g, "left_track_id": g, "right_track_id": g} for g in gids],
        team_seeds_path=AUTO_TEAM_SEEDS,
        player_metrics=[{"global_player_id": g, "frames_seen": 100 if g == 1 else 60} for g in gids],
        polished_field_map_timeline={"frames": frames},
    )
    return _fake_collect, kwargs


def test_players_too_close_to_call_on_the_minimap_get_a_touch_team_inside_the_kit_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_collect, kwargs = _close_kits_inputs(tmp_path)
    monkeypatch.setattr(team_detection_module, "_collect_player_observations", fake_collect)
    off = detect_teams(**kwargs)
    on = detect_teams(**kwargs, config={"touch_team_min_observations": 2})
    inferred = [g for g, r in off["player_reports"].items() if r["assignment_source"] == "unassigned_low_margin"]
    assert len(inferred) == 6  # every non-seed player: the kits are too close for the display floor
    assert on["touch_team_map"] == {g: (TEAM_A if g < 10 else TEAM_B) for g in inferred}
    assert {on["player_reports"][g]["touch_team_source"] for g in inferred} == {"low_margin_player_inferred"}
    assert on["player_reports"][20]["assignment_source"] == "unassigned_kit_mismatch"
    assert "touch_team_id" not in on["player_reports"][20]  # the referee is never a touch candidate
    assert on["team_map"] == off["team_map"] and on["analytics_team_map"] == off["analytics_team_map"]
