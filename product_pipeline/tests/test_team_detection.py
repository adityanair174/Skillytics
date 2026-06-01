from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import product_pipeline.team_detection as team_detection_module
from product_pipeline.team_detection import (
    DEFAULT_TEAM_DETECTION_CONFIG,
    GOALKEEPER,
    NON_PLAYER,
    TEAM_A,
    TEAM_B,
    _build_core_player_flags,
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
            1: [{"feature": feature_a, "weight": 1.0, "bbox_area_px2": 2400.0, "valid_mask_fraction": 0.9, "camera_id": "left"}],
            2: [{"feature": feature_a2, "weight": 1.0, "bbox_area_px2": 2300.0, "valid_mask_fraction": 0.85, "camera_id": "left"}],
            3: [{"feature": feature_b, "weight": 1.0, "bbox_area_px2": 2500.0, "valid_mask_fraction": 0.88, "camera_id": "left"}],
            4: [{"feature": feature_b2, "weight": 1.0, "bbox_area_px2": 2200.0, "valid_mask_fraction": 0.82, "camera_id": "left"}],
            5: [{"feature": feature_gk, "weight": 1.0, "bbox_area_px2": 2600.0, "valid_mask_fraction": 0.8, "camera_id": "left"}],
            6: [{"feature": feature_np, "weight": 1.0, "bbox_area_px2": 1800.0, "valid_mask_fraction": 0.7, "camera_id": "left"}],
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

    global_track_map = [
        {"global_player_id": gid, "left_track_id": gid, "right_track_id": gid}
        for gid in range(1, 8)
    ]
    player_metrics = [
        {"global_player_id": gid, "frames_seen": 60 if gid != 7 else 10}
        for gid in range(1, 8)
    ]
    polished_field_map_timeline = {
        "frames": [
            {
                "aligned_frame_index": idx,
                "players": [
                    {"global_player_id": gid, "x_m": float(gid), "y_m": float(gid)}
                    for gid in range(1, 7)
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
