import json

import pytest

from product_pipeline.run_ball_track_v2 import load_ball_track_config


def test_load_ball_track_config_applies_json_and_cli_overrides(tmp_path):
    config_path = tmp_path / "ball_config.json"
    config_path.write_text(
        json.dumps(
            {
                "max_prediction_gap": 2,
                "global_reacquire_starts_new_track": False,
                "local_roi_half_w_px": 180.0,
                "full_frame_fallback_enabled": True,
                "full_frame_tile_cols": 2,
                "fallback_probation_frames": 2,
                "rejoin_max_gap_frames": 6,
                "rejoin_direction_cos_min": 0.2,
            }
        ),
        encoding="utf-8",
    )

    config = load_ball_track_config(
        config_json=config_path,
        config_overrides=[
            "max_prediction_gap=3",
            "max_possession_gap=5",
            "global_sweep_interval=2",
            "full_frame_cold_start_interval=12",
            "reacquire_same_track_bonus=0.24",
            "rejoin_max_dist_px=125.0",
            "reacquire_direction_bonus=0.18",
        ],
    )

    assert config.max_prediction_gap == 3
    assert config.max_possession_gap == 5
    assert config.global_sweep_interval == 2
    assert config.global_reacquire_starts_new_track is False
    assert config.local_roi_half_w_px == 180.0
    assert config.full_frame_fallback_enabled is True
    assert config.full_frame_tile_cols == 2
    assert config.full_frame_cold_start_interval == 12
    assert config.fallback_probation_frames == 2
    assert config.reacquire_same_track_bonus == 0.24
    assert config.reacquire_direction_bonus == 0.18
    assert config.rejoin_max_gap_frames == 6
    assert config.rejoin_max_dist_px == 125.0
    assert config.rejoin_direction_cos_min == 0.2


def test_load_ball_track_config_rejects_unknown_field():
    with pytest.raises(ValueError, match="Unknown BallTrackConfig field"):
        load_ball_track_config(config_overrides=["not_a_field=123"])


def test_load_ball_track_config_rejects_invalid_bool_override():
    with pytest.raises(ValueError, match="Invalid boolean override"):
        load_ball_track_config(config_overrides=["global_reacquire_starts_new_track=maybe"])
