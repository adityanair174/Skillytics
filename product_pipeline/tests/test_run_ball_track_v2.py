import json
from pathlib import Path

import cv2
import numpy as np
import product_pipeline.research.run_ball_track_v2 as run_ball_track_v2_module
import pytest
from product_pipeline.ball_track_manager_v2 import RoiDetection
from product_pipeline.research.run_ball_track_v2 import build_parser, load_ball_track_config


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


def test_parser_accepts_json_only_mode(tmp_path):
    parser = build_parser()
    args = parser.parse_args(
        [
            "--input-video",
            str(tmp_path / "clip.mp4"),
            "--output-dir",
            str(tmp_path / "out"),
            "--weights",
            str(tmp_path / "weights.pth"),
            "--no-annotated-video",
            "--start-frame",
            "2",
            "--max-frames",
            "5",
        ]
    )

    assert args.no_annotated_video is True
    assert args.start_frame == 2
    assert args.max_frames == 5


def test_run_respects_start_frame_and_max_frames(tmp_path, monkeypatch):
    video_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (32, 24))
    assert writer.isOpened()
    for idx in range(6):
        writer.write(np.full((24, 32, 3), idx * 20, dtype=np.uint8))
    writer.release()

    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"fake")

    class FakeDetector:
        def __init__(self, *args, **kwargs):
            pass

        def detect(self, frame_bgr, roi_xyxy, upscale, raw_threshold):
            return [RoiDetection(bbox_xyxy=np.asarray([8, 8, 16, 16], dtype=np.float32), score=0.9)]

    monkeypatch.setattr(run_ball_track_v2_module, "RFDETRRoiBallDetector", FakeDetector)

    parser = build_parser()
    args = parser.parse_args(
        [
            "--input-video",
            str(video_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--weights",
            str(weights),
            "--no-annotated-video",
            "--start-frame",
            "2",
            "--max-frames",
            "3",
        ]
    )

    meta = run_ball_track_v2_module.run(args)
    coco = json.loads(Path(meta["coco_json"]).read_text(encoding="utf-8"))

    assert meta["start_frame"] == 2
    assert meta["max_frames"] == 3
    assert meta["processed_frame_count"] == 3
    assert [image["frame_index"] for image in coco["images"]] == [2, 3, 4]


def test_load_finer_tiling_4k_config_json():
    config_path = Path(__file__).resolve().parents[1] / "configs" / "ball_track_v2.hybrid_moderate.finer_tiling_4k.json"
    config = load_ball_track_config(config_json=config_path)

    assert config.tile_rows == 4
    assert config.tile_cols == 6
    assert config.full_frame_tile_rows == 4
    assert config.full_frame_tile_cols == 4
    assert config.full_frame_fallback_enabled is True
    assert config.global_tile_upscale == 2.0


def test_load_finer_tiling_4x8_config_json():
    config_path = (
        Path(__file__).resolve().parents[1] / "configs" / "ball_track_v2.hybrid_moderate.finer_tiling_4x8.json"
    )
    config = load_ball_track_config(config_json=config_path)

    assert config.tile_rows == 4
    assert config.tile_cols == 8
    assert config.full_frame_tile_rows == 4
    assert config.full_frame_tile_cols == 4


def test_load_finer_tiling_4x8_phase2g_gated_config_json():
    config_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "ball_track_v2.hybrid_moderate.finer_tiling_4x8.phase2g_gated.json"
    )
    config = load_ball_track_config(config_json=config_path)

    assert config.tile_rows == 4
    assert config.tile_cols == 8
    assert config.global_score_min == 0.32
    assert config.reacquire_score_min == 0.34


def test_load_finer_tiling_4x8_continuity_confirm_gate_config_json():
    config_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "ball_track_v2.hybrid_moderate.finer_tiling_4x8.continuity_confirm_gate.json"
    )
    config = load_ball_track_config(config_json=config_path)

    assert config.continuity_confirm_gate_enabled is True
    assert config.continuity_confirm_min_hits == 2
    assert config.continuity_confirm_min_score == 0.85
    assert config.continuity_confirm_max_jump_px == 90.0


def test_config_loader_reads_optional_fields_such_as_the_still_guard_margin(tmp_path):
    still_lock = Path(
        "product_pipeline/configs/"
        "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.still_lock_split.json"
    )
    config = load_ball_track_config(still_lock)
    assert config.static_spot_still_fraction == 0.9 and config.static_spot_still_off_pitch_m == 0.5
    assert config.static_spot_split_neighbours is True
    strict = load_ball_track_config(still_lock, ["static_spot_still_fraction=0", "static_spot_still_off_pitch_m=none"])
    assert strict.static_spot_still_fraction == 0.0 and strict.static_spot_still_off_pitch_m is None
    margin = load_ball_track_config(None, ["static_spot_still_off_pitch_m=1.5"]).static_spot_still_off_pitch_m
    assert margin == 1.5 and isinstance(margin, float)
    path = tmp_path / "null.json"
    path.write_text(json.dumps({"static_spot_still_off_pitch_m": None}))
    assert load_ball_track_config(path).static_spot_still_off_pitch_m is None
