from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline.ball_tracking import (
    annotate_ball_projection_metadata,
    default_product_ball_track_config_path,
    fuse_ball_timelines,
    interpolate_ball_timeline,
    load_ball_track_config,
    prepare_ball_timeline_for_display,
    sanitise_ball_timeline,
)
from product_pipeline.io_models import FieldSpec


def test_integrated_ball_config_defaults_to_promoted_static_spots_field_of_play() -> None:
    config_path = default_product_ball_track_config_path()
    config = load_ball_track_config()

    assert (
        config_path.name == "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json"
    )
    assert config_path.is_file()
    assert config.tile_rows == 4
    assert config.tile_cols == 8
    assert config.full_frame_tile_rows == 4
    assert config.full_frame_tile_cols == 4
    assert config.exit_gate_enabled is True
    # ADR-0010: a 30 s static object is never the ball, and broad searches stay on the pitch.
    assert config.static_spot_memory_enabled is True
    assert config.static_spot_min_frames == 900
    assert config.static_spot_retroactive_drop is True
    assert config.static_spot_require_competitor is False
    assert config.field_of_play_filter_enabled is True
    assert config.field_of_play_margin_m == 3.0
    assert config.static_spot_still_fraction == 0.0  # the strict still rule stays the product's


def test_still_lock_config_is_the_promoted_one_with_the_mostly_still_rule_off_the_pitch() -> None:
    from dataclasses import asdict

    promoted = load_ball_track_config()
    path = default_product_ball_track_config_path().with_name(
        "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.still_lock.json"
    )
    still_lock = load_ball_track_config(path)

    differs = {k: v for k, v in asdict(still_lock).items() if asdict(promoted)[k] != v}
    assert differs == {"static_spot_still_fraction": 0.9, "static_spot_still_off_pitch_m": 0.5}


def test_still_lock_split_config_is_the_still_lock_one_with_neighbours_split() -> None:
    from dataclasses import asdict

    configs = default_product_ball_track_config_path().parent
    still_lock = load_ball_track_config(
        configs / "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.still_lock.json"
    )
    split = load_ball_track_config(
        configs
        / "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.still_lock_split.json"
    )

    differs = {k: v for k, v in asdict(split).items() if asdict(still_lock)[k] != v}
    assert differs == {"static_spot_split_neighbours": True}
    assert load_ball_track_config().static_spot_split_neighbours is False


def test_proposer_still_lock_config_combines_both_candidates() -> None:
    from dataclasses import asdict

    promoted = load_ball_track_config()
    path = default_product_ball_track_config_path().with_name(
        "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.proposer_still_lock.json"
    )
    combined = load_ball_track_config(path)

    differs = {k: v for k, v in asdict(combined).items() if asdict(promoted)[k] != v}
    assert differs == {
        "static_spot_still_fraction": 0.9,
        "static_spot_still_off_pitch_m": 0.5,
        "proposer_enabled": True,
        "proposer_top_k": 7,
    }
    assert combined.proposer_min_score == 0.05
    assert combined.proposer_full_sweep_interval == 15
    assert combined.proposer_track_tile is True


def test_tile_model_routes_small_batches_and_single_tile_without_padding_to_8() -> None:
    from product_pipeline.ball_track_manager_v2 import RFDETRRoiBallDetector

    det = RFDETRRoiBallDetector.__new__(RFDETRRoiBallDetector)
    det._model = "m1"
    det._batch_model = "m32"
    det._batch_size = 32
    det._tile_models = {2: "m2", 4: "m4", 8: "m8", 16: "m16", 24: "m24", 32: "m32"}

    assert det._tile_model(1) == ("m1", 1)
    assert det._tile_model(2) == ("m2", 2)
    assert det._tile_model(3) == ("m4", 4)
    assert det._tile_model(4) == ("m4", 4)
    assert det._tile_model(5) == ("m8", 8)
    assert det._tile_model(9) == ("m16", 16)


def test_run_game_and_job_worker_accept_ball_proposer_flag() -> None:
    from product_pipeline.job_worker import _settings_to_cli_args
    from product_pipeline.run_game import build_parser

    cli = _settings_to_cli_args({"ball_proposer": "/models/ball-proposer-v2.pt"})
    assert cli == ["--ball-proposer", "/models/ball-proposer-v2.pt"]

    args = build_parser().parse_args(
        [
            "--left-video",
            "l.mp4",
            "--right-video",
            "r.mp4",
            "--calibration-points",
            "cal.yaml",
            "--field-spec",
            "field.yaml",
            "--output-dir",
            "out",
            "--ball-proposer",
            "/models/ball-proposer-v2.pt",
        ]
    )
    assert str(args.ball_proposer) == "/models/ball-proposer-v2.pt"


def test_fuse_picks_higher_confidence():
    left = {
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [10, 10],
                "score": 0.8,
                "source": "detection",
                "mode": "visible",
            },
            {"frame_index": 1, "camera_id": "left", "ball_detected": False},
        ],
    }
    right = {
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "right",
                "ball_detected": True,
                "ball_xy_m": [11, 11],
                "score": 0.9,
                "source": "detection",
                "mode": "visible",
            },
            {
                "frame_index": 1,
                "camera_id": "right",
                "ball_detected": True,
                "ball_xy_m": [11.5, 11.5],
                "score": 0.7,
                "source": "detection",
                "mode": "visible",
            },
        ],
    }

    timeline = fuse_ball_timelines(
        left_ball=left,
        right_ball=right,
        alignment_left_start=0,
        alignment_right_start=0,
        aligned_frames=2,
        fuse_agreeing_detections=False,
    )

    assert len(timeline) == 2
    # Frame 0: right has higher score (0.9 > 0.8)
    assert timeline[0]["ball_detected"] is True
    assert timeline[0]["ball_xy_m"] == [11, 11]
    assert timeline[0]["camera_id"] == "right"
    # Frame 1: only right detected
    assert timeline[1]["ball_detected"] is True
    assert timeline[1]["camera_id"] == "right"


def test_fuse_preserves_winning_camera_raw_pixel_metadata():
    left = {
        "frames": [
            {
                "frame_index": 4,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [10, 10],
                "score": 0.8,
                "source": "detection",
                "center_px": [100, 200],
                "raw_center_px": [100, 200],
                "projection_input_px": [98, 198],
                "projection_undistort_mode": "fisheye",
                "bbox_xyxy": [90, 190, 110, 210],
                "track_id": 100001,
            }
        ],
    }
    right = {"frames": [{"frame_index": 4, "camera_id": "right", "ball_detected": False}]}

    timeline = fuse_ball_timelines(
        left_ball=left,
        right_ball=right,
        alignment_left_start=4,
        alignment_right_start=4,
        aligned_frames=1,
    )

    assert timeline[0]["ball_detected"] is True
    assert timeline[0]["camera_id"] == "left"
    assert timeline[0]["camera_frame_index"] == 4
    assert timeline[0]["raw_center_px"] == [100, 200]
    assert timeline[0]["projection_input_px"] == [98, 198]
    assert timeline[0]["projection_undistort_mode"] == "fisheye"
    assert timeline[0]["bbox_xyxy"] == [90, 190, 110, 210]
    assert timeline[0]["track_id"] == 100001


def test_fuse_no_detection():
    left = {"frames": [{"frame_index": 0, "camera_id": "left", "ball_detected": False}]}
    right = {"frames": [{"frame_index": 0, "camera_id": "right", "ball_detected": False}]}

    timeline = fuse_ball_timelines(
        left_ball=left,
        right_ball=right,
        alignment_left_start=0,
        alignment_right_start=0,
        aligned_frames=1,
    )

    assert len(timeline) == 1
    assert timeline[0]["ball_detected"] is False


def test_fuse_with_offset():
    left = {
        "frames": [
            {
                "frame_index": 5,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [10, 10],
                "score": 0.8,
                "source": "detection",
                "mode": "visible",
            },
        ],
    }
    right = {
        "frames": [
            {
                "frame_index": 10,
                "camera_id": "right",
                "ball_detected": True,
                "ball_xy_m": [11, 11],
                "score": 0.7,
                "source": "detection",
                "mode": "visible",
            },
        ],
    }

    timeline = fuse_ball_timelines(
        left_ball=left,
        right_ball=right,
        alignment_left_start=5,
        alignment_right_start=10,
        aligned_frames=1,
        fuse_agreeing_detections=False,
    )

    assert len(timeline) == 1
    assert timeline[0]["ball_detected"] is True
    # Left has higher score
    assert timeline[0]["camera_id"] == "left"


def test_consistency_fusion_recovers_real_ball_over_higher_score_ghost():
    """Naive 'higher score wins' grabs a far ghost (then the velocity gate drops it),
    losing the ball even though the other camera had it. Consistency keeps the real ball."""
    left = {
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [10.0, 10.0],
                "score": 0.8,
                "source": "detection",
            },
            {
                "frame_index": 1,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [10.8, 10.0],
                "score": 0.6,
                "source": "detection",
            },
        ]
    }
    right = {
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "right",
                "ball_detected": True,
                "ball_xy_m": [10.0, 10.0],
                "score": 0.7,
                "source": "detection",
            },
            {
                "frame_index": 1,
                "camera_id": "right",
                "ball_detected": True,
                "ball_xy_m": [25.0, 25.0],
                "score": 0.95,
                "source": "detection",
            },
        ]
    }
    kw = dict(left_ball=left, right_ball=right, alignment_left_start=0, alignment_right_start=0, aligned_frames=2)

    naive = fuse_ball_timelines(**kw)
    assert naive[1]["ball_detected"] is False  # ghost grabbed, then velocity-rejected -> ball lost

    fixed = fuse_ball_timelines(**kw, cross_camera_consistency=True)
    assert fixed[1]["ball_detected"] is True
    assert fixed[1]["camera_id"] == "left"
    assert fixed[1]["ball_xy_m"] == [10.8, 10.0]


def test_consistency_fusion_labels_agreeing_higher_score_choice():
    left = {
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [10.0, 10.0],
                "score": 0.8,
                "source": "detection",
            }
        ]
    }
    right = {
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "right",
                "ball_detected": True,
                "ball_xy_m": [10.5, 10.0],
                "score": 0.9,
                "source": "detection",
            }
        ]
    }

    timeline = fuse_ball_timelines(
        left,
        right,
        0,
        0,
        1,
        cross_camera_consistency=True,
        interpolate_max_gap=0,
        fuse_agreeing_detections=False,
    )

    assert timeline[0]["camera_id"] == "right"
    assert timeline[0]["fusion_decision"] == "higher_score_agreement"


def test_fuse_pick_consistent_unit():
    import numpy as np
    from product_pipeline.ball_tracking import _fuse_pick_consistent

    L = {"camera_id": "left", "ball_xy_m": [10.0, 10.0], "score": 0.6}
    R_near = {"camera_id": "right", "ball_xy_m": [10.5, 10.0], "score": 0.9}
    R_far = {"camera_id": "right", "ball_xy_m": [25.0, 25.0], "score": 0.95}
    # positions agree -> higher score wins
    assert _fuse_pick_consistent(L, R_near, None, 1, 1.5, 2.0, 8)["camera_id"] == "right"
    # disagree + trajectory anchored near left -> left wins despite lower score
    assert _fuse_pick_consistent(L, R_far, np.array([10.0, 10.0]), 1, 1.5, 2.0, 8)["camera_id"] == "left"
    # disagree but no recent trajectory -> fall back to higher score
    assert _fuse_pick_consistent(L, R_far, None, 1, 1.5, 2.0, 8)["camera_id"] == "right"


def test_fuse_rejects_low_score_prediction_clamped_to_field_edge():
    left = {
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [36.8, 10.0],
                "score": 0.74,
                "source": "detection",
            },
            {
                "frame_index": 1,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [37.25, 10.4],
                "score": 0.22,
                "source": "prediction",
            },
        ]
    }
    right = {
        "frames": [
            {"frame_index": 0, "camera_id": "right", "ball_detected": False},
            {"frame_index": 1, "camera_id": "right", "ball_detected": False},
        ]
    }

    timeline = fuse_ball_timelines(
        left_ball=left,
        right_ball=right,
        alignment_left_start=0,
        alignment_right_start=0,
        aligned_frames=2,
        interpolate_max_gap=0,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
    )

    assert timeline[0]["ball_detected"] is True
    assert timeline[1]["ball_detected"] is False
    assert timeline[1]["source"] == "rejected_edge_prediction"


def test_interpolation_does_not_resurrect_rejected_edge_prediction():
    left = {
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [36.8, 10.0],
                "score": 0.74,
                "source": "detection",
            },
            {
                "frame_index": 1,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [37.25, 10.1],
                "score": 0.22,
                "source": "prediction",
            },
            {
                "frame_index": 2,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [36.9, 10.2],
                "score": 0.78,
                "source": "detection",
            },
        ]
    }
    right = {"frames": [{"frame_index": idx, "camera_id": "right", "ball_detected": False} for idx in range(3)]}

    timeline = fuse_ball_timelines(
        left_ball=left,
        right_ball=right,
        alignment_left_start=0,
        alignment_right_start=0,
        aligned_frames=3,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
    )

    assert timeline[0]["ball_detected"] is True
    assert timeline[1]["ball_detected"] is False
    assert timeline[1]["source"] == "rejected_edge_prediction"
    assert timeline[1]["source_before_rejection"] == "prediction"
    assert timeline[2]["ball_detected"] is True


def test_fuse_confidence_weights_agreeing_real_detections():
    left = {
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [10.0, 5.0],
                "score": 0.75,
                "source": "detection",
            }
        ]
    }
    right = {
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "right",
                "ball_detected": True,
                "ball_xy_m": [11.0, 5.0],
                "score": 0.25,
                "source": "detection",
            }
        ]
    }

    timeline = fuse_ball_timelines(
        left,
        right,
        0,
        0,
        1,
        interpolate_max_gap=0,
        fuse_agreeing_detections=True,
    )

    assert timeline[0]["ball_xy_m"] == [10.25, 5.0]
    assert timeline[0]["camera_id"] == "fused"
    assert timeline[0]["selected_camera_id"] == "left"
    assert timeline[0]["fusion_decision"] == "fused_agree"
    assert timeline[0]["camera_agreement_distance_m"] == 1.0


def test_fuse_does_not_average_a_detection_with_a_prediction():
    left = {
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [10.0, 5.0],
                "score": 0.8,
                "source": "detection",
            }
        ]
    }
    right = {
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "right",
                "ball_detected": True,
                "ball_xy_m": [10.5, 5.0],
                "score": 0.3,
                "source": "prediction",
            }
        ]
    }

    timeline = fuse_ball_timelines(
        left,
        right,
        0,
        0,
        1,
        interpolate_max_gap=0,
        fuse_agreeing_detections=True,
    )

    assert timeline[0]["ball_xy_m"] == [10.0, 5.0]
    assert timeline[0]["camera_id"] == "left"
    assert timeline[0]["fusion_decision"] == "higher_score_agreement"


def test_fuse_records_camera_disagreement_without_trajectory_guessing():
    left = {
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [10.0, 5.0],
                "score": 0.9,
                "source": "detection",
            }
        ]
    }
    right = {
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "right",
                "ball_detected": True,
                "ball_xy_m": [14.0, 5.0],
                "score": 0.8,
                "source": "detection",
            }
        ]
    }

    timeline = fuse_ball_timelines(
        left,
        right,
        0,
        0,
        1,
        interpolate_max_gap=0,
        fuse_agreeing_detections=True,
    )

    assert timeline[0]["camera_id"] == "left"
    assert timeline[0]["fusion_decision"] == "higher_score_disagreement"
    assert timeline[0]["camera_agreement_distance_m"] == 4.0


def test_rejected_measurement_keeps_audit_metadata_and_is_not_interpolated():
    raw = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [0.0, 1.0],
            "score": 0.8,
            "source": "detection",
            "camera_id": "left",
        },
        {
            "aligned_frame_index": 1,
            "ball_detected": True,
            "ball_xy_m": [10.0, 1.0],
            "score": 0.95,
            "source": "detection",
            "camera_id": "right",
            "fusion_decision": "higher_score_disagreement",
        },
        {
            "aligned_frame_index": 2,
            "ball_detected": True,
            "ball_xy_m": [0.2, 1.0],
            "score": 0.85,
            "source": "detection",
            "camera_id": "left",
        },
    ]

    sanitized = sanitise_ball_timeline(raw, fps=30.0, max_speed_mps=35.0)
    output = interpolate_ball_timeline(sanitized, max_gap=15, fps=30.0)

    assert output[1]["ball_detected"] is False
    assert output[1]["source"] == "rejected_velocity"
    assert output[1]["source_before_rejection"] == "detection"
    assert output[1]["score"] == 0.95
    assert output[1]["camera_id"] == "right"
    assert output[1]["fusion_decision"] == "higher_score_disagreement"
    assert output[1]["ball_xy_m"] == [10.0, 1.0]


def test_interpolation_requires_real_detection_endpoints():
    raw = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [0.0, 1.0],
            "score": 0.8,
            "source": "detection",
        },
        {"aligned_frame_index": 1, "ball_detected": False},
        {
            "aligned_frame_index": 2,
            "ball_detected": True,
            "ball_xy_m": [0.2, 1.0],
            "score": 0.5,
            "source": "prediction",
        },
    ]

    output = interpolate_ball_timeline(raw, max_gap=15, fps=30.0)

    assert output[1]["ball_detected"] is False


def test_fuse_keeps_legacy_positional_interpolation_argument():
    left = {
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [1.0, 1.0],
                "score": 0.8,
                "source": "detection",
            },
            {"frame_index": 1, "camera_id": "left", "ball_detected": False},
            {
                "frame_index": 2,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [1.2, 1.0],
                "score": 0.8,
                "source": "detection",
            },
        ]
    }
    right = {"frames": [{"frame_index": idx, "camera_id": "right", "ball_detected": False} for idx in range(3)]}

    # The sixth positional parameter has historically been interpolate_max_gap.
    timeline = fuse_ball_timelines(left, right, 0, 0, 3, 0)

    assert timeline[1]["ball_detected"] is False


def test_fuse_defaults_to_agreement_weighting_without_gap_interpolation():
    left = {
        "frames": [
            {
                "frame_index": idx,
                "camera_id": "left",
                "ball_detected": idx != 1,
                "ball_xy_m": [10.0 + idx, 5.0] if idx != 1 else None,
                "score": 0.8,
                "source": "detection" if idx != 1 else None,
            }
            for idx in range(3)
        ]
    }
    right = {
        "frames": [
            {
                "frame_index": idx,
                "camera_id": "right",
                "ball_detected": idx != 1,
                "ball_xy_m": [10.5 + idx, 5.0] if idx != 1 else None,
                "score": 0.6,
                "source": "detection" if idx != 1 else None,
            }
            for idx in range(3)
        ]
    }

    timeline = fuse_ball_timelines(left, right, 0, 0, 3)

    assert timeline[0]["camera_id"] == "fused"
    assert timeline[0]["fusion_decision"] == "fused_agree"
    assert timeline[1]["ball_detected"] is False
    assert timeline[1].get("source") != "interpolated"


def test_sanitizer_uses_supplied_fps_for_velocity_gate():
    raw = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [0.0, 1.0],
            "source": "detection",
        },
        {
            "aligned_frame_index": 1,
            "ball_detected": True,
            "ball_xy_m": [2.0, 1.0],
            "source": "detection",
        },
    ]

    at_10_fps = sanitise_ball_timeline(raw, fps=10.0, max_speed_mps=35.0)
    at_30_fps = sanitise_ball_timeline(raw, fps=30.0, max_speed_mps=35.0)

    assert at_10_fps[1]["ball_detected"] is True
    assert at_30_fps[1]["ball_detected"] is False
    assert at_30_fps[1]["source"] == "rejected_velocity"


def test_annotate_projection_metadata_backfills_unclamped_saved_tracks():
    saved = {
        "camera_id": "left",
        "frames": [
            {
                "frame_index": 0,
                "camera_id": "left",
                "ball_detected": True,
                "ball_xy_m": [10.0, 0.0],
                "projection_input_px": [12.0, -2.0],
                "score": 0.8,
            }
        ],
    }
    original = copy.deepcopy(saved)

    enriched = annotate_ball_projection_metadata(
        saved,
        np.eye(3, dtype=np.float64),
        FieldSpec(length_m=10.0, width_m=8.0),
    )

    assert saved == original
    assert enriched["frames"][0]["ball_xy_m"] == [10.0, 0.0]
    assert enriched["frames"][0]["ball_xy_m_unclamped"] == [12.0, -2.0]
    assert enriched["frames"][0]["projection_clamped"] is True
    assert np.isclose(
        enriched["frames"][0]["projection_clamp_distance_m"],
        np.sqrt(8.0),
    )


def test_display_timeline_is_zero_lag_for_constant_velocity_and_does_not_mutate():
    raw = [
        {
            "aligned_frame_index": i,
            "ball_detected": True,
            "ball_xy_m": [2.0 + 0.25 * i, 5.0],
            "score": 0.8,
            "source": "detection",
            "camera_id": "left",
        }
        for i in range(7)
    ]
    original = copy.deepcopy(raw)

    output, stats = prepare_ball_timeline_for_display(
        raw,
        fps=30.0,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
    )

    assert raw == original
    assert [row["ball_xy_m"] for row in output] == [row["ball_xy_m"] for row in raw]
    assert stats["display_displacement_max_m"] == 0.0
    assert stats["trail_segment_count"] == 1


def test_display_timeline_smooths_jitter_without_bridging_uncertainty():
    y_values = [5.0, 5.0, 5.4, 5.0, 5.0, 4.6, 5.0]
    raw = [
        {
            "aligned_frame_index": i,
            "ball_detected": True,
            "ball_xy_m": [2.0 + 0.2 * i, y_m],
            "score": 0.8,
            "source": "detection",
            "camera_id": "left",
        }
        for i, y_m in enumerate(y_values)
    ]

    output, stats = prepare_ball_timeline_for_display(
        raw,
        fps=30.0,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
    )

    raw_y_range = max(y_values) - min(y_values)
    display_y = [row["ball_xy_m"][1] for row in output]
    assert max(display_y) - min(display_y) < raw_y_range
    assert stats["smoothed_frames"] > 0
    assert stats["display_displacement_p95_m"] < 0.5


def test_display_timeline_drops_estimates_and_breaks_at_uncertain_edge():
    raw = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [3.0, 5.0],
            "score": 0.8,
            "source": "detection",
            "camera_id": "left",
        },
        {
            "aligned_frame_index": 1,
            "ball_detected": True,
            "ball_xy_m": [3.2, 5.0],
            "score": 0.4,
            "source": "prediction",
            "camera_id": "left",
        },
        {
            "aligned_frame_index": 2,
            "ball_detected": True,
            "ball_xy_m": [0.0, 5.0],
            "score": 0.9,
            "source": "detection",
            "camera_id": "left",
            "projection_clamped": True,
            "projection_clamp_distance_m": 0.2,
        },
        {
            "aligned_frame_index": 3,
            "ball_detected": True,
            "ball_xy_m": [3.6, 5.0],
            "score": 0.8,
            "source": "detection",
            "camera_id": "left",
        },
    ]

    output, stats = prepare_ball_timeline_for_display(
        raw,
        fps=30.0,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
    )

    assert output[1]["ball_detected"] is False
    assert output[1]["display_rejection_reason"] == "prediction"
    assert output[2]["ball_detected"] is True
    assert output[2]["display_trust"] == "uncertain_edge"
    assert output[2]["display_trail_eligible"] is False
    assert output[2]["display_trail_reset"] is True
    assert output[3]["display_trail_reset"] is True
    assert output[3]["display_trail_reset_reason"] == "gap"
    assert output[0]["display_segment_id"] != output[3]["display_segment_id"]
    assert stats["rejected_prediction_frames"] == 1
    assert stats["uncertain_edge_frames"] == 1


def test_display_timeline_marks_camera_disagreement_uncertain():
    raw = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [10.0, 5.0],
            "score": 0.9,
            "source": "detection",
            "camera_id": "left",
            "camera_agreement_distance_m": 4.0,
        }
    ]

    output, stats = prepare_ball_timeline_for_display(
        raw,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
    )

    assert output[0]["ball_detected"] is True
    assert output[0]["display_trust"] == "uncertain_camera_disagreement"
    assert output[0]["display_trail_eligible"] is False
    assert stats["uncertain_disagreement_frames"] == 1


def test_display_timeline_hides_excessively_clamped_projection():
    raw = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [0.0, 5.0],
            "score": 0.95,
            "source": "detection",
            "camera_id": "left",
            "projection_clamped": True,
            "projection_clamp_distance_m": 1.2,
        }
    ]

    output, stats = prepare_ball_timeline_for_display(
        raw,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
    )

    assert output[0]["ball_detected"] is False
    assert output[0]["display_rejection_reason"] == "projection_clamp"
    assert stats["rejected_projection_clamp_frames"] == 1
