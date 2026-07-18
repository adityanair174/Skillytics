from __future__ import annotations

import json
from pathlib import Path

import yaml

from product_pipeline.report_export import export_output_bundle


def test_default_config_enables_trust_aware_ball_display() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "pipeline.default.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["ball_fusion"] == {
        "interpolate_max_gap_frames": 0,
        "fuse_agreeing_detections": True,
        "agreement_tolerance_m": 1.5,
        "max_speed_mps": 35.0,
        "max_projection_clamp_distance_m": 0.75,
    }
    assert config["ball_display"] == {
        "trail_frames": 15,
        "smoothing_passes": 2,
        "max_speed_mps": 35.0,
        "camera_switch_reset_speed_mps": 20.0,
        "camera_disagreement_max_m": 1.5,
        "max_projection_clamp_distance_m": 0.75,
        "edge_score_min": 0.5,
    }


def test_export_output_bundle_writes_optional_ball_display_timeline(tmp_path: Path) -> None:
    display_timeline = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [4.0, 5.0],
            "display_trail_eligible": True,
        }
    ]
    manifest: dict = {}

    outputs = export_output_bundle(
        output_dir=tmp_path,
        left_detections={},
        right_detections={},
        global_track_map=[],
        global_timeline={"frames": []},
        player_metrics=[{"global_player_id": 1}],
        field_map_timeline=None,
        field_map_overlay_path=None,
        manifest=manifest,
        ball_display_timeline=display_timeline,
    )

    display_path = tmp_path / "ball_timeline_display.json"
    assert json.loads(display_path.read_text(encoding="utf-8")) == display_timeline
    assert manifest["outputs"]["ball_timeline_display_json"] == str(display_path)
    assert outputs["ball_timeline_display.json"] == str(display_path)
