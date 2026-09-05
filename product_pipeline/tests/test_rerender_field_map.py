from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts import rerender_field_map


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_minimal_field_map(output_dir: Path) -> None:
    _write_json(
        output_dir / "field_map_timeline.json",
        {"frames": [{"aligned_frame_index": index, "players": []} for index in range(3)]},
    )


def _capture_export(monkeypatch: Any) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def fake_export(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"frames": len(kwargs["field_map_timeline"]["frames"])}

    monkeypatch.setattr(rerender_field_map, "export_field_map_overlay", fake_export)
    return captured


def test_default_rerender_prefers_saved_display_timeline_and_separates_trails(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    _write_minimal_field_map(tmp_path)
    _write_json(tmp_path / "run_manifest.json", {"field_map": {"fps": 30.0}})
    _write_json(
        tmp_path / "ball_timeline.json",
        [
            {
                "aligned_frame_index": 0,
                "ball_detected": True,
                "ball_xy_m": [99.0, 99.0],
                "source": "detection",
            }
        ],
    )
    saved_display = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [4.0, 5.0],
            "source": "detection",
            "display_trail_eligible": False,
            "display_trust": "uncertain_edge",
        }
    ]
    _write_json(tmp_path / "ball_timeline_display.json", saved_display)
    captured = _capture_export(monkeypatch)

    assert rerender_field_map.main(["--output-dir", str(tmp_path)]) == 0

    assert captured["ball_timeline"] == saved_display
    assert captured["trail_frames"] == 30
    assert captured["ball_trail_frames"] == 15
    assert captured["ball_display_max_speed_mps"] == 35.0
    assert captured["render_style"] == "product"
    assert captured["pitch_style"] == "claude_dark"


def test_explicit_raw_timeline_is_trust_filtered_with_recorded_manifest_settings(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    _write_minimal_field_map(tmp_path)
    _write_json(
        tmp_path / "run_manifest.json",
        {
            "field": {"length_m": 37.25, "width_m": 27.75},
            "field_map": {"fps": 30.0, "ball_trail_frames": 9},
            "ball_tracking": {
                "display": {
                    "smoothing_passes": 0,
                    "max_speed_mps": 7.0,
                    "camera_switch_reset_speed_mps": 6.0,
                    "camera_disagreement_max_m": 0.5,
                    "max_projection_clamp_distance_m": 0.25,
                    "edge_score_min": 0.9,
                }
            },
        },
    )
    # This default display artifact must lose to the explicit path below.
    _write_json(
        tmp_path / "ball_timeline_display.json",
        [{"aligned_frame_index": 0, "ball_detected": False}],
    )
    explicit_raw = tmp_path / "custom_raw_ball.json"
    _write_json(
        explicit_raw,
        [
            {
                "aligned_frame_index": 0,
                "ball_detected": True,
                "ball_xy_m": [5.0, 5.0],
                "score": 0.95,
                "source": "detection",
                "projection_clamp_distance_m": 0.3,
            },
            {
                "aligned_frame_index": 1,
                "ball_detected": True,
                "ball_xy_m": [5.1, 5.0],
                "score": 0.95,
                "source": "prediction",
            },
            {
                "aligned_frame_index": 2,
                "ball_detected": True,
                "ball_xy_m": [5.2, 5.0],
                "score": 0.95,
                "source": "detection",
            },
        ],
    )
    captured = _capture_export(monkeypatch)

    assert (
        rerender_field_map.main(
            [
                "--output-dir",
                str(tmp_path),
                "--ball-timeline-path",
                str(explicit_raw),
            ]
        )
        == 0
    )

    rendered_ball = captured["ball_timeline"]
    assert rendered_ball[0]["ball_detected"] is False
    assert rendered_ball[0]["display_rejection_reason"] == "projection_clamp"
    assert rendered_ball[1]["ball_detected"] is False
    assert rendered_ball[1]["display_rejection_reason"] == "prediction"
    assert rendered_ball[2]["ball_detected"] is True
    assert captured["ball_trail_frames"] == 9
    assert captured["ball_display_max_speed_mps"] == 7.0


def test_default_does_not_interpolate_raw_ball_gaps(tmp_path: Path) -> None:
    raw_path = tmp_path / "ball_timeline.json"
    _write_json(
        raw_path,
        [
            {
                "aligned_frame_index": 0,
                "ball_detected": True,
                "ball_xy_m": [5.0, 5.0],
                "score": 0.9,
                "source": "detection",
            },
            {"aligned_frame_index": 1, "ball_detected": False, "source": "none"},
            {
                "aligned_frame_index": 2,
                "ball_detected": True,
                "ball_xy_m": [5.2, 5.0],
                "score": 0.9,
                "source": "detection",
            },
        ],
    )

    default_timeline, _, _ = rerender_field_map._load_ball_timeline(
        out_dir=tmp_path,
        explicit_path=None,
        manifest={},
        fps=30.0,
        field_spec=rerender_field_map.FieldSpec(length_m=37.25, width_m=27.75),
    )
    assert default_timeline is not None
    assert default_timeline[1]["ball_detected"] is False

    interpolated, _, _ = rerender_field_map._load_ball_timeline(
        out_dir=tmp_path,
        explicit_path=None,
        manifest={},
        fps=30.0,
        field_spec=rerender_field_map.FieldSpec(length_m=37.25, width_m=27.75),
        interpolate_max_gap=1,
    )
    assert interpolated is not None
    assert interpolated[1]["ball_detected"] is True
    assert interpolated[1]["source"] == "interpolated"


def test_ball_display_setting_fallbacks_are_safe() -> None:
    settings = rerender_field_map._resolve_ball_display_settings(
        {
            "ball_tracking": {
                "display": {
                    "smoothing_passes": "invalid",
                    "max_speed_mps": None,
                    "camera_switch_reset_speed_mps": float("nan"),
                }
            }
        }
    )

    assert settings == rerender_field_map._BALL_DISPLAY_DEFAULTS
