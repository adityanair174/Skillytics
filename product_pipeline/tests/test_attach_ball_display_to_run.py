from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from product_pipeline import attach_ball_display_to_run as attach


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _build_saved_run(tmp_path: Path) -> tuple[Path, Path]:
    run_dir = tmp_path / "validated_run"
    run_dir.mkdir()
    left_video = tmp_path / "left.mp4"
    right_video = tmp_path / "right.mp4"
    left_video.write_bytes(b"left-video")
    right_video.write_bytes(b"right-video")
    _write_json(
        run_dir / "run_manifest.json",
        {
            "inputs": {
                "left_video": str(left_video),
                "right_video": str(right_video),
            },
            "alignment": {
                "left_start_frame": 0,
                "right_start_frame": 0,
                "aligned_frames": 3,
                "right_offset_frames": 0,
            },
            "field": {"length_m": 37.25, "width_m": 27.75},
            "settings": {
                "max_speed_mps": 9.0,
                "field_map_bridge_max_gap_frames": 2,
                "field_map_display_max_speed_mps": 12.0,
                "field_map_display_smoothing_alpha": 0.3,
                "field_map_display_smoothing_zero_lag": False,
                "field_map_display_hold_frames": 4,
                "field_map_display_fade_frames": 6,
                "field_map_trail_frames": 8,
                "field_map_pixels_per_meter": 20.0,
                "field_map_pitch_style": "claude_dark",
                "field_map_render_style": "product",
                "review_combo_width": 1000,
                "review_combo_top_row_height": 300,
                "review_combo_minimap_height": 400,
                "ball_display": {"trail_frames": 7, "max_speed_mps": 31.0},
            },
            "field_map": {
                "fps": 25.0,
                "render_projection_qualities": ["exact", "degraded"],
                "render_trust_states": ["single_camera_exact", "degraded"],
                "bridge": {
                    "max_gap_frames": 2,
                    "max_bridge_speed_mps": 12.0,
                    "bridged_gap_count": 1,
                    "bridged_entry_count": 1,
                    "gaps_skipped_speed": 0,
                },
            },
            "identity": {"mode": "reid", "global_id_count": 1},
        },
    )
    field_frames = [
        {
            "aligned_frame_index": 0,
            "players": [
                {
                    "global_player_id": 7,
                    "x_m": 1.0,
                    "y_m": 1.0,
                    "projection_quality": "exact",
                    "trust_state": "single_camera_exact",
                }
            ],
        },
        {"aligned_frame_index": 1, "players": []},
        {
            "aligned_frame_index": 2,
            "players": [
                {
                    "global_player_id": 7,
                    "x_m": 1.2,
                    "y_m": 1.0,
                    "projection_quality": "degraded",
                    "trust_state": "degraded",
                }
            ],
        },
    ]
    _write_json(run_dir / "field_map_timeline.json", {"frames": field_frames})
    detections = {
        "video_meta": {"fps": 25.0},
        "frames": [{"tracks": []}, {"tracks": []}, {"tracks": []}],
    }
    _write_json(run_dir / "detections_left_tracks.json", detections)
    _write_json(run_dir / "detections_right_tracks.json", detections)

    ball_path = tmp_path / "ball_timeline_display.json"
    _write_json(
        ball_path,
        [
            {
                "aligned_frame_index": 0,
                "ball_detected": True,
                "ball_xy_m": [2.0, 3.0],
                "display_trail_eligible": True,
                "display_trust": "trusted_single_camera",
            },
            {"aligned_frame_index": 1, "ball_detected": False},
            {
                "aligned_frame_index": 2,
                "ball_detected": True,
                "ball_xy_m": [2.2, 3.0],
                "display_trail_eligible": False,
                "display_trust": "uncertain_edge",
            },
        ],
    )
    return run_dir, ball_path


def _mock_video_exports(monkeypatch: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    field_capture: dict[str, Any] = {}
    review_capture: dict[str, Any] = {}

    def fake_field_export(**kwargs: Any) -> dict[str, Any]:
        field_capture.update(kwargs)
        kwargs["out_path"].write_bytes(b"field-map-video")
        return {"path": str(kwargs["out_path"]), "frames": 3}

    def fake_review_export(**kwargs: Any) -> dict[str, Any]:
        review_capture.update(kwargs)
        kwargs["out_path"].write_bytes(b"review-video")
        return {"path": str(kwargs["out_path"]), "frames": 3}

    monkeypatch.setattr(attach, "export_field_map_overlay", fake_field_export)
    monkeypatch.setattr(attach, "export_review_combo_overlay", fake_review_export)
    return field_capture, review_capture


def test_attaches_display_ball_with_recorded_product_render_settings(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    run_dir, ball_path = _build_saved_run(tmp_path)
    field_before = (run_dir / "field_map_timeline.json").read_bytes()
    manifest_before = (run_dir / "run_manifest.json").read_bytes()
    field_capture, review_capture = _mock_video_exports(monkeypatch)

    result = attach.attach_ball_display_to_run(
        run_dir=run_dir,
        ball_display_timeline_path=ball_path,
        output_dir=tmp_path / "attachments",
        suffix="phase2i",
    )

    assert result["identity_recomputed"] is False
    assert result["analytics_recomputed"] is False
    assert result["source_identity_summary"]["mode"] == "reid"
    assert result["bridge"]["matches_recorded_manifest"] is True
    assert result["ball_display_counts"] == {
        "detected_frames": 2,
        "trusted_trail_frames": 1,
        "uncertain_frames": 1,
    }
    assert field_capture["fps"] == 25.0
    assert field_capture["trail_frames"] == 8
    assert field_capture["ball_trail_frames"] == 7
    assert field_capture["ball_display_max_speed_mps"] == 31.0
    assert field_capture["display_hold_frames"] == 4
    assert field_capture["display_fade_frames"] == 6
    assert field_capture["allowed_projection_qualities"] == {"exact", "degraded"}
    assert field_capture["allowed_trust_states"] == {"single_camera_exact", "degraded"}
    assert len(field_capture["field_map_timeline"]["frames"][1]["players"]) == 1
    assert field_capture["field_map_timeline"]["frames"][1]["players"][0]["bridged"] is True
    assert field_capture["field_map_timeline"]["frames"][0]["players"][0]["x_m_raw"] == 1.0
    assert review_capture["field_map_video"].name == "field_map_overlay_phase2i.mp4"
    assert review_capture["output_width"] == 1000
    assert review_capture["top_row_height"] == 300
    assert review_capture["minimap_height"] == 400
    assert (run_dir / "field_map_timeline.json").read_bytes() == field_before
    assert (run_dir / "run_manifest.json").read_bytes() == manifest_before
    assert Path(result["outputs"]["attachment_manifest_json"]).is_file()


def test_refuses_to_overwrite_additive_attachment(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    run_dir, ball_path = _build_saved_run(tmp_path)
    _mock_video_exports(monkeypatch)
    output_dir = tmp_path / "attachments"
    output_dir.mkdir()
    existing = output_dir / "field_map_overlay_external_ball.mp4"
    existing.write_bytes(b"keep-me")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        attach.attach_ball_display_to_run(
            run_dir=run_dir,
            ball_display_timeline_path=ball_path,
            output_dir=output_dir,
        )

    assert existing.read_bytes() == b"keep-me"


def test_rejects_raw_or_misaligned_ball_timeline(tmp_path: Path) -> None:
    run_dir, ball_path = _build_saved_run(tmp_path)
    raw_rows = json.loads(ball_path.read_text(encoding="utf-8"))
    for row in raw_rows:
        row.pop("display_trail_eligible", None)
    _write_json(ball_path, raw_rows)

    with pytest.raises(ValueError, match="not display-ready"):
        attach.attach_ball_display_to_run(
            run_dir=run_dir,
            ball_display_timeline_path=ball_path,
            output_dir=tmp_path / "raw-rejected",
        )

    raw_rows[0]["display_trail_eligible"] = True
    raw_rows[2]["aligned_frame_index"] = 9
    _write_json(ball_path, raw_rows)
    with pytest.raises(ValueError, match="not frame-aligned"):
        attach.attach_ball_display_to_run(
            run_dir=run_dir,
            ball_display_timeline_path=ball_path,
            output_dir=tmp_path / "misaligned-rejected",
        )


def test_refuses_when_saved_timeline_no_longer_matches_recorded_bridge(
    tmp_path: Path,
) -> None:
    run_dir, ball_path = _build_saved_run(tmp_path)
    manifest_path = run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["field_map"]["bridge"]["bridged_entry_count"] = 99
    _write_json(manifest_path, manifest)

    with pytest.raises(ValueError, match="no longer reproduces the bridge statistics"):
        attach.attach_ball_display_to_run(
            run_dir=run_dir,
            ball_display_timeline_path=ball_path,
            output_dir=tmp_path / "bridge-mismatch",
        )


def test_main_returns_error_without_overwriting_canonical_videos(
    tmp_path: Path,
) -> None:
    run_dir, ball_path = _build_saved_run(tmp_path)
    canonical_map = run_dir / "field_map_overlay.mp4"
    canonical_combo = run_dir / "review_combo_overlay.mp4"
    canonical_map.write_bytes(b"canonical-map")
    canonical_combo.write_bytes(b"canonical-combo")

    assert (
        attach.main(
            [
                "--run-dir",
                str(run_dir),
                "--ball-display-timeline",
                str(ball_path),
                "--output-dir",
                str(run_dir),
                "--suffix",
                "bad suffix",
            ]
        )
        == 1
    )
    assert canonical_map.read_bytes() == b"canonical-map"
    assert canonical_combo.read_bytes() == b"canonical-combo"
