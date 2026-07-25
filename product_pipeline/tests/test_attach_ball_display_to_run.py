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


def _add_saved_team_inputs(tmp_path: Path, run_dir: Path) -> Path:
    manifest_path = run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["settings"]["team_detection"] = {
        "n_samples": 2,
        "goal_zone_depth_m": 6.0,
        "goalkeeper_window_frames": 2,
        "goalkeeper_min_window_dwell_ratio": 0.4,
        "goalkeeper_min_window_zone_frames": 1,
    }
    manifest["outputs"] = {
        "global_track_map_csv": str(run_dir / "global_track_map.csv"),
        "player_metrics_json": str(run_dir / "player_metrics.json"),
        "field_map_timeline_polished_json": str(
            run_dir / "field_map_timeline_polished.json"
        ),
    }
    _write_json(manifest_path, manifest)

    (run_dir / "global_track_map.csv").write_text(
        "global_player_id,left_track_id,right_track_id\n"
        "7,70,170\n"
        "8,80,180\n"
        "9,90,190\n",
        encoding="utf-8",
    )
    _write_json(
        run_dir / "player_metrics.json",
        [
            {"global_player_id": 7, "frames_seen": 3},
            {"global_player_id": 8, "frames_seen": 3},
            {"global_player_id": 9, "frames_seen": 3},
        ],
    )
    field_map = json.loads(
        (run_dir / "field_map_timeline.json").read_text(encoding="utf-8")
    )
    _write_json(run_dir / "field_map_timeline_polished.json", field_map)

    for filename, local_id in (
        ("detections_left_tracks.json", 70),
        ("detections_right_tracks.json", 170),
    ):
        payload = json.loads((run_dir / filename).read_text(encoding="utf-8"))
        for frame_index in (0, 2):
            payload["frames"][frame_index]["frame_index"] = frame_index
            payload["frames"][frame_index]["tracks"] = [
                {
                    "local_track_id": local_id,
                    "global_player_id": 7,
                    "class_name": "person",
                    "bbox_xyxy": [0.0, 0.0, 20.0, 40.0],
                    "score": 0.9,
                }
            ]
        _write_json(run_dir / filename, payload)

    team_seeds_path = tmp_path / "team_seeds.json"
    _write_json(
        team_seeds_path,
        {
            "match_label": "saved-run-test",
            "team_a_global_ids": [8],
            "team_b_global_ids": [9],
            "goalkeeper_global_ids": [7],
        },
    )
    return team_seeds_path


def _mock_video_exports(monkeypatch: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    field_capture: dict[str, Any] = {}
    review_capture: dict[str, Any] = {}

    def fake_field_export(**kwargs: Any) -> dict[str, Any]:
        field_capture.update(kwargs)
        kwargs["out_path"].write_bytes(b"field-map-video")
        return {
            "path": str(kwargs["out_path"]),
            "frames": 3,
            "render_style": "product",
            "team_legend": {
                "requested": True,
                "enabled": True,
                "roles": [
                    {
                        "team_id": "team_a",
                        "label": "Team A",
                        "color_bgr": [255, 120, 60],
                    },
                    {
                        "team_id": "team_b",
                        "label": "Team B",
                        "color_bgr": [60, 90, 255],
                    },
                ],
            },
        }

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


def test_seeded_team_mode_colors_copies_and_preserves_every_source(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    run_dir, ball_path = _build_saved_run(tmp_path)
    team_seeds_path = _add_saved_team_inputs(tmp_path, run_dir)
    team_seeds = json.loads(team_seeds_path.read_text(encoding="utf-8"))
    team_seeds["source_identity_mode"] = "reid"
    team_seeds["source_global_track_map_sha256"] = attach._sha256(
        run_dir / "global_track_map.csv"
    )
    _write_json(team_seeds_path, team_seeds)
    field_capture, review_capture = _mock_video_exports(monkeypatch)
    schedule = {
        "segments": {
            "left_goal": [{"gid": 7, "start": 0, "end": 1}],
            "right_goal": [],
        },
        "intervals_by_gid": {7: [(0, 1)]},
        "elected_frames_by_gid": {7: 1},
        "settings": {},
    }
    detect_capture: dict[str, Any] = {}

    def fake_schedule(*args: Any, **kwargs: Any) -> dict[str, Any]:
        assert args[0]["frames"][0]["players"][0]["global_player_id"] == 7
        assert args[1] == 37.25
        return schedule

    def fake_detect_teams(**kwargs: Any) -> dict[str, Any]:
        detect_capture.update(kwargs)
        assert kwargs["goalkeeper_schedule"] is schedule
        assert kwargs["global_track_map"][0] == {
            "global_player_id": 7,
            "left_track_id": 70,
            "right_track_id": 170,
        }
        return {
            "status": "ok",
            "method": "seeded_team_prototypes_v1",
            "team_map": {7: "goalkeeper", 8: "team_a", 9: "team_b"},
            "analytics_team_map": {8: "team_a", 9: "team_b"},
            "player_reports": {
                7: {
                    "team_id": "goalkeeper",
                    "base_team_id": "team_a",
                    "assignment_source": "gk_seed",
                    "margin": 0.7,
                    "is_core_player": True,
                },
                8: {
                    "team_id": "team_a",
                    "assignment_source": "seed",
                    "margin": 0.8,
                    "is_core_player": True,
                },
                9: {
                    "team_id": "team_b",
                    "assignment_source": "seed",
                    "margin": 0.9,
                    "is_core_player": True,
                },
            },
            "summary": {
                "assigned_team_a_count": 1,
                "assigned_team_b_count": 1,
                "goalkeeper_count": 1,
            },
            "warning_flags": [],
            "team_seeds_path": str(team_seeds_path),
            "goalkeeper_schedule": schedule,
        }

    monkeypatch.setattr(attach, "compute_goalkeeper_schedule", fake_schedule)
    monkeypatch.setattr(attach, "detect_teams", fake_detect_teams)
    guarded_sources = [
        run_dir / "run_manifest.json",
        run_dir / "field_map_timeline.json",
        run_dir / "field_map_timeline_polished.json",
        run_dir / "detections_left_tracks.json",
        run_dir / "detections_right_tracks.json",
        run_dir / "global_track_map.csv",
        run_dir / "player_metrics.json",
        Path(json.loads((run_dir / "run_manifest.json").read_text())["inputs"]["left_video"]),
        Path(json.loads((run_dir / "run_manifest.json").read_text())["inputs"]["right_video"]),
        ball_path,
        team_seeds_path,
    ]
    source_bytes_before = {path: path.read_bytes() for path in guarded_sources}

    result = attach.attach_ball_display_to_run(
        run_dir=run_dir,
        ball_display_timeline_path=ball_path,
        output_dir=tmp_path / "team-attachment",
        suffix="phase2i_team",
        team_seeds_path=team_seeds_path,
    )

    assert result["operation"].startswith(
        "attach_external_ball_display_with_seeded_team_render"
    )
    assert result["detection_recomputed"] is False
    assert result["identity_recomputed"] is False
    assert result["projection_recomputed"] is False
    assert result["metrics_recomputed"] is False
    assert result["analytics_recomputed"] is False
    assert result["team_identification_computed"] is True
    assert result["team_identification"]["seed_path"] == str(team_seeds_path)
    assert result["team_identification"]["goalkeeper_schedule_applied"] is True
    assert set(result["team_identification"]["source_input_hash_keys"]) == {
        "team_seeds",
        "global_track_map",
        "player_metrics",
        "field_map_timeline_polished",
    }
    assert set(result["source_hashes_sha256"]) == {
        "run_manifest",
        "field_map_timeline",
        "detections_left",
        "detections_right",
        "left_video",
        "right_video",
        "ball_display_timeline",
        "team_seeds",
        "global_track_map",
        "player_metrics",
        "field_map_timeline_polished",
    }
    assert detect_capture["team_seeds_path"] == team_seeds_path

    rendered_frames = field_capture["field_map_timeline"]["frames"]
    assert rendered_frames[0]["players"][0]["team_id"] == "goalkeeper"
    assert rendered_frames[1]["players"][0]["team_id"] == "team_a"
    assert rendered_frames[2]["players"][0]["team_id"] == "team_a"
    assert review_capture["left_detections"]["frames"][0]["tracks"][0][
        "team_id"
    ] == "goalkeeper"
    assert review_capture["left_detections"]["frames"][2]["tracks"][0][
        "team_id"
    ] == "team_a"

    team_output = Path(result["outputs"]["team_identification_json"])
    saved_team_result = json.loads(team_output.read_text(encoding="utf-8"))
    assert saved_team_result["status"] == "ok"
    assert saved_team_result["team_map"] == {
        "7": "goalkeeper",
        "8": "team_a",
        "9": "team_b",
    }
    assert {path: path.read_bytes() for path in guarded_sources} == source_bytes_before


@pytest.mark.parametrize(
    ("team_result", "error"),
    [
        ({"status": "skipped_no_team_seeds"}, "did not complete successfully"),
        (
            {
                "status": "ok",
                "team_map": {8: "team_a"},
                "player_reports": {},
            },
            "did not produce both outfield teams",
        ),
        (
            {
                "status": "ok",
                "team_map": {8: "team_a", 9: "team_b"},
                "player_reports": {
                    7: {"team_id": None, "is_core_player": True},
                    8: {"team_id": "team_a", "is_core_player": True},
                    9: {"team_id": "team_b", "is_core_player": True},
                },
            },
            "left core players unassigned",
        ),
        (
            {
                "status": "ok",
                "team_map": {8: "team_a", 9: "team_b"},
                "player_reports": {
                    8: {"team_id": "team_a", "is_core_player": True},
                    9: {"team_id": "team_b", "is_core_player": True},
                },
                "holdout": {"accuracy": 0.89},
            },
            "holdout accuracy is below 0.90",
        ),
        (
            {
                "status": "ok",
                "team_map": {8: "team_a", 9: "team_b"},
                "player_reports": {
                    8: {"team_id": "team_a", "is_core_player": True},
                    9: {"team_id": "team_b", "is_core_player": True},
                },
                "summary": {"active_goalkeeper_slot_count_max": 3},
            },
            "exceeded the two-goalkeeper render limit",
        ),
    ],
)
def test_seeded_team_mode_requires_success_and_both_teams(
    tmp_path: Path,
    monkeypatch: Any,
    team_result: dict[str, Any],
    error: str,
) -> None:
    run_dir, ball_path = _build_saved_run(tmp_path)
    team_seeds_path = _add_saved_team_inputs(tmp_path, run_dir)
    monkeypatch.setattr(attach, "detect_teams", lambda **_kwargs: team_result)

    with pytest.raises(ValueError, match=error):
        attach.attach_ball_display_to_run(
            run_dir=run_dir,
            ball_display_timeline_path=ball_path,
            output_dir=tmp_path / "rejected-team-attachment",
            team_seeds_path=team_seeds_path,
        )

    assert not list((tmp_path / "rejected-team-attachment").glob("*.mp4"))


def test_seeded_team_mode_rejects_missing_rendered_team_legend(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    run_dir, ball_path = _build_saved_run(tmp_path)
    team_seeds_path = _add_saved_team_inputs(tmp_path, run_dir)
    _field_capture, _review_capture = _mock_video_exports(monkeypatch)
    monkeypatch.setattr(
        attach,
        "detect_teams",
        lambda **_kwargs: {
            "status": "ok",
            "team_map": {7: "goalkeeper", 8: "team_a", 9: "team_b"},
            "player_reports": {
                7: {
                    "team_id": "goalkeeper",
                    "base_team_id": "team_a",
                    "is_core_player": True,
                },
                8: {"team_id": "team_a", "is_core_player": True},
                9: {"team_id": "team_b", "is_core_player": True},
            },
        },
    )

    def fake_field_export(**kwargs: Any) -> dict[str, Any]:
        kwargs["out_path"].write_bytes(b"field-map-video")
        return {
            "path": str(kwargs["out_path"]),
            "frames": 3,
            "render_style": "product",
            "team_legend": {
                "requested": True,
                "enabled": True,
                "roles": [{"team_id": "team_a", "color_bgr": [255, 120, 60]}],
            },
        }

    monkeypatch.setattr(attach, "export_field_map_overlay", fake_field_export)

    with pytest.raises(RuntimeError, match="legend is missing: team_b"):
        attach.attach_ball_display_to_run(
            run_dir=run_dir,
            ball_display_timeline_path=ball_path,
            output_dir=tmp_path / "missing-team-legend",
            team_seeds_path=team_seeds_path,
        )

    assert not (tmp_path / "missing-team-legend" / "field_map_overlay_external_ball.mp4").exists()


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("source_identity_mode", "geometry", "source_identity_mode"),
        (
            "source_global_track_map_sha256",
            "0" * 64,
            "source_global_track_map_sha256",
        ),
    ],
)
def test_seeded_team_mode_rejects_mismatched_optional_seed_provenance(
    tmp_path: Path,
    field: str,
    value: str,
    error: str,
) -> None:
    run_dir, ball_path = _build_saved_run(tmp_path)
    team_seeds_path = _add_saved_team_inputs(tmp_path, run_dir)
    seeds = json.loads(team_seeds_path.read_text(encoding="utf-8"))
    seeds[field] = value
    _write_json(team_seeds_path, seeds)

    with pytest.raises(ValueError, match=error):
        attach.attach_ball_display_to_run(
            run_dir=run_dir,
            ball_display_timeline_path=ball_path,
            output_dir=tmp_path / f"bad-{field}",
            team_seeds_path=team_seeds_path,
        )


def test_seeded_team_mode_rejects_stale_polished_timeline(tmp_path: Path) -> None:
    run_dir, ball_path = _build_saved_run(tmp_path)
    team_seeds_path = _add_saved_team_inputs(tmp_path, run_dir)
    polished_path = run_dir / "field_map_timeline_polished.json"
    polished = json.loads(polished_path.read_text(encoding="utf-8"))
    polished["frames"][1]["aligned_frame_index"] = 99
    _write_json(polished_path, polished)

    with pytest.raises(ValueError, match="polished field-map timeline is not frame-aligned"):
        attach.attach_ball_display_to_run(
            run_dir=run_dir,
            ball_display_timeline_path=ball_path,
            output_dir=tmp_path / "stale-polished",
            team_seeds_path=team_seeds_path,
        )


def test_seeded_team_mode_requires_recorded_keeper_settings(tmp_path: Path) -> None:
    run_dir, ball_path = _build_saved_run(tmp_path)
    team_seeds_path = _add_saved_team_inputs(tmp_path, run_dir)
    manifest_path = run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["settings"]["team_detection"]["goalkeeper_window_frames"]
    _write_json(manifest_path, manifest)

    with pytest.raises(ValueError, match="goalkeeper_window_frames"):
        attach.attach_ball_display_to_run(
            run_dir=run_dir,
            ball_display_timeline_path=ball_path,
            output_dir=tmp_path / "missing-keeper-setting",
            team_seeds_path=team_seeds_path,
        )


def test_seeded_team_hash_guard_covers_team_inputs(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    run_dir, ball_path = _build_saved_run(tmp_path)
    team_seeds_path = _add_saved_team_inputs(tmp_path, run_dir)
    _mock_video_exports(monkeypatch)
    monkeypatch.setattr(
        attach,
        "detect_teams",
        lambda **_kwargs: {
            "status": "ok",
            "method": "seeded_team_prototypes_v1",
            "team_map": {7: "team_a", 8: "team_a", 9: "team_b"},
            "analytics_team_map": {7: "team_a", 8: "team_a", 9: "team_b"},
            "player_reports": {
                7: {
                    "team_id": "team_a",
                    "assignment_source": "seed",
                    "margin": 0.8,
                    "is_core_player": True,
                },
                8: {
                    "team_id": "team_a",
                    "assignment_source": "seed",
                    "margin": 0.9,
                    "is_core_player": True,
                },
                9: {
                    "team_id": "team_b",
                    "assignment_source": "seed",
                    "margin": 0.9,
                    "is_core_player": True,
                },
            },
            "summary": {
                "assigned_team_a_count": 2,
                "assigned_team_b_count": 1,
            },
            "warning_flags": [],
        },
    )

    def mutating_review_export(**kwargs: Any) -> dict[str, Any]:
        team_seeds_path.write_text("{}", encoding="utf-8")
        kwargs["out_path"].write_bytes(b"review-video")
        return {"path": str(kwargs["out_path"]), "frames": 3}

    monkeypatch.setattr(attach, "export_review_combo_overlay", mutating_review_export)

    output_dir = tmp_path / "mutated-source-attachment"
    with pytest.raises(RuntimeError, match="team_seeds"):
        attach.attach_ball_display_to_run(
            run_dir=run_dir,
            ball_display_timeline_path=ball_path,
            output_dir=output_dir,
            team_seeds_path=team_seeds_path,
        )
    assert not list(output_dir.glob("*.mp4"))


def test_rejects_manifest_change_between_decode_and_input_snapshot(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    run_dir, ball_path = _build_saved_run(tmp_path)
    manifest_path = run_dir / "run_manifest.json"
    original_read_json = attach._read_json

    def mutating_read_json(path: Path) -> Any:
        payload = original_read_json(path)
        if path == manifest_path:
            manifest_path.write_text(
                manifest_path.read_text(encoding="utf-8") + "\n",
                encoding="utf-8",
            )
        return payload

    monkeypatch.setattr(attach, "_read_json", mutating_read_json)

    with pytest.raises(RuntimeError, match="run_manifest.json changed"):
        attach.attach_ball_display_to_run(
            run_dir=run_dir,
            ball_display_timeline_path=ball_path,
            output_dir=tmp_path / "manifest-race",
        )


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
