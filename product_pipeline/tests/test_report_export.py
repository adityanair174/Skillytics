from __future__ import annotations

import json
from pathlib import Path

import product_pipeline.report_export as report_export
import pytest
import yaml
from product_pipeline.report_export import export_output_bundle


def _post_game_report(*, sharing_allowed: bool) -> dict:
    return {
        "report_scope": {
            "sharing_allowed": sharing_allowed,
            "reason_codes": ([] if sharing_allowed else ["prototype_contract_not_customer_export"]),
        }
    }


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


def test_export_output_bundle_writes_filtered_and_raw_ball_track_artifacts(tmp_path: Path) -> None:
    raw_left = {
        "camera_id": "left",
        "frames": [{"frame_index": 0, "ball_detected": True, "source": "detection"}],
    }
    raw_right = {
        "camera_id": "right",
        "frames": [{"frame_index": 0, "ball_detected": True, "source": "detection"}],
    }
    filtered_left = {
        "camera_id": "left",
        "frames": [
            {
                "frame_index": 0,
                "ball_detected": False,
                "source": "rejected_static_object",
            }
        ],
    }
    filtered_right = dict(raw_right)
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
        ball_camera_tracks={"left": filtered_left, "right": filtered_right},
        ball_camera_tracks_raw={"left": raw_left, "right": raw_right},
    )

    assert json.loads((tmp_path / "ball_tracks_left.json").read_text()) == filtered_left
    assert json.loads((tmp_path / "ball_tracks_left_raw.json").read_text()) == raw_left
    assert manifest["outputs"]["ball_tracks_left_json"].endswith("ball_tracks_left.json")
    assert manifest["outputs"]["ball_tracks_left_raw_json"].endswith("ball_tracks_left_raw.json")
    assert outputs["ball_tracks_right.json"].endswith("ball_tracks_right.json")
    assert outputs["ball_tracks_right_raw.json"].endswith("ball_tracks_right_raw.json")


def test_export_output_bundle_denies_customer_artifacts_but_keeps_operator_outputs(tmp_path: Path) -> None:
    manifest: dict = {}
    report = _post_game_report(sharing_allowed=False)

    outputs = export_output_bundle(
        output_dir=tmp_path,
        left_detections={},
        right_detections={},
        global_track_map=[],
        global_timeline={"frames": []},
        player_metrics=[],
        field_map_timeline=None,
        field_map_overlay_path=None,
        manifest=manifest,
        post_game_report=report,
    )

    report_path = tmp_path / "post_game_report.json"
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert manifest["outputs"]["post_game_report_json"] == str(report_path)
    assert outputs["post_game_report.json"] == str(report_path)
    assert manifest["artifact_access"] == {
        "policy_version": "artifact_access/1.0.0",
        "default_scope": "operator_only",
        "operator_artifacts": manifest["outputs"],
        "customer_artifacts": {},
        "sharing_allowed": False,
        "reason_codes": ["prototype_contract_not_customer_export"],
    }


def test_export_output_bundle_shareable_report_only_allows_report_json(tmp_path: Path) -> None:
    manifest: dict = {}
    report = _post_game_report(sharing_allowed=True)
    analytics_manifest = tmp_path / "analytics_visuals" / "analytics_visuals_manifest.json"

    export_output_bundle(
        output_dir=tmp_path,
        left_detections={},
        right_detections={},
        global_track_map=[],
        global_timeline={"frames": []},
        player_metrics=[],
        field_map_timeline={"frames": []},
        field_map_overlay_path=tmp_path / "field_map_overlay.mp4",
        manifest=manifest,
        analytics_visuals={
            "directory": str(analytics_manifest.parent),
            "manifest_path": str(analytics_manifest),
        },
        post_game_report=report,
    )

    access = manifest["artifact_access"]
    assert access["sharing_allowed"] is True
    assert access["reason_codes"] == []
    assert access["customer_artifacts"] == {"post_game_report_json": str(tmp_path / "post_game_report.json")}
    assert "field_map_timeline_json" in access["operator_artifacts"]
    assert "analytics_visuals_manifest_json" in access["operator_artifacts"]


def test_export_output_bundle_persists_post_game_report_once(tmp_path: Path, monkeypatch) -> None:
    report = _post_game_report(sharing_allowed=False)
    report_writes: list[Path] = []
    original_write_json = report_export._write_json

    def recording_write_json(path: Path, data: object) -> None:
        if path.name == "post_game_report.json":
            report_writes.append(path)
        original_write_json(path, data)

    monkeypatch.setattr(report_export, "_write_json", recording_write_json)

    report_export.export_output_bundle(
        output_dir=tmp_path,
        left_detections={},
        right_detections={},
        global_track_map=[],
        global_timeline={"frames": []},
        player_metrics=[],
        field_map_timeline=None,
        field_map_overlay_path=None,
        manifest={},
        post_game_report=report,
    )

    assert report_writes == [tmp_path / "post_game_report.json"]


def test_mark_output_bundle_updating_denies_customer_access_atomically(tmp_path: Path) -> None:
    manifest = {
        "outputs": {
            "post_game_report_json": str(tmp_path / "post_game_report.json"),
            "player_metrics_json": str(tmp_path / "player_metrics.json"),
        },
        "artifact_access": {
            "sharing_allowed": True,
            "customer_artifacts": {"post_game_report_json": str(tmp_path / "post_game_report.json")},
        },
    }

    report_export.mark_output_bundle_updating(tmp_path, manifest)

    persisted = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert persisted["artifact_access"] == manifest["artifact_access"]
    assert persisted["artifact_access"]["sharing_allowed"] is False
    assert persisted["artifact_access"]["customer_artifacts"] == {}
    assert persisted["artifact_access"]["reason_codes"] == ["bundle_update_in_progress"]
    assert persisted["artifact_access"]["operator_artifacts"] == manifest["outputs"]
    assert list(tmp_path.glob(".run_manifest.json.*.tmp")) == []


def test_failed_rerun_export_leaves_the_deny_first_manifest(tmp_path: Path, monkeypatch) -> None:
    old_report = _post_game_report(sharing_allowed=True)
    (tmp_path / "post_game_report.json").write_text(json.dumps(old_report), encoding="utf-8")
    manifest = {
        "outputs": {"post_game_report_json": str(tmp_path / "post_game_report.json")},
        "artifact_access": {
            "sharing_allowed": True,
            "customer_artifacts": {"post_game_report_json": str(tmp_path / "post_game_report.json")},
        },
    }
    report_export.mark_output_bundle_updating(tmp_path, manifest)

    replacement_report = _post_game_report(sharing_allowed=False)
    original_write_json = report_export._write_json

    def fail_after_report(path: Path, data: object) -> None:
        if path.name == "detections_left_tracks.json":
            raise OSError("injected bundle-write failure")
        original_write_json(path, data)

    monkeypatch.setattr(report_export, "_write_json", fail_after_report)

    with pytest.raises(OSError, match="injected bundle-write failure"):
        report_export.export_output_bundle(
            output_dir=tmp_path,
            left_detections={},
            right_detections={},
            global_track_map=[],
            global_timeline={"frames": []},
            player_metrics=[],
            field_map_timeline=None,
            field_map_overlay_path=None,
            manifest=manifest,
            post_game_report=replacement_report,
        )

    persisted = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert persisted["artifact_access"]["sharing_allowed"] is False
    assert persisted["artifact_access"]["reason_codes"] == ["bundle_update_in_progress"]
    assert json.loads((tmp_path / "post_game_report.json").read_text(encoding="utf-8")) == replacement_report
