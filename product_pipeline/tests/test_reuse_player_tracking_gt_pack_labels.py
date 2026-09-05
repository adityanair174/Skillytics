import json
from pathlib import Path

import pytest
from product_pipeline.research.reuse_player_tracking_gt_pack_labels import reuse_player_tracking_gt_pack_labels


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_reuse_player_tracking_gt_pack_labels_points_same_gt_to_candidate_run(tmp_path: Path):
    source_manifest_json = tmp_path / "source" / "manifest.json"
    candidate_run_dir = tmp_path / "candidate_run"
    gt_cam0 = tmp_path / "source" / "gt_labels" / "clip_cam0.gt.json"
    gt_cam1 = tmp_path / "source" / "gt_labels" / "clip_cam1.gt.json"
    _write_json(gt_cam0, {"frames": []})
    _write_json(gt_cam1, {"frames": []})
    _write_json(candidate_run_dir / "detections_left_tracks.json", {"frames": []})
    _write_json(candidate_run_dir / "detections_right_tracks.json", {"frames": []})
    _write_json(
        source_manifest_json,
        {
            "name": "player_tracking_gt_pack_player_tracking_v1",
            "benchmark_set": "player_tracking_v1",
            "candidate_id": "baseline",
            "clips": [
                {
                    "clip_id": "clip_cam0",
                    "camera": "cam0",
                    "side": "left",
                    "detections_json": "/old/detections_left_tracks.json",
                    "gt_json": str(gt_cam0),
                    "gt_eval_report_json": "/old/reports/clip_cam0.report.json",
                },
                {
                    "clip_id": "clip_cam1",
                    "camera": "cam1",
                    "detections_json": "/old/detections_right_tracks.json",
                    "gt_json": str(gt_cam1),
                    "gt_eval_report_json": "/old/reports/clip_cam1.report.json",
                },
            ],
        },
    )

    manifest = reuse_player_tracking_gt_pack_labels(
        source_manifest_json=source_manifest_json,
        out_dir=tmp_path / "candidate_pack",
        candidate_run_dir=candidate_run_dir,
        candidate_id="threshold_030_bytetrack_045",
        require_detections=True,
    )

    assert manifest["source_candidate_id"] == "baseline"
    assert manifest["candidate_id"] == "threshold_030_bytetrack_045"
    assert manifest["missing_detections"] == []
    assert manifest["clips"][0]["gt_json"] == str(gt_cam0)
    assert manifest["clips"][0]["source_detections_json"] == "/old/detections_left_tracks.json"
    assert manifest["clips"][0]["detections_json"] == str(candidate_run_dir / "detections_left_tracks.json")
    assert manifest["clips"][1]["side"] == "right"
    assert manifest["clips"][1]["detections_json"] == str(candidate_run_dir / "detections_right_tracks.json")
    assert Path(manifest["clips"][0]["gt_eval_report_json"]).parent == tmp_path / "candidate_pack" / "reports"
    assert (tmp_path / "candidate_pack" / "manifest.json").exists()
    assert (tmp_path / "candidate_pack" / "README.md").exists()


def test_reuse_player_tracking_gt_pack_labels_can_prepare_before_candidate_outputs(tmp_path: Path):
    source_manifest_json = tmp_path / "manifest.json"
    candidate_run_dir = tmp_path / "candidate_run"
    candidate_run_dir.mkdir(parents=True)
    _write_json(
        source_manifest_json,
        {
            "benchmark_set": "player_tracking_v1",
            "clips": [
                {
                    "clip_id": "clip_cam0",
                    "camera": "cam0",
                    "detections_json": "/old/detections_left_tracks.json",
                    "gt_json": "/labels/clip_cam0.gt.json",
                }
            ],
        },
    )

    manifest = reuse_player_tracking_gt_pack_labels(
        source_manifest_json=source_manifest_json,
        out_dir=tmp_path / "candidate_pack",
        candidate_run_dir=candidate_run_dir,
        candidate_id="candidate",
    )

    assert len(manifest["missing_detections"]) == 1
    assert manifest["missing_detections"][0]["side"] == "left"

    with pytest.raises(FileNotFoundError):
        reuse_player_tracking_gt_pack_labels(
            source_manifest_json=source_manifest_json,
            out_dir=tmp_path / "candidate_pack_strict",
            candidate_run_dir=candidate_run_dir,
            candidate_id="candidate",
            require_detections=True,
        )
