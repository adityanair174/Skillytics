import json
from pathlib import Path

from product_pipeline.research.bootstrap_player_tracking_gt_pack import bootstrap_player_tracking_gt_pack


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _detections(video_path: Path, counts: list[int]):
    frames = []
    for frame_index, count in enumerate(counts):
        tracks = [
            {
                "local_track_id": track_id + 1,
                "class_name": "person",
                "score": 0.9,
                "bbox_xyxy": [10 + track_id, 10, 30 + track_id, 50],
            }
            for track_id in range(count)
        ]
        frames.append({"frame_index": frame_index, "tracks": tracks})
    return {
        "video_meta": {
            "source_path": str(video_path),
            "num_frames": len(counts),
            "fps": 5.0,
        },
        "frames": frames,
    }


def test_bootstrap_player_tracking_gt_pack_creates_manifest_and_todo_gt(tmp_path: Path):
    run_dir = tmp_path / "game4_candidate_run"
    video_path = tmp_path / "left.mp4"
    _write_json(run_dir / "detections_left_tracks.json", _detections(video_path, [2, 2, 4, 4, 3, 3, 3]))
    _write_json(run_dir / "detections_right_tracks.json", _detections(video_path, [1, 1, 1, 2, 2, 0, 0]))

    out_dir = tmp_path / "player_gt_pack"
    manifest = bootstrap_player_tracking_gt_pack(
        run_dir=run_dir,
        out_dir=out_dir,
        benchmark_set="player_tracking_v1",
        candidate_id="unit_candidate",
        clip_id_prefix="game4_anchor",
        scenario="regression_anchor",
        sample_every=3,
        focus_sample_every=1,
        focus_padding=1,
        top_count_change_count=2,
    )

    manifest_path = out_dir / "manifest.json"
    assert manifest_path.exists()
    assert (out_dir / "README.md").exists()
    assert manifest["benchmark_set"] == "player_tracking_v1"
    assert manifest["candidate_id"] == "unit_candidate"
    assert [clip["clip_id"] for clip in manifest["clips"]] == ["game4_anchor_cam0", "game4_anchor_cam1"]

    first_clip = manifest["clips"][0]
    assert first_clip["camera"] == "cam0"
    assert first_clip["side"] == "left"
    assert first_clip["scenario"] == "regression_anchor"
    assert first_clip["seeded_frame_entries"] >= 3
    assert first_clip["focus_events"]

    gt_path = Path(first_clip["gt_json"])
    gt_payload = json.loads(gt_path.read_text(encoding="utf-8"))
    assert gt_payload["clip_id"] == "game4_anchor_cam0"
    assert gt_payload["camera"] == "cam0"
    assert gt_payload["video"] == str(video_path)
    assert gt_payload["tracker_artifacts"]["detections_json"].endswith("detections_left_tracks.json")
    assert gt_payload["frames"]
    assert all(frame["status"] == "todo" for frame in gt_payload["frames"])
    assert all(frame["players"] == [] for frame in gt_payload["frames"])
    assert any("sparse_sample" in frame["notes"] for frame in gt_payload["frames"])
    assert any("count_change_focus_top_" in frame["notes"] for frame in gt_payload["frames"])


def test_bootstrap_player_tracking_gt_pack_handles_single_available_camera(tmp_path: Path):
    run_dir = tmp_path / "single_camera_run"
    _write_json(run_dir / "detections_left_tracks.json", _detections(tmp_path / "source.mp4", [1, 1, 1, 1]))

    manifest = bootstrap_player_tracking_gt_pack(
        run_dir=run_dir,
        out_dir=tmp_path / "pack",
        sample_every=2,
    )

    assert len(manifest["clips"]) == 1
    assert manifest["candidate_id"] == "single_camera_run"
    assert manifest["clips"][0]["clip_id"] == "single_camera_run_cam0"
    assert Path(manifest["clips"][0]["gt_json"]).exists()
