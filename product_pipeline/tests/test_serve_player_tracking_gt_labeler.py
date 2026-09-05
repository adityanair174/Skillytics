import json
from pathlib import Path

from product_pipeline.research.serve_player_tracking_gt_labeler import PlayerGtLabelStore


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_player_gt_label_store_updates_frame_and_keeps_backup(tmp_path: Path):
    detections_json = tmp_path / "detections_left_tracks.json"
    gt_json = tmp_path / "clip.gt.json"
    manifest_json = tmp_path / "manifest.json"
    _write_json(
        detections_json,
        {
            "video_meta": {"source_path": str(tmp_path / "missing.mp4"), "fps": 30.0},
            "frames": [
                {
                    "frame_index": 10,
                    "tracks": [
                        {
                            "local_track_id": 7,
                            "class_name": "person",
                            "score": 0.91,
                            "bbox_xyxy": [10, 20, 40, 80],
                        },
                        {
                            "local_track_id": 2,
                            "class_name": "sports ball",
                            "score": 0.99,
                            "bbox_xyxy": [1, 2, 3, 4],
                        },
                    ],
                }
            ],
        },
    )
    _write_json(
        gt_json,
        {
            "clip_id": "clip_a",
            "frames": [
                {
                    "frame_index": 10,
                    "status": "todo",
                    "players": [],
                    "notes": "sample",
                }
            ],
        },
    )
    _write_json(
        manifest_json,
        {
            "benchmark_set": "player_tracking_v1",
            "candidate_id": "unit",
            "clips": [
                {
                    "clip_id": "clip_a",
                    "label": "clip a",
                    "camera": "cam0",
                    "detections_json": str(detections_json),
                    "gt_json": str(gt_json),
                }
            ],
        },
    )

    store = PlayerGtLabelStore(manifest_json, repo_root=tmp_path)

    state = store.state()
    assert state["clips"][0]["frames"][0]["prediction_count"] == 1
    frame_data = store.frame_data("clip_a", 10)
    assert frame_data["predictions"][0]["local_track_id"] == 7

    updated = store.update_frame(
        clip_id="clip_a",
        frame_index=10,
        status="labeled",
        players=[
            {
                "gt_id": "p01",
                "visibility": "visible",
                "bbox_xyxy": [10, 20, 40, 80],
            }
        ],
    )

    assert updated["status"] == "labeled"
    assert updated["players"][0]["gt_id"] == "p01"
    saved = json.loads(gt_json.read_text(encoding="utf-8"))
    assert saved["frames"][0]["status"] == "labeled"
    assert saved["frames"][0]["players"][0]["bbox_xyxy"] == [10.0, 20.0, 40.0, 80.0]
    assert gt_json.with_suffix(".json.bak").exists()
