import json
from pathlib import Path

from product_pipeline.research.export_player_tracking_mot_challenge import (
    export_clip_mot_challenge,
    export_pack_mot_challenge,
)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _detections():
    return {
        "video_meta": {"fps": 5.0, "width": 200, "height": 100},
        "frames": [
            {
                "frame_index": 0,
                "tracks": [
                    {
                        "local_track_id": 10,
                        "global_player_id": 101,
                        "class_name": "person",
                        "score": 0.91,
                        "bbox_xyxy": [10, 10, 30, 50],
                    },
                    {
                        "local_track_id": 99,
                        "class_name": "person",
                        "score": 0.70,
                        "bbox_xyxy": [100, 10, 130, 60],
                    },
                    {
                        "local_track_id": 5,
                        "class_name": "sports ball",
                        "score": 0.99,
                        "bbox_xyxy": [5, 5, 8, 8],
                    },
                ],
            },
            {
                "frame_index": 2,
                "tracks": [
                    {
                        "local_track_id": 10,
                        "global_player_id": 101,
                        "class_name": "person",
                        "score": 0.88,
                        "bbox_xyxy": [12, 10, 32, 50],
                    },
                    {
                        "local_track_id": 11,
                        "global_player_id": 102,
                        "class_name": "person",
                        "score": 0.82,
                        "bbox_xyxy": [50, 10, 70, 45],
                    },
                ],
            },
        ],
    }


def _gt():
    return {
        "clip_id": "clip_a",
        "fps": 5.0,
        "frames": [
            {
                "frame_index": 0,
                "status": "labeled",
                "players": [
                    {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [10, 10, 30, 50]},
                    {
                        "gt_id": "spectator",
                        "visibility": "visible",
                        "bbox_xyxy": [100, 10, 130, 60],
                        "ignore": True,
                    },
                ],
                "ignore_regions_xyxy": [[95, 5, 135, 65]],
            },
            {
                "frame_index": 1,
                "status": "todo",
                "players": [],
            },
            {
                "frame_index": 2,
                "status": "labeled",
                "players": [
                    {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [12, 10, 32, 50]},
                    {"gt_id": "p02", "visibility": "visible", "bbox_xyxy": [50, 10, 70, 45]},
                ],
            },
        ],
    }


def test_export_clip_mot_challenge_writes_gt_tracker_and_seqinfo(tmp_path: Path):
    detections_json = tmp_path / "detections_left_tracks.json"
    gt_json = tmp_path / "clip_a.gt.json"
    out_dir = tmp_path / "mot"
    _write_json(detections_json, _detections())
    _write_json(gt_json, _gt())

    summary = export_clip_mot_challenge(
        clip_id="clip_a",
        detections_json=detections_json,
        gt_json=gt_json,
        out_dir=out_dir,
        candidate_id="unit_candidate",
        frame_number_mode="original",
    )

    assert summary["status"] == "exported"
    assert summary["labeled_frame_count"] == 2
    assert summary["visible_gt_count"] == 3
    assert summary["tracker_prediction_count"] == 3
    assert summary["ignored_prediction_count"] == 1
    assert summary["gt_id_map"] == {"p01": 1, "p02": 2}
    assert summary["prediction_id_map"] == {"10": 1, "11": 2}

    gt_lines = (out_dir / "gt" / "clip_a" / "gt" / "gt.txt").read_text(encoding="utf-8").splitlines()
    tracker_lines = (
        (out_dir / "trackers" / "unit_candidate" / "data" / "clip_a.txt").read_text(encoding="utf-8").splitlines()
    )
    det_lines = (out_dir / "gt" / "clip_a" / "det" / "det.txt").read_text(encoding="utf-8").splitlines()
    seqinfo = (out_dir / "gt" / "clip_a" / "seqinfo.ini").read_text(encoding="utf-8")

    assert gt_lines == [
        "1,1,10,10,20,40,1,1,1",
        "3,1,12,10,20,40,1,1,1",
        "3,2,50,10,20,35,1,1,1",
    ]
    assert tracker_lines == [
        "1,1,10,10,20,40,0.91,-1,-1,-1",
        "3,1,12,10,20,40,0.88,-1,-1,-1",
        "3,2,50,10,20,35,0.82,-1,-1,-1",
    ]
    assert len(det_lines) == 3
    assert "seqLength=3" in seqinfo
    assert "imWidth=200" in seqinfo
    assert "imHeight=100" in seqinfo


def test_export_pack_mot_challenge_writes_seqmap_and_summary(tmp_path: Path):
    detections_json = tmp_path / "detections_left_tracks.json"
    gt_json = tmp_path / "clip_a.gt.json"
    pending_gt_json = tmp_path / "pending.gt.json"
    manifest_json = tmp_path / "manifest.json"
    out_dir = tmp_path / "mot_pack"
    _write_json(detections_json, _detections())
    _write_json(gt_json, _gt())
    _write_json(pending_gt_json, {"frames": [{"frame_index": 0, "status": "todo", "players": []}]})
    _write_json(
        manifest_json,
        {
            "benchmark_set": "player_tracking_v1",
            "candidate_id": "unit_candidate",
            "clips": [
                {
                    "clip_id": "clip_a",
                    "detections_json": str(detections_json),
                    "gt_json": str(gt_json),
                },
                {
                    "clip_id": "pending",
                    "detections_json": str(detections_json),
                    "gt_json": str(pending_gt_json),
                },
            ],
        },
    )

    summary = export_pack_mot_challenge(
        manifest_json=manifest_json,
        out_dir=out_dir,
        frame_number_mode="dense",
        prediction_id_field="global_player_id",
    )

    assert summary["exported_clip_count"] == 1
    assert summary["clip_count_total"] == 2
    assert summary["clips"][0]["prediction_id_map"] == {"101": 1, "102": 2}
    assert summary["clips"][1]["status"] == "pending_labels"
    assert (out_dir / "mot_challenge_export_summary.json").exists()
    assert (out_dir / "seqmaps" / "player_tracking_v1.txt").read_text(encoding="utf-8") == "name\nclip_a\n"

    gt_lines = (out_dir / "gt" / "clip_a" / "gt" / "gt.txt").read_text(encoding="utf-8").splitlines()
    assert gt_lines[0].startswith("1,1,")
    assert gt_lines[1].startswith("2,1,")
