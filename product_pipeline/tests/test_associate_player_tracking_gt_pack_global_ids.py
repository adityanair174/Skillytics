import json
from pathlib import Path

from product_pipeline.research.associate_player_tracking_gt_pack_global_ids import (
    associate_gt_pack_global_ids,
)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _detections(local_id: int, x_offset: float):
    frames = []
    for frame_index in range(3):
        frames.append(
            {
                "frame_index": frame_index,
                "tracks": [
                    {
                        "local_track_id": local_id,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [10, 10, 30, 50],
                        "field_xy_m": [10.0 + x_offset, 5.0],
                    }
                ],
            }
        )
    return {"video_meta": {"fps": 30.0}, "frames": frames}


def test_associate_gt_pack_global_ids_writes_reassociated_manifest(tmp_path: Path):
    left_det = tmp_path / "left.det.json"
    right_det = tmp_path / "right.det.json"
    left_gt = tmp_path / "left.gt.json"
    right_gt = tmp_path / "right.gt.json"
    manifest = tmp_path / "manifest.json"
    out_dir = tmp_path / "global_candidate"

    _write_json(left_det, _detections(local_id=1, x_offset=0.0))
    _write_json(right_det, _detections(local_id=2, x_offset=0.1))
    _write_json(left_gt, {"frames": []})
    _write_json(right_gt, {"frames": []})
    _write_json(
        manifest,
        {
            "candidate_id": "unit_candidate",
            "clips": [
                {
                    "clip_id": "left_clip",
                    "camera": "cam0",
                    "side": "left",
                    "detections_json": str(left_det),
                    "gt_json": str(left_gt),
                },
                {
                    "clip_id": "right_clip",
                    "camera": "cam1",
                    "side": "right",
                    "detections_json": str(right_det),
                    "gt_json": str(right_gt),
                },
            ],
        },
    )

    result = associate_gt_pack_global_ids(
        manifest_json=manifest,
        out_dir=out_dir,
        distance_threshold_m=0.5,
        min_matches=2,
    )

    candidate_manifest = json.loads(Path(result["manifest_json"]).read_text(encoding="utf-8"))
    left_payload = json.loads(Path(result["left_detections_json"]).read_text(encoding="utf-8"))
    right_payload = json.loads(Path(result["right_detections_json"]).read_text(encoding="utf-8"))

    assert candidate_manifest["candidate_id"] == "unit_candidate_global_reassociated"
    assert candidate_manifest["clips"][0]["source_detections_json"] == str(left_det)
    assert candidate_manifest["clips"][1]["source_detections_json"] == str(right_det)
    assert result["global_track_count"] == 1
    assert left_payload["frames"][0]["tracks"][0]["global_player_id"] == 1
    assert right_payload["frames"][0]["tracks"][0]["global_player_id"] == 1
    assert (out_dir / "global_track_map.csv").exists()
