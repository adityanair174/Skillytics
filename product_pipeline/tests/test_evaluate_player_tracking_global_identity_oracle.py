import json
from pathlib import Path

import pytest

from product_pipeline.evaluate_player_tracking_global_identity_oracle import (
    evaluate_global_identity_oracle,
)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _detections(local_id: int, global_id: int):
    """Two-frame clip with a single clean local track for one player."""
    return {
        "video_meta": {"fps": 5.0, "width": 80, "height": 60},
        "frames": [
            {
                "frame_index": 0,
                "tracks": [
                    {
                        "local_track_id": local_id,
                        "global_player_id": global_id,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [10, 10, 30, 45],
                    }
                ],
            },
            {
                "frame_index": 1,
                "tracks": [
                    {
                        "local_track_id": local_id,
                        "global_player_id": global_id,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [12, 10, 32, 45],
                    }
                ],
            },
        ],
    }


def _gt():
    return {
        "frames": [
            {
                "frame_index": 0,
                "status": "labeled",
                "players": [
                    {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [10, 10, 30, 45]}
                ],
            },
            {
                "frame_index": 1,
                "status": "labeled",
                "players": [
                    {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [12, 10, 32, 45]}
                ],
            },
        ]
    }


def test_oracle_recovers_mismatched_cross_camera_global_ids(tmp_path: Path):
    # Same physical player p01 in both cameras, but the product run gave it different
    # global ids per camera (10 vs 20). The local tracks are clean, so the oracle should
    # merge them to a single identity: perfect idf1, zero switches, zero conflicts.
    left_det = tmp_path / "left.det.json"
    right_det = tmp_path / "right.det.json"
    left_gt = tmp_path / "left.gt.json"
    right_gt = tmp_path / "right.gt.json"
    manifest = tmp_path / "manifest.json"

    _write_json(left_det, _detections(local_id=1, global_id=10))
    _write_json(right_det, _detections(local_id=2, global_id=20))
    _write_json(left_gt, _gt())
    _write_json(right_gt, _gt())
    _write_json(
        manifest,
        {
            "benchmark_set": "player_tracking_v1",
            "candidate_id": "unit",
            "clips": [
                {
                    "clip_id": "left_clip",
                    "camera": "cam0",
                    "detections_json": str(left_det),
                    "gt_json": str(left_gt),
                },
                {
                    "clip_id": "right_clip",
                    "camera": "cam1",
                    "detections_json": str(right_det),
                    "gt_json": str(right_gt),
                },
            ],
        },
    )

    summary = evaluate_global_identity_oracle(manifest_json=manifest)

    # Baseline (global_player_id) disagrees across cameras -> conflicts and degraded idf1.
    assert summary["baseline"]["cross_camera_conflict_count"] == 2
    assert summary["baseline"]["global_idf1"] < 1.0

    # Oracle merges the two clean local tracks into one identity.
    assert summary["oracle"]["global_idf1"] == pytest.approx(1.0)
    assert summary["oracle"]["global_id_switches_total"] == 0
    assert summary["oracle"]["cross_camera_conflict_count"] == 0

    interp = summary["interpretation"]
    # All of the gap here is association headroom, none is a tracker floor.
    assert interp["association_headroom_idf1"] > 0.0
    assert interp["tracker_floor_idf1_gap"] == pytest.approx(0.0)
    assert interp["impure_local_track_count"] == 0
    assert summary["oracle_global_id_count"] == 1


def test_oracle_floor_from_impure_local_track(tmp_path: Path):
    # A single local track that covers two different players across frames is a within-track
    # swap the oracle cannot fix. The dirty track should surface as an impure local track and
    # cap the oracle below a perfect score.
    det = {
        "video_meta": {"fps": 5.0, "width": 80, "height": 60},
        "frames": [
            {
                "frame_index": 0,
                "tracks": [
                    {
                        "local_track_id": 1,
                        "global_player_id": 1,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [10, 10, 30, 45],
                    }
                ],
            },
            {
                "frame_index": 1,
                "tracks": [
                    {
                        "local_track_id": 1,
                        "global_player_id": 1,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [50, 10, 70, 45],
                    }
                ],
            },
        ],
    }
    gt = {
        "frames": [
            {
                "frame_index": 0,
                "status": "labeled",
                "players": [
                    {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [10, 10, 30, 45]}
                ],
            },
            {
                "frame_index": 1,
                "status": "labeled",
                "players": [
                    {"gt_id": "p02", "visibility": "visible", "bbox_xyxy": [50, 10, 70, 45]}
                ],
            },
        ]
    }
    det_json = tmp_path / "det.json"
    gt_json = tmp_path / "gt.json"
    manifest = tmp_path / "manifest.json"
    _write_json(det_json, det)
    _write_json(gt_json, gt)
    _write_json(
        manifest,
        {
            "benchmark_set": "player_tracking_v1",
            "candidate_id": "unit",
            "clips": [
                {
                    "clip_id": "clip0",
                    "camera": "cam0",
                    "detections_json": str(det_json),
                    "gt_json": str(gt_json),
                }
            ],
        },
    )

    summary = evaluate_global_identity_oracle(manifest_json=manifest)

    assert summary["interpretation"]["tracker_floor_idf1_gap"] > 0.0
    assert summary["interpretation"]["impure_local_track_count"] == 1
    impure = summary["impure_local_tracks_head"][0]
    assert impure["distinct_gt_count"] == 2
    assert impure["dominant_share"] == pytest.approx(0.5)
