import json
from pathlib import Path

import numpy as np

from product_pipeline.stitch_player_tracklets import StitchSettings, stitch_player_tracks_payload


def test_stitch_player_tracks_payload_merges_nearby_tracklets():
    payload = {
        "frames": [
            {
                "frame_index": 0,
                "tracks": [
                    {
                        "local_track_id": 1,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [10, 10, 30, 50],
                    }
                ],
            },
            {
                "frame_index": 1,
                "tracks": [
                    {
                        "local_track_id": 1,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [12, 10, 32, 50],
                    }
                ],
            },
            {
                "frame_index": 3,
                "tracks": [
                    {
                        "local_track_id": 5,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [16, 10, 36, 50],
                    }
                ],
            },
        ]
    }

    out = stitch_player_tracks_payload(
        payload,
        settings=StitchSettings(max_gap_frames=5, max_center_distance_px=20, max_size_ratio=1.2),
    )

    assert out["frames"][2]["tracks"][0]["local_track_id"] == 1
    assert out["frames"][2]["tracks"][0]["pre_stitch_local_track_id"] == 5
    assert out["tracklet_stitching"]["accepted_merge_count"] == 1
    assert out["tracklet_stitching"]["remapped_detection_count"] == 1


def test_stitch_player_tracks_payload_rejects_far_tracklets():
    payload = {
        "frames": [
            {
                "frame_index": 0,
                "tracks": [
                    {
                        "local_track_id": 1,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [10, 10, 30, 50],
                    }
                ],
            },
            {
                "frame_index": 2,
                "tracks": [
                    {
                        "local_track_id": 2,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [200, 10, 220, 50],
                    }
                ],
            },
        ]
    }

    out = stitch_player_tracks_payload(
        payload,
        settings=StitchSettings(max_gap_frames=5, max_center_distance_px=20, max_size_ratio=2.0),
    )

    assert out["frames"][1]["tracks"][0]["local_track_id"] == 2
    assert out["tracklet_stitching"]["accepted_merge_count"] == 0


def test_stitch_player_tracks_payload_uses_appearance_gate():
    payload = {
        "frames": [
            {
                "frame_index": 0,
                "tracks": [
                    {
                        "local_track_id": 1,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [10, 10, 30, 50],
                    }
                ],
            },
            {
                "frame_index": 2,
                "tracks": [
                    {
                        "local_track_id": 2,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [14, 10, 34, 50],
                    }
                ],
            },
        ]
    }
    settings = StitchSettings(
        max_gap_frames=5,
        max_center_distance_px=20,
        max_size_ratio=2.0,
        max_appearance_distance=0.2,
    )

    rejected = stitch_player_tracks_payload(
        payload,
        settings=settings,
        appearance_features={
            1: np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
            2: np.asarray([0.0, 1.0, 0.0], dtype=np.float32),
        },
    )

    assert rejected["frames"][1]["tracks"][0]["local_track_id"] == 2
    assert rejected["tracklet_stitching"]["accepted_merge_count"] == 0

    accepted = stitch_player_tracks_payload(
        payload,
        settings=settings,
        appearance_features={
            1: np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
            2: np.asarray([0.98, 0.02, 0.0], dtype=np.float32),
        },
    )

    assert accepted["frames"][1]["tracks"][0]["local_track_id"] == 1
    assert accepted["frames"][1]["tracks"][0]["pre_stitch_local_track_id"] == 2
    assert accepted["tracklet_stitching"]["accepted_merge_count"] == 1
