import json
from pathlib import Path

from product_pipeline.research.retrack_player_candidates import (
    TrackerSettings,
    retrack_candidate_payload,
)


class FakeTracker:
    def update(self, candidates):
        return [
            {
                "candidate_index": int(row["candidate_index"]),
                "local_track_id": 100 + int(row["candidate_index"]),
            }
            for row in candidates
        ]


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_retrack_candidate_payload_filters_and_preserves_metadata():
    payload = {
        "camera_id": "left",
        "video_meta": {"fps": 30.0},
        "frames": [
            {
                "frame_index": 7,
                "timestamp_s": 0.233,
                "tracks": [
                    {
                        "local_track_id": 3,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [10, 20, 30, 60],
                        "field_xy_m": [1.0, 2.0],
                    },
                    {
                        "local_track_id": 4,
                        "class_name": "person",
                        "score": 0.2,
                        "bbox_xyxy": [40, 20, 50, 60],
                    },
                    {
                        "local_track_id": 5,
                        "class_name": "sports ball",
                        "score": 0.99,
                        "bbox_xyxy": [1, 2, 4, 5],
                    },
                ],
            }
        ],
    }

    out = retrack_candidate_payload(
        payload,
        settings=TrackerSettings(),
        class_filter=("person",),
        score_min=0.5,
        tracker=FakeTracker(),
    )

    assert out["candidate_source"]["source_candidate_count"] == 1
    assert out["candidate_source"]["exported_track_count"] == 1
    track = out["frames"][0]["tracks"][0]
    assert track["local_track_id"] == 100
    assert track["global_player_id"] is None
    assert track["bottom_center_px"] == [20.0, 60.0]
    assert track["field_xy_m"] == [1.0, 2.0]


def test_retrack_candidates_json_writes_output_with_fake_tracker_style_payload(tmp_path: Path):
    source_json = tmp_path / "source.json"
    out_json = tmp_path / "out.json"
    _write_json(
        source_json,
        {
            "video_meta": {"fps": 30.0},
            "frames": [
                {
                    "frame_index": 0,
                    "detections": [
                        {
                            "class_name": "person",
                            "score": 0.9,
                            "bbox_xyxy": [10, 10, 20, 30],
                        }
                    ],
                }
            ],
        },
    )

    payload = json.loads(source_json.read_text(encoding="utf-8"))
    out = retrack_candidate_payload(payload, settings=TrackerSettings(), tracker=FakeTracker())
    out_json.write_text(json.dumps(out), encoding="utf-8")

    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["frames"][0]["tracks"][0]["local_track_id"] == 100
    assert loaded["tracker_settings"]["activation_threshold"] == 0.5
