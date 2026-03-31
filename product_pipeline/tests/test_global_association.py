from product_pipeline.associate_global import associate_global_tracks, build_alignment_plan


def _make_frame(frame_index: int, left: bool) -> dict:
    x = 10.0 + frame_index * 0.4
    if not left:
        x += 0.2
    return {
        "frame_index": frame_index,
        "tracks": [
            {
                "local_track_id": 11 if left else 21,
                "class_name": "person",
                "field_xy_m": [x, 5.0],
                "bbox_xyxy": [0, 0, 10, 10],
                "score": 0.9,
            }
        ],
    }


def test_global_association_mutual_best_match() -> None:
    left = {
        "frames": [_make_frame(i, left=True) for i in range(5)],
        "video_meta": {"fps": 10.0},
    }
    right = {
        "frames": [_make_frame(i, left=False) for i in range(5)],
        "video_meta": {"fps": 10.0},
    }

    plan = build_alignment_plan(5, 5, 0)
    out = associate_global_tracks(left, right, plan, distance_threshold_m=1.0, min_matches=2)

    left_gid = out["left_to_global"][11]
    right_gid = out["right_to_global"][21]
    assert left_gid == right_gid

    both_rows = [r for r in out["global_track_map"] if r["camera_support"] == "both"]
    assert len(both_rows) == 1
