from product_pipeline.filter_player_tracks_by_score import (
    _track_mean_scores,
    filter_low_score_tracks,
)


def _payload():
    def trk(tid, score, x=10):
        return {
            "local_track_id": tid,
            "class_name": "person",
            "score": score,
            "bbox_xyxy": [x, 10, x + 20, 60],
        }

    return {
        "frames": [
            {"frame_index": 0, "tracks": [trk(1, 0.9), trk(2, 0.4, 40)]},
            {"frame_index": 1, "tracks": [trk(1, 0.85), trk(2, 0.42, 40)]},
            # track 1 mean ~0.875 (player), track 2 mean ~0.41 (non-player)
        ]
    }


def test_track_mean_scores():
    means = _track_mean_scores(_payload())
    assert round(means[1], 3) == 0.875
    assert round(means[2], 3) == 0.41


def test_filter_drops_low_mean_track_only():
    filtered, report = filter_low_score_tracks(_payload(), min_track_mean_score=0.5)
    assert report["dropped_track_count"] == 1
    assert report["dropped_track_ids"] == [2]
    assert report["removed_detection_count"] == 2
    # only track 1 remains across frames
    remaining_ids = {
        t["local_track_id"] for f in filtered["frames"] for t in f["tracks"]
    }
    assert remaining_ids == {1}


def test_filter_keeps_all_when_threshold_low():
    filtered, report = filter_low_score_tracks(_payload(), min_track_mean_score=0.1)
    assert report["dropped_track_count"] == 0
    assert report["removed_detection_count"] == 0
