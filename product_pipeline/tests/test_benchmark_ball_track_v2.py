import json
from pathlib import Path

from product_pipeline.research.benchmark_ball_track_v2 import compare_summaries, summarize_run


def _write_json(path: Path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_summarize_run_reports_gap_and_prediction_metrics(tmp_path: Path):
    meta_path = tmp_path / "meta.json"
    coco_path = tmp_path / "coco.json"

    _write_json(
        meta_path,
        {
            "fps": 25.0,
            "manager_stats": {
                "track_resets": 3,
                "raw_track_resets": 4,
                "net_track_resets": 3,
                "track_rejoins": 1,
                "reacquire_successes": 2,
                "expanded_local_searches": 4,
                "full_frame_sweeps": 1,
            },
        },
    )
    _write_json(
        coco_path,
        {
            "images": [
                {"id": 1, "frame_index": 0},
                {"id": 2, "frame_index": 1},
                {"id": 3, "frame_index": 2},
                {"id": 4, "frame_index": 3},
                {"id": 5, "frame_index": 4},
            ],
            "annotations": [
                {
                    "image_id": 1,
                    "score": 0.8,
                    "track_id": 100001,
                    "source": "detection",
                    "mode": "visible",
                    "search_mode": "local",
                    "search_scope": "local",
                },
                {
                    "image_id": 2,
                    "score": 0.6,
                    "track_id": 100001,
                    "source": "prediction",
                    "mode": "short_occlusion",
                    "search_mode": "predicted",
                    "search_scope": "local",
                },
                {
                    "image_id": 5,
                    "score": 0.9,
                    "track_id": 100002,
                    "source": "detection",
                    "mode": "reacquire",
                    "search_mode": "r0c1",
                    "search_scope": "global_tiles_full_frame",
                },
            ],
        },
    )

    summary = summarize_run(meta_path, coco_path)
    assert summary["frame_metrics"]["frames_with_ball"] == 3
    assert summary["frame_metrics"]["frames_with_detection"] == 2
    assert summary["frame_metrics"]["frames_with_prediction"] == 1
    assert summary["frame_metrics"]["coverage_ratio"] == 0.6
    assert summary["frame_metrics"]["prediction_share_of_ball_frames"] == (1 / 3)
    assert summary["gap_metrics"]["longest_ball_streak_frames"] == 2
    assert summary["gap_metrics"]["longest_no_ball_gap_frames"] == 2
    assert summary["track_metrics"]["unique_track_count"] == 2
    assert summary["track_metrics"]["longest_track_frames"] == 2
    assert summary["manager_stats"]["expanded_local_searches"] == 4
    assert summary["manager_stats"]["full_frame_sweeps"] == 1
    assert summary["manager_stats"]["raw_track_resets"] == 4
    assert summary["manager_stats"]["net_track_resets"] == 3
    assert summary["manager_stats"]["track_rejoins"] == 1
    assert summary["annotation_metrics"]["mode_counts"]["visible"] == 1
    assert summary["annotation_metrics"]["search_mode_counts"]["predicted"] == 1
    assert summary["annotation_metrics"]["search_scope_counts"]["global_tiles_full_frame"] == 1


def test_compare_summaries_computes_numeric_deltas():
    baseline = {
        "frame_metrics": {
            "frames_with_ball": 100,
            "frames_with_detection": 80,
            "frames_with_prediction": 20,
            "coverage_ratio": 0.4,
            "prediction_share_of_ball_frames": 0.2,
        },
        "gap_metrics": {
            "longest_ball_streak_frames": 30,
            "longest_no_ball_gap_frames": 15,
        },
        "track_metrics": {
            "unique_track_count": 10,
            "longest_track_frames": 40,
        },
        "manager_stats": {
            "global_sweeps": 50,
            "local_searches": 100,
            "expanded_local_searches": 10,
            "reacquire_successes": 8,
            "track_resets": 6,
            "raw_track_resets": 7,
            "net_track_resets": 6,
            "track_rejoins": 1,
            "possession_predictions": 12,
            "full_frame_sweeps": 1,
            "full_frame_reacquire_successes": 0,
            "cold_start_full_frame_hits": 0,
            "fallback_frames": 1,
        },
    }
    candidate = {
        "frame_metrics": {
            "frames_with_ball": 115,
            "frames_with_detection": 82,
            "frames_with_prediction": 33,
            "coverage_ratio": 0.46,
            "prediction_share_of_ball_frames": 0.2869565217,
        },
        "gap_metrics": {
            "longest_ball_streak_frames": 45,
            "longest_no_ball_gap_frames": 10,
        },
        "track_metrics": {
            "unique_track_count": 9,
            "longest_track_frames": 54,
        },
        "manager_stats": {
            "global_sweeps": 48,
            "local_searches": 120,
            "expanded_local_searches": 32,
            "reacquire_successes": 11,
            "track_resets": 5,
            "raw_track_resets": 8,
            "net_track_resets": 5,
            "track_rejoins": 4,
            "possession_predictions": 18,
            "full_frame_sweeps": 5,
            "full_frame_reacquire_successes": 3,
            "cold_start_full_frame_hits": 1,
            "fallback_frames": 5,
        },
    }

    delta = compare_summaries(baseline, candidate)
    assert delta["metrics"]["frame_metrics.frames_with_ball"]["delta"] == 15.0
    assert delta["metrics"]["gap_metrics.longest_no_ball_gap_frames"]["delta"] == -5.0
    assert delta["manager_stats"]["expanded_local_searches"]["delta"] == 22.0
    assert delta["manager_stats"]["raw_track_resets"]["delta"] == 1.0
    assert delta["manager_stats"]["net_track_resets"]["delta"] == -1.0
    assert delta["manager_stats"]["track_rejoins"]["delta"] == 3.0
    assert delta["manager_stats"]["full_frame_sweeps"]["delta"] == 4.0
