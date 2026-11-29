"""Held-out ball-weights test: clip planning and splicing results into a bundle copy."""

from __future__ import annotations

import json
from pathlib import Path

from product_pipeline.research import ball_window_test
from product_pipeline.research.ball_window_test import keyframe_indices, plan_job, splice


def test_clip_starts_on_the_keyframe_before_the_preroll():
    job = plan_job(
        window_start_cam=5401, window_end_cam=14401, preroll_frames=300, frames_available=[5040, 5070, 5100, 5130]
    )
    assert job == {"first_frame": 5100, "start_frame": 5100, "window_start": 5401, "end_frame": 14401}


def test_keyframe_times_with_a_trailing_comma_on_the_first_frame():
    assert keyframe_indices("0.000000,\n2.000000\n4.000000\n") == [0, 60, 120]


def test_a_window_at_the_match_start_has_no_preroll():
    job = plan_job(window_start_cam=0, window_end_cam=9000, preroll_frames=1800, frames_available=[0, 60, 120])
    assert job["first_frame"] == 0 and job["window_start"] == 0


def _track(n, camera, value):
    return {"camera_id": camera, "frames": [{"frame_index": i, "ball_detected": True, "tag": value} for i in range(n)]}


def test_splice_replaces_only_window_frames_and_links_the_rest(tmp_path: Path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for side in ("left", "right"):
        (bundle / f"ball_tracks_{side}_raw.json").write_text(json.dumps(_track(20, side, "old")))
    (bundle / "detections_left_tracks.json").write_text("{}")
    results = tmp_path / "results"
    results.mkdir()
    for side in ("left", "right"):
        new = _track(20, side, "new")
        new["frames"] = new["frames"][5:15]  # pre-roll 5-9, window 10-14
        new["test"] = {"window_start": 10}
        (results / f"qf9_w1_{side}.json").write_text(json.dumps(new))
    out = tmp_path / "out"
    assert splice(bundle, results, "qf9", out) == {"left": 5, "right": 5}
    frames = json.loads((out / "ball_tracks_left_raw.json").read_text())["frames"]
    assert [f["tag"] for f in frames] == ["old"] * 10 + ["new"] * 5 + ["old"] * 5
    assert (out / "detections_left_tracks.json").is_symlink()


def test_a_proposer_config_needs_the_proposer_weights(tmp_path: Path):
    import pytest

    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "plan.json").write_text(json.dumps({"calibrations": {}, "jobs": []}), encoding="utf-8")
    configs = Path(__file__).resolve().parents[1] / "configs"
    config = (
        configs / "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.proposer.json"
    )
    argv = ["run", "--pack-dir", str(pack), "--weights", "p=x.pth", "--out-dir", str(tmp_path / "out")]
    with pytest.raises(ValueError, match="--ball-proposer"):
        ball_window_test.main(argv + ["--compute-profile", "standard", "--ball-config", str(config)])
