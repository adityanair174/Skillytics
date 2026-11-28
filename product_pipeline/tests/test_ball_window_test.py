"""Held-out ball-weights test: clip planning and splicing results into a bundle copy."""

from __future__ import annotations

import json
from pathlib import Path

from product_pipeline.research.ball_window_test import plan_job, splice


def test_clip_starts_on_the_keyframe_before_the_preroll():
    job = plan_job(
        window_start_cam=5401, window_end_cam=14401, preroll_frames=300, frames_available=[5040, 5070, 5100, 5130]
    )
    assert job == {"first_frame": 5100, "start_frame": 5100, "window_start": 5401, "end_frame": 14401}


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
