"""research/ball_v3_match_replay: V3 over a saved run's slices, resumable, and the work dir for the finish."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import product_pipeline.gpu.match_chunks as match_chunks_module
import pytest
from product_pipeline.research import ball_v3_match_replay as replay


def _run_dir(tmp_path: Path, chunks=((0, 0, 1200), (1, 1200, 2400))) -> Path:
    run = tmp_path / "run"
    (run / "inputs").mkdir(parents=True)
    for name in ("left.mp4", "right.mp4", "calibration_points.yaml", "field_spec.yaml"):
        (run / "inputs" / name).write_text("x")
    settings = {"undistort_mode": "fisheye", "fisheye_balance": 0.0}
    (run / "state.json").write_text(json.dumps({"finish_job": {"settings": settings}}))
    for index, start, end in chunks:
        d = run / "slices" / f"chunk_{index}"
        d.mkdir(parents=True)
        meta = {"chunk": {"index": index, "start": start, "end": end}, "ball": {"retroactive_drop": True}}
        (d / "chunk.json").write_text(json.dumps(meta))
        for camera in ("left", "right"):
            (d / f"ball_{camera}.json").write_text(json.dumps({"saved": camera, "frames": []}))
        (d / "detections_left.json").write_text("{}")
    return run


def _fake_pass(calls):
    def fake(args, chunk, videos, profile):
        calls.append((args, chunk, [camera for _video, camera in videos]))
        frames = [
            {"frame_index": f, "ball_detected": True, "center_px": [100.0, 200.0]}
            for f in range(chunk.start, chunk.end)
        ]
        payloads = {camera: {"v3": camera, "frames": frames} for _video, camera in videos}
        return match_chunks_module.ChunkBall(payloads, {}, {"tracker": "v3", "static_spot_radius_px": 10.0}, {})

    return fake


def _args(run: Path, out: Path, tmp_path: Path, chunks=None):
    weights = tmp_path / "w.pth"
    weights.write_text("w")
    return argparse.Namespace(
        run=run,
        out=out,
        ball_weights=weights,
        ball_proposer=weights,
        ball_config=None,
        compute_profile="standard",
        chunks=chunks,
    )


def test_every_slice_runs_v3_on_both_cameras_from_its_warm_up(tmp_path, monkeypatch) -> None:
    run, out, calls = _run_dir(tmp_path), tmp_path / "out", []
    monkeypatch.setattr(match_chunks_module, "track_chunk_ball", _fake_pass(calls))
    summary = replay.run(_args(run, out, tmp_path))
    assert [c[1].index for c in calls] == [0, 1] and all(c[2] == ["left", "right"] for c in calls)
    args = calls[0][0]
    assert args.ball_tracker == "v3" and args.ball_proposer is not None and args.undistort_mode == "fisheye"
    assert calls[1][1].ball_from == 1200 - 960  # the production warm-up
    done = json.loads((out / "chunk_1" / "done.json").read_text())
    assert done["tracker"] == "v3" and done["top_spot_share"]["left"] == 1.0  # one still sighting all slice long
    assert json.loads((out / "chunk_0" / "ball_right.json").read_text())["v3"] == "right"
    assert summary["chunks_done"] == 2 and summary["chunks_total"] == 2


def test_a_dropped_session_picks_up_where_it_stopped(tmp_path, monkeypatch) -> None:
    run, out, calls = _run_dir(tmp_path), tmp_path / "out", []
    monkeypatch.setattr(match_chunks_module, "track_chunk_ball", _fake_pass(calls))
    replay.run(_args(run, out, tmp_path, chunks=[0]))
    replay.run(_args(run, out, tmp_path))
    assert [c[1].index for c in calls] == [0, 1]  # chunk 0 is not tracked twice


def test_assemble_swaps_in_the_v3_passes_and_links_the_rest(tmp_path, monkeypatch) -> None:
    run, out, calls = _run_dir(tmp_path), tmp_path / "out", []
    monkeypatch.setattr(match_chunks_module, "track_chunk_ball", _fake_pass(calls))
    replay.run(_args(run, out, tmp_path))
    work = tmp_path / "work"
    replay.assemble(run, out, work)
    target = work / "slices" / "chunk_1"
    assert json.loads((target / "ball_left.json").read_text())["v3"] == "left"
    assert (target / "detections_left.json").is_symlink()
    meta = json.loads((target / "chunk.json").read_text())
    assert meta["ball"]["tracker"] == "v3" and meta["ball"]["static_spot_radius_px"] == 10.0
    assert meta["chunk"] == {"index": 1, "start": 1200, "end": 2400}
    assert (work / "inputs").is_symlink() and (work / "state.json").exists()
    with pytest.raises(FileExistsError):
        replay.assemble(run, out, work)


def test_assemble_refuses_an_unfinished_run_unless_partial(tmp_path, monkeypatch) -> None:
    run, out, calls = _run_dir(tmp_path), tmp_path / "out", []
    monkeypatch.setattr(match_chunks_module, "track_chunk_ball", _fake_pass(calls))
    replay.run(_args(run, out, tmp_path, chunks=[1]))
    with pytest.raises(FileNotFoundError, match="chunk_0"):
        replay.assemble(run, out, tmp_path / "work")
    result = replay.assemble(run, out, tmp_path / "work2", partial=True)
    assert result["kept_saved"] == ["chunk_0"]
    kept = tmp_path / "work2" / "slices" / "chunk_0"
    assert json.loads((kept / "ball_left.json").read_text())["saved"] == "left"
    assert json.loads((kept / "chunk.json").read_text())["ball"]["tracker"] == "saved pass (not replayed)"
