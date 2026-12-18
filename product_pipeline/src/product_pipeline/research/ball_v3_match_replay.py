"""Replay a live run's slices with ball tracker V3: the whole-match check before V3 is switched on for a ground.

Every saved slice's ball pass is run again on both cameras by ``gpu.match_chunks.track_chunk_ball``, the code a
production slice runs, with ``--ball-tracker v3``: over the whole-match video from the slice's warm-up to its end.
Then the match is rebuilt with the V3 passes and finished on the Mac exactly as before (the finish never sees the
tracker), to compare the report with V2's.

  run (GPU):  python -m product_pipeline.research.ball_v3_match_replay run --run RUN --out OUT \\
                  --ball-weights W --ball-proposer P [--compute-profile gpu] [--chunks 3 4]
  assemble:   python -m product_pipeline.research.ball_v3_match_replay assemble --run RUN --replayed OUT --work WORK

RUN holds ``slices/chunk_*/chunk.json`` (and the slices' other files, for ``assemble``), ``inputs/`` (left.mp4,
right.mp4, calibration_points.yaml, field_spec.yaml, camera_intrinsics.json) and ``state.json``, as
stuck_retry_replay and profile_finish.py take them. ``run`` writes ``OUT/chunk_*/{ball_left.json, ball_right.json,
done.json}`` and ``OUT/summary.json``; a chunk whose ``done.json`` is there is skipped, so a dropped Colab session
picks up where it stopped. ``assemble`` makes WORK: RUN's inputs and state, and RUN's slices with the V3 passes and
their ball record (everything else linked, not copied). ``--partial`` keeps a slice's saved passes where V3 has not
run it (only for a smoke test of the finish; the record says which).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

CAMERAS = ("left", "right")


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)  # a dropped session never leaves half a file


def chunk_dirs(run: Path) -> List[Path]:
    dirs = sorted((run / "slices").glob("chunk_*"), key=lambda path: int(path.name.split("_")[-1]))
    if not dirs:
        raise FileNotFoundError(f"No slices/chunk_* in {run}")
    return dirs


def run_settings(run: Path) -> Dict[str, Any]:
    """The match's run settings (the finish job's: the slices ran with the same calibration settings)."""
    state = _read(run / "state.json")
    return dict((state.get("finish_job") or {}).get("settings") or {})


def game_args(run: Path, extra: Sequence[str] = ()) -> argparse.Namespace:
    from .. import run_game

    settings = run_settings(run)
    inputs = run / "inputs"
    argv = ["--left-video", str(inputs / "left.mp4"), "--right-video", str(inputs / "right.mp4")]
    argv += ["--calibration-points", str(inputs / "calibration_points.yaml")]
    argv += ["--field-spec", str(inputs / "field_spec.yaml")]
    if (inputs / "camera_intrinsics.json").exists():
        argv += ["--camera-intrinsics", str(inputs / "camera_intrinsics.json")]
    for key, flag in (("undistort_mode", "--undistort-mode"), ("fisheye_balance", "--fisheye-balance")):
        if settings.get(key) is not None:
            argv += [flag, str(settings[key])]
    return run_game.build_parser().parse_args([*argv, *extra, "--output-dir", "unused"])


def _top_spot_share(payload: Dict[str, Any], start: int, end: int) -> float:
    """The report's top-spot share of one camera's sightings over the slice's own frames (not its warm-up)."""
    from ..ball_static_object_filter import top_spot

    points = []
    for frame in payload.get("frames", []):
        f = int(frame.get("frame_index", -1))
        if start <= f < end and frame.get("ball_detected") and frame.get("center_px") is not None:
            x, y = frame["center_px"][:2]
            points.append((float(x), float(y), f))
    return top_spot(points)["frames"] / max(1, end - start)


def run(args: argparse.Namespace) -> Dict[str, Any]:
    from ..ball_v3.solver import SOLVER_VERSION
    from ..compute_profile import resolve_compute_profile
    from ..gpu.match_chunks import Chunk, track_chunk_ball

    extra = ["--ball-weights", str(args.ball_weights), "--ball-proposer", str(args.ball_proposer)]
    extra += ["--ball-tracker", "v3"]
    if args.ball_config is not None:
        extra += ["--ball-config", str(args.ball_config)]
    game = game_args(args.run, extra)
    profile = resolve_compute_profile(args.compute_profile)
    videos = [(args.run / "inputs" / f"{camera}.mp4", camera) for camera in CAMERAS]

    records = []
    for source in chunk_dirs(args.run):
        if args.chunks is not None and int(source.name.split("_")[-1]) not in args.chunks:
            continue
        out = args.out / source.name
        done = out / "done.json"
        if done.exists():
            records.append(_read(done))
            print(f"{source.name}: done earlier", flush=True)
            continue
        chunk = Chunk(**_read(source / "chunk.json")["chunk"])
        t0 = time.time()
        result = track_chunk_ball(game, chunk, videos, profile)
        tracks = [result.payloads[camera] for _video, camera in videos]
        ball = result.ball
        wall = time.time() - t0
        for (_video, camera), payload in zip(videos, tracks):
            _write(out / f"ball_{camera}.json", payload)
        frames = chunk.end - chunk.ball_from
        record = {
            "chunk": {"index": chunk.index, "start": chunk.start, "end": chunk.end, "ball_from": chunk.ball_from},
            "ball": ball,
            "tracker": "v3",
            "solver": SOLVER_VERSION,
            "compute_profile": args.compute_profile,
            "wall_s": round(wall, 1),
            "ball_frames_per_camera": frames,
            "ms_per_camera_frame": round(1000.0 * wall / max(1, frames * len(CAMERAS)), 1),
            "top_spot_share": {
                camera: round(_top_spot_share(payload, chunk.start, chunk.end), 4)
                for (_video, camera), payload in zip(videos, tracks)
            },
            "frames_reported": {
                camera: sum(1 for fr in payload.get("frames", []) if fr.get("ball_detected"))
                for (_video, camera), payload in zip(videos, tracks)
            },
        }
        _write(done, record)  # last: the chunk counts as done from here
        records.append(record)
        shares = ", ".join(
            f"{camera} top spot {100 * share:.0f}%" for camera, share in record["top_spot_share"].items()
        )
        print(
            f"{source.name}: {frames} frames a camera in {wall / 60:.1f} min "
            f"({record['ms_per_camera_frame']} ms a camera-frame), {shares}",
            flush=True,
        )
    summary = {
        "run": str(args.run),
        "tracker": "v3",
        "compute_profile": args.compute_profile,
        "chunks_done": len(records),
        "chunks_total": len(chunk_dirs(args.run)),
        "wall_s": round(sum(r["wall_s"] for r in records), 1),
        "max_top_spot_share": {
            camera: max((r["top_spot_share"][camera] for r in records), default=0.0) for camera in CAMERAS
        },
        "chunks": records,
    }
    _write(args.out / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "chunks"}, indent=1))
    return summary


def assemble(run: Path, replayed: Path, work: Path, partial: bool = False) -> Dict[str, Any]:
    """WORK = RUN with each slice's V3 ball passes and ball record (see the module docstring)."""
    if work.exists():
        raise FileExistsError(f"{work} exists: give a new folder")
    sources = chunk_dirs(run)
    missing = [source.name for source in sources if not (replayed / source.name / "done.json").exists()]
    if missing and not partial:
        raise FileNotFoundError(f"V3 has not run {', '.join(missing)}: finish the run (or pass --partial)")
    work.mkdir(parents=True)
    (work / "inputs").symlink_to((run / "inputs").resolve(), target_is_directory=True)
    shutil.copy2(run / "state.json", work / "state.json")
    for source in sources:
        mine = replayed / source.name
        target = work / "slices" / source.name
        target.mkdir(parents=True)
        replaced = set()
        record: Optional[Dict[str, Any]] = None
        if (mine / "done.json").exists():
            record = _read(mine / "done.json")
            replaced = {f"ball_{camera}.json" for camera in CAMERAS}
        for path in source.iterdir():
            if path.name == "chunk.json" or path.name in replaced:
                continue
            (target / path.name).symlink_to(path.resolve(), target_is_directory=path.is_dir())
        for name in sorted(replaced):
            shutil.copy2(mine / name, target / name)
        meta = _read(source / "chunk.json")
        if record is not None:
            meta["ball"] = {
                **record["ball"],
                "tracker": "v3",
                "replay": {k: v for k, v in record.items() if k != "ball"},
            }
        else:
            meta["ball"] = {**(meta.get("ball") or {}), "tracker": "saved pass (not replayed)"}
        _write(target / "chunk.json", meta)
    out = {"work": str(work), "replayed": len(sources) - len(missing), "kept_saved": missing}
    print(json.dumps(out))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="track every saved slice's ball again with V3, both cameras (GPU)")
    r.add_argument("--run", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--ball-weights", type=Path, required=True)
    r.add_argument("--ball-proposer", type=Path, required=True)
    r.add_argument("--ball-config", type=Path, default=None, help="the ball config (default: the product's)")
    r.add_argument("--compute-profile", default="gpu")
    r.add_argument("--chunks", nargs="+", type=int, default=None, help="only these chunk indices (a spot check)")
    a = sub.add_parser("assemble", help="the run's slices with the V3 passes, for the finish")
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--replayed", type=Path, required=True)
    a.add_argument("--work", type=Path, required=True)
    a.add_argument("--partial", action="store_true", help="keep saved passes for slices V3 has not run (smoke test)")
    args = parser.parse_args(argv)
    if args.command == "run":
        for flag, path in (("--ball-weights", args.ball_weights), ("--ball-proposer", args.ball_proposer)):
            if not path.is_file():
                parser.error(f"{flag} {path} is not a file")
        run(args)
    else:
        assemble(args.run, args.replayed, args.work, args.partial)
    return 0


if __name__ == "__main__":
    sys.exit(main())
