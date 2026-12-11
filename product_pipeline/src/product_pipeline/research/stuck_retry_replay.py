"""Replay the stuck-camera retry (ball_stuck_retry.py) on a live run's saved slices: the check before switching it on.

The real retry code judges each saved slice's first ball pass and tracks the stuck cameras again over the whole-match
video, from the slice's warm-up to its end, exactly as gpu/match_chunks does inside a slice. Then the match can be
rebuilt with the kept passes and finished locally (deploy/aws/pilot/profile_finish.py) to compare the reports.

  retry (GPU):  python -m product_pipeline.research.stuck_retry_replay retry --run RUN --out OUT \
                    --ball-weights W [--compute-profile gpu] [--cameras right]
  assemble:     python -m product_pipeline.research.stuck_retry_replay assemble --run RUN --retried OUT --work WORK

RUN holds ``slices/chunk_*/{chunk.json, ball_<camera>.json}``, ``inputs/`` (left.mp4, right.mp4,
calibration_points.yaml, field_spec.yaml, camera_intrinsics.json) and ``state.json``, as profile_finish.py takes
them. ``retry`` writes ``OUT/chunk_*/{ball_<camera>.json (the pass to keep), stuck_retry.json}``, plus
``ball_<camera>_first_pass.json`` where a retry is kept, and ``OUT/summary.json``. It skips a chunk whose
``stuck_retry.json`` is there already, so a dropped Colab session picks up where it stopped. ``assemble`` makes WORK
for profile_finish.py: RUN's inputs and state, and RUN's slices with the kept passes and ``ball.stuck_retry`` in each
chunk.json (everything else linked, not copied).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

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


def game_args(run: Path, settings: Dict[str, Any], extra: Sequence[str] = ()) -> argparse.Namespace:
    from .. import run_game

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


def retry(args: argparse.Namespace) -> Dict[str, Any]:
    import numpy as np

    from .. import ball_stuck_retry, run_game
    from ..ball_tracking import (
        default_product_ball_track_config_path,
        load_ball_track_config,
        make_ball_detector,
        run_ball_tracking_single_camera,
    )
    from ..calibrate_field import load_field_spec, solve_field_calibration
    from ..compute_profile import resolve_compute_profile
    from ..gpu.match_chunks import Chunk

    settings = run_settings(args.run)
    game = game_args(args.run, settings, ["--ball-weights", str(args.ball_weights)])
    calibration = solve_field_calibration(game.calibration_points, game.field_spec)
    _config, transforms = run_game.image_point_transforms_for(game)
    field_spec = load_field_spec(game.field_spec)
    config = load_ball_track_config(args.ball_config or default_product_ball_track_config_path())
    profile = resolve_compute_profile(args.compute_profile)
    videos = {camera: args.run / "inputs" / f"{camera}.mp4" for camera in CAMERAS}

    def homography(camera: str):
        return np.asarray(calibration[f"{camera}_camera"]["homography_img_to_field"], dtype=np.float64)

    detector = None  # loaded at the first retry: a run with nothing stuck needs no model

    def shared_detector():
        nonlocal detector
        if detector is None:
            detector = make_ball_detector(args.ball_model_name, args.ball_weights, profile)
        return detector

    guards = {}

    def guard_for(camera: str, margin_m: float):
        if (camera, margin_m) not in guards:
            guards[camera, margin_m] = ball_stuck_retry.still_guard(
                videos[camera], homography(camera), field_spec, transforms.get(f"{camera}_camera"), margin_m
            )
        return guards[camera, margin_m]

    reports = []
    for source in chunk_dirs(args.run):
        if args.chunks is not None and int(source.name.split("_")[-1]) not in args.chunks:
            continue
        out = args.out / source.name
        done = out / "stuck_retry.json"
        if done.exists():
            reports.append(_read(done))
            print(f"{source.name}: done earlier", flush=True)
            continue
        chunk = Chunk(**_read(source / "chunk.json")["chunk"])
        payloads = {camera: _read(source / f"ball_{camera}.json") for camera in args.cameras}

        def retry_job(camera: str, ball_config, chunk=chunk):
            return lambda: run_ball_tracking_single_camera(
                video_path=videos[camera],
                camera_id=camera,
                weights_path=args.ball_weights,
                model_name=args.ball_model_name,
                homography_img_to_field=homography(camera),
                field_spec=field_spec,
                config=ball_config,
                image_point_transform=transforms.get(f"{camera}_camera"),
                compute_profile=profile,
                detector=shared_detector(),
                start_frame=chunk.ball_from,
                end_frame=chunk.end,
            )

        t0 = time.time()
        kept, report = ball_stuck_retry.retry_stuck_cameras(
            payloads, chunk.start, chunk.end, config, guard_for, retry_job, lambda jobs: [job() for job in jobs]
        )
        report = {**report, "chunk": asdict(chunk), "wall_s": round(time.time() - t0, 1)}
        for camera, entry in report["cameras"].items():
            if entry.get("kept") == "retry":
                _write(out / f"ball_{camera}_first_pass.json", payloads[camera])
            _write(out / f"ball_{camera}.json", kept[camera])
        _write(done, report)  # last: the chunk counts as done from here
        reports.append(report)
        line = ", ".join(
            f"{camera} {100 * entry['first_pass']['share']:.0f}%"
            + (f" -> {100 * entry['retry']['share']:.0f}% kept {entry['kept']}" if entry.get("retry") else "")
            + (f" ERROR {entry['error']}" if entry.get("error") else "")
            for camera, entry in report["cameras"].items()
        )
        print(f"{source.name}: {line} ({report['wall_s']:.0f} s)", flush=True)
    summary = {
        "run": str(args.run),
        "cameras": list(args.cameras),
        "compute_profile": args.compute_profile,
        "summary": ball_stuck_retry.summarize(reports, args.cameras),
        "chunks": reports,
    }
    _write(args.out / "summary.json", summary)
    print(json.dumps(summary["summary"], indent=1))
    return summary


def assemble(run: Path, retried: Path, work: Path) -> None:
    """WORK = RUN with each chunk's kept ball passes and its retry record (see the module docstring)."""
    if work.exists():
        raise FileExistsError(f"{work} exists: give a new folder")
    work.mkdir(parents=True)
    (work / "inputs").symlink_to((run / "inputs").resolve(), target_is_directory=True)
    shutil.copy2(run / "state.json", work / "state.json")
    for source in chunk_dirs(run):
        mine = retried / source.name
        record = mine / "stuck_retry.json"
        if not record.exists():
            raise FileNotFoundError(f"{record} is missing: the retry run did not finish {source.name}")
        target = work / "slices" / source.name
        target.mkdir(parents=True)
        replaced = {path.name for path in mine.glob("ball_*.json")}
        for path in source.iterdir():
            if path.name == "chunk.json" or path.name in replaced:
                continue
            (target / path.name).symlink_to(path.resolve(), target_is_directory=path.is_dir())
        for name in sorted(replaced):
            shutil.copy2(mine / name, target / name)
        meta = _read(source / "chunk.json")
        report = {k: v for k, v in _read(record).items() if k not in ("chunk", "wall_s")}
        meta["ball"] = {**(meta.get("ball") or {}), "stuck_retry": report}
        _write(target / "chunk.json", meta)
    print(f"assembled {work}: run deploy/aws/pilot/profile_finish.py --work {work} --out ... --report ...")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("retry", help="judge each saved slice and track its stuck cameras again (GPU)")
    r.add_argument("--run", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--ball-weights", type=Path, required=True)
    r.add_argument("--ball-model-name", default="rfdetr-base")
    r.add_argument("--ball-config", type=Path, default=None, help="the run's ball config (default: the product's)")
    r.add_argument("--compute-profile", default="gpu")
    r.add_argument("--cameras", nargs="+", choices=CAMERAS, default=list(CAMERAS))
    r.add_argument("--chunks", nargs="+", type=int, default=None, help="only these chunk indices (a spot check)")
    a = sub.add_parser("assemble", help="the run's slices with the kept passes, for profile_finish.py")
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--retried", type=Path, required=True)
    a.add_argument("--work", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "retry":
        if not args.ball_weights.is_file():
            parser.error(f"--ball-weights {args.ball_weights} is not a file")
        retry(args)
    else:
        assemble(args.run, args.retried, args.work)
    return 0


if __name__ == "__main__":
    sys.exit(main())
