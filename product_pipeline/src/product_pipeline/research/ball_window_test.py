"""Test ball weights on held-out windows: cut clips (Mac), track the ball (GPU), splice into bundles (Mac).

A new ball detector is compared with the current one on the windows people labelled touches in, which no
training data came from. Both weights run on the same clips, with the same code, on the same GPU, so the only
difference is the weights; ``splice`` then puts each weights' tracks into a copy of the match's bundle, and
``run_game --reuse-detections-from`` re-runs post-filter, fusion and everything after it on the Mac.

``pack``   cuts each camera's window, with ``preroll_s`` before it so the tracker has warmed up when the window
           starts, from the keyframe at or before that point (stream copy: the clip keeps the source's pixels),
           copies each match's calibration, and writes ``plan.json``. ``--cameras right`` packs one camera only.
``run``    for each weights file and each plan job, runs ``run_ball_tracking_single_camera`` exactly as
           ``run_game`` does (same calibration, transforms, promoted config and compute profile) with the clip's
           first frame declared, so frames keep the match's numbers. Results already written are skipped.
           ``--ball-config`` tries a tracker config in place of the promoted one, under labels of its own;
           ``--ball-proposer`` gives the weights a config with ``proposer_enabled`` needs. Each result keeps
           its wall time, and ``--log-sweeps`` its broad searches' model time. ``--ball-tracker v3`` runs
           ``ball_v3`` and keeps each clip's Stage 1 candidates beside its result (``<clip>.candidates.json.gz``),
           so a later solver version can be scored on the clip without the GPU.
``resolve`` re-solves V3 results from their saved candidates with today's solver (no detector, no GPU).
``splice`` copies a match bundle and replaces each camera's raw ball track inside the windows with a result.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

FPS = 30.0


def keyframes(video: Path, around_s: float, span_s: float = 12.0) -> List[int]:
    """Keyframe indices in ``[around_s - span_s, around_s + 1]`` (the pipeline's MP4s are constant 30 fps)."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-skip_frame",
            "nokey",
            "-show_entries",
            "frame=pts_time",
            "-of",
            "csv=p=0",
            "-read_intervals",
            f"{max(0.0, around_s - span_s)}%{around_s + 1.0}",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return keyframe_indices(out)


def keyframe_indices(ffprobe_csv: str) -> List[int]:
    """Frame indices from ffprobe's ``pts_time`` lines. A line can carry a trailing comma (side data on the first
    frame of a file): only the first field is read."""
    times = (line.split(",")[0].strip() for line in ffprobe_csv.split())
    return sorted({int(round(float(t) * FPS)) for t in times if t})


def plan_job(
    window_start_cam: int, window_end_cam: int, preroll_frames: int, frames_available: Sequence[int]
) -> Dict[str, int]:
    """Clip from the last keyframe at or before the pre-roll start to just past the window."""
    want = max(0, window_start_cam - preroll_frames)
    first = max(k for k in frames_available if k <= want)
    return {"first_frame": first, "start_frame": first, "window_start": window_start_cam, "end_frame": window_end_cam}


def cut_clip(video: Path, first_frame: int, frames: int, out: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            f"{first_frame / FPS + 0.01:.3f}",
            "-i",
            str(video),
            "-frames:v",
            str(frames),
            "-c",
            "copy",
            "-an",
            "-avoid_negative_ts",
            "make_zero",
            str(out),
        ],
        check=True,
    )


def pack(
    matches: Dict[str, Dict[str, Any]],
    out_dir: Path,
    preroll_s: float = 10.0,
    cameras: Sequence[str] = ("left", "right"),
) -> Dict[str, Any]:
    """``matches``: name -> {"run_dir", "windows": [[start, end] aligned frames]}."""
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    jobs: List[Dict[str, Any]] = []
    calibrations: Dict[str, Dict[str, str]] = {}
    for name, spec in matches.items():
        run_dir = Path(spec["run_dir"])
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        inputs = manifest["inputs"]
        calib_dir = out_dir / "calib" / name
        calib_dir.mkdir(parents=True, exist_ok=True)
        files = {}
        for key, target in (
            ("calibration_points", "calibration_points.yaml"),
            ("camera_intrinsics", "camera_intrinsics.json"),
            ("field_spec", "field_spec.yaml"),
        ):
            shutil.copyfile(inputs[key], calib_dir / target)
            files[key] = f"calib/{name}/{target}"
        files["undistort_mode"] = inputs.get("undistort_mode") or "fisheye"
        files["fisheye_balance"] = inputs.get("fisheye_balance")
        calibrations[name] = files
        alignment = manifest["alignment"]
        starts = {"left": int(alignment["left_start_frame"]), "right": int(alignment["right_start_frame"])}
        for w, (a, b) in enumerate(spec["windows"], start=1):
            for side in cameras:
                video = Path(inputs[f"{side}_video"])
                window_start, window_end = int(a) + starts[side], int(b) + starts[side]
                # A window at the start of the match has no room for a pre-roll: it starts cold, like the match.
                job = plan_job(
                    window_start,
                    window_end,
                    int(preroll_s * FPS),
                    keyframes(video, max(0.0, window_start / FPS - preroll_s)),
                )
                clip = out_dir / "clips" / f"{name}_w{w}_{side}.mp4"
                cut_clip(video, job["first_frame"], window_end - job["first_frame"] + 30, clip)
                jobs.append(
                    dict(
                        job,
                        match=name,
                        window=f"w{w}",
                        aligned_window=[int(a), int(b)],
                        camera=side,
                        clip=f"clips/{clip.name}",
                        source_video=str(video),
                    )
                )
    plan = {"preroll_s": preroll_s, "calibrations": calibrations, "jobs": jobs}
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    return plan


def run(
    pack_dir: Path,
    weights: Dict[str, Path],
    out_dir: Path,
    compute_profile_name: str = "gpu",
    order: Optional[Sequence[str]] = None,
    config_path: Optional[Path] = None,
    proposer_path: Optional[Path] = None,
    log_sweeps: bool = False,
    limit_frames: Optional[int] = None,
    matches: Optional[Sequence[str]] = None,
    tracker: str = "v2",
) -> None:
    """Track the ball on every plan job with every weights file; one JSON per (weights, job).
    ``limit_frames`` stops each clip early (a smoke test, not a result)."""
    import time

    from ..ball_tracking import (
        default_product_ball_track_config_path,
        load_ball_track_config,
        make_ball_detector,
        run_ball_tracking_single_camera,
    )
    from ..ball_v3.track import run_ball_tracking_v3_single_camera
    from ..compute_profile import resolve_compute_profile
    from ..video_frames import set_first_frame

    plan = json.loads((pack_dir / "plan.json").read_text(encoding="utf-8"))
    profile = resolve_compute_profile(compute_profile_name)
    config_path = config_path or default_product_ball_track_config_path()
    config = load_ball_track_config(config_path)
    if config.proposer_enabled and proposer_path is None:
        raise ValueError(f"{config_path} turns the ball proposer on: pass --ball-proposer weights")
    # With the proposer off the detector and tracker are called exactly as run_game calls them.
    v3 = tracker == "v3"
    if v3 and proposer_path is None:
        raise ValueError("--ball-tracker v3 needs the motion proposer: pass --ball-proposer weights")
    detector_kwargs: Dict[str, Any] = {"proposer_enabled": True} if config.proposer_enabled or v3 else {}
    tracker_kwargs: Dict[str, Any] = {"proposer_weights": proposer_path} if config.proposer_enabled or v3 else {}
    if log_sweeps and not v3:
        tracker_kwargs["log_sweeps"] = True
    track_camera = run_ball_tracking_v3_single_camera if v3 else run_ball_tracking_single_camera
    geometry = _geometry(pack_dir, plan)
    import numpy as np

    # Each clip with every weights file before the next clip, in ``order`` of matches, so a session that ends
    # early still leaves comparable pairs.
    rank = {name: i for i, name in enumerate(order or [])}
    jobs = sorted(plan["jobs"], key=lambda j: rank.get(j["match"], len(rank)))
    if matches:
        jobs = [j for j in jobs if j["match"] in set(matches)]
    detectors = {
        label: make_ball_detector("rfdetr-base", path, profile, **detector_kwargs) for label, path in weights.items()
    }
    for job in jobs:
        for label, weights_path in weights.items():
            detector = detectors[label]
            target = out_dir / label / f"{job['match']}_{job['window']}_{job['camera']}.json"
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            clip = pack_dir / job["clip"]
            set_first_frame(clip, int(job["first_frame"]))
            g = geometry[job["match"]]
            end_frame = int(job["end_frame"])
            if limit_frames is not None:
                end_frame = min(end_frame, int(job["start_frame"]) + int(limit_frames))
            extra = dict(tracker_kwargs)
            if v3:
                extra["candidates_out"] = target.parent / f"{target.stem}.candidates.json.gz"
            started = time.time()
            track = track_camera(
                video_path=clip,
                camera_id=job["camera"],
                weights_path=weights_path,
                model_name="rfdetr-base",
                homography_img_to_field=np.asarray(
                    g["calibration"][f"{job['camera']}_camera"]["homography_img_to_field"], dtype=np.float64
                ),
                field_spec=g["field_spec"],
                config=config,
                image_point_transform=g["transforms"].get(f"{job['camera']}_camera"),
                compute_profile=profile,
                detector=detector,
                start_frame=int(job["start_frame"]),
                end_frame=end_frame,
                **extra,
            )
            wall_s = round(time.time() - started, 1)
            sweeps = track.get("sweep_log") or []
            track["test"] = {
                "weights": label,
                "weights_path": str(weights_path),
                "config": str(config_path),
                "proposer": str(proposer_path) if config.proposer_enabled or v3 else None,
                "tracker": tracker,
                "wall_s": wall_s,
                "broad_search_model_s": round(sum(float(e.get("ms") or 0.0) for e in sweeps) / 1000.0, 1)
                if sweeps
                else None,
                "limit_frames": limit_frames,
                **job,
            }
            target.write_text(json.dumps(track), encoding="utf-8")
            found = sum(1 for f in track["frames"] if f.get("ball_detected"))
            print(f"{label} {target.name}: {found} ball frames, {wall_s} s")


def _geometry(pack_dir: Path, plan: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Each match's field spec, calibration and image-point transforms, from the pack's copies."""
    from ..calibrate_field import load_field_spec, solve_field_calibration
    from ..run_game import image_point_transforms_for

    geometry: Dict[str, Dict[str, Any]] = {}
    for name, files in plan["calibrations"].items():
        field_spec = load_field_spec(pack_dir / files["field_spec"])
        calibration = solve_field_calibration(pack_dir / files["calibration_points"], pack_dir / files["field_spec"])
        _, transforms = image_point_transforms_for(
            argparse.Namespace(
                calibration_points=pack_dir / files["calibration_points"],
                undistort_mode=files["undistort_mode"],
                camera_intrinsics=pack_dir / files["camera_intrinsics"],
                fisheye_balance=files["fisheye_balance"],
            )
        )
        geometry[name] = {"field_spec": field_spec, "calibration": calibration, "transforms": transforms}
    return geometry


def resolve(pack_dir: Path, results_dir: Path, out_dir: Path) -> List[str]:
    """Re-solve every V3 result in ``results_dir`` from its saved Stage 1 candidates with today's solver,
    writing a result in the same form to ``out_dir`` (same name, the run's ``test`` block kept)."""
    import gzip

    import numpy as np

    from ..ball_v3.solver import SOLVER_VERSION
    from ..ball_v3.track import track_from_candidates

    plan = json.loads((pack_dir / "plan.json").read_text(encoding="utf-8"))
    geometry = _geometry(pack_dir, plan)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for result in sorted(p for p in results_dir.glob("*.json") if not p.name.endswith(".candidates.json")):
        candidates = results_dir / f"{result.stem}.candidates.json.gz"
        if not candidates.exists():
            continue
        test = json.loads(result.read_text(encoding="utf-8"))["test"]
        with gzip.open(candidates, "rt", encoding="utf-8") as f:
            record = json.load(f)
        g = geometry[test["match"]]
        camera = test["camera"]
        track = track_from_candidates(
            record,
            camera_id=camera,
            homography_img_to_field=np.asarray(
                g["calibration"][f"{camera}_camera"]["homography_img_to_field"], dtype=np.float64
            ),
            field_spec=g["field_spec"],
            image_point_transform=g["transforms"].get(f"{camera}_camera"),
        )
        track["test"] = {**test, "resolved_from": str(candidates), "solver": SOLVER_VERSION}
        (out_dir / result.name).write_text(json.dumps(track), encoding="utf-8")
        done.append(result.name)
    return done


def splice(bundle: Path, results_dir: Path, match: str, out_bundle: Path) -> Dict[str, Any]:
    """Copy ``bundle`` (symlinking all but the raw ball tracks) and put the window frames of every result
    for ``match`` into each camera's raw ball track."""
    out_bundle.mkdir(parents=True, exist_ok=False)
    for item in bundle.iterdir():
        if not item.name.startswith("ball_tracks_"):
            (out_bundle / item.name).symlink_to(item.resolve())
    summary: Dict[str, Any] = {}
    for side in ("left", "right"):
        track = json.loads((bundle / f"ball_tracks_{side}_raw.json").read_text(encoding="utf-8"))
        by_index = {int(f["frame_index"]): i for i, f in enumerate(track["frames"])}
        replaced = 0
        for result in sorted(results_dir.glob(f"{match}_w*_{side}.json")):
            payload = json.loads(result.read_text(encoding="utf-8"))
            start = int(payload["test"]["window_start"])
            for frame in payload["frames"]:
                index = int(frame["frame_index"])
                if index >= start and index in by_index:
                    track["frames"][by_index[index]] = frame
                    replaced += 1
        track.setdefault("spliced", []).append({"results": str(results_dir), "frames": replaced})
        (out_bundle / f"ball_tracks_{side}_raw.json").write_text(json.dumps(track), encoding="utf-8")
        summary[side] = replaced
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--match", action="append", required=True, help="NAME=RUN_DIR:START-END[,START-END]")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--preroll-s", type=float, default=10.0)
    p.add_argument("--cameras", default="left,right", help="Cameras to cut, e.g. right.")
    r = sub.add_parser("run")
    r.add_argument("--pack-dir", type=Path, required=True)
    r.add_argument("--weights", action="append", required=True, help="LABEL=PATH; repeat.")
    r.add_argument("--out-dir", type=Path, required=True)
    r.add_argument("--compute-profile", default="gpu")
    r.add_argument("--order", default="", help="Matches to run first, e.g. qf2,qf1.")
    r.add_argument("--ball-config", type=Path, default=None, help="Tracker config in place of the promoted one.")
    r.add_argument("--ball-proposer", type=Path, default=None, help="Proposer weights, for a proposer config.")
    r.add_argument("--log-sweeps", action="store_true", help="Keep each broad search's model time.")
    r.add_argument("--limit-frames", type=int, default=None, help="Stop each clip early (smoke test).")
    r.add_argument("--matches", default="", help="Only these matches, e.g. qf2.")
    r.add_argument("--ball-tracker", choices=("v2", "v3"), default="v2", help="v3: ball_v3 (needs --ball-proposer).")
    v = sub.add_parser("resolve", help="Re-solve V3 results from their saved candidates with today's solver.")
    v.add_argument("--pack-dir", type=Path, required=True)
    v.add_argument("--results-dir", type=Path, required=True, help="One label's results (with *.candidates.json.gz).")
    v.add_argument("--out-dir", type=Path, required=True)
    s = sub.add_parser("splice")
    s.add_argument("--bundle", type=Path, required=True)
    s.add_argument("--results-dir", type=Path, required=True, help="One weights label's results folder.")
    s.add_argument("--match", required=True)
    s.add_argument("--out-bundle", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "pack":
        matches = {}
        for spec in args.match:
            name, _, rest = spec.partition("=")
            run_dir, _, windows = rest.rpartition(":")
            matches[name] = {
                "run_dir": run_dir,
                "windows": [[int(x) for x in w.split("-")] for w in windows.split(",")],
            }
        plan = pack(matches, args.out_dir, args.preroll_s, cameras=[c for c in args.cameras.split(",") if c])
        print(
            json.dumps(
                [{k: j[k] for k in ("match", "window", "camera", "first_frame", "end_frame")} for j in plan["jobs"]]
            )
        )
    elif args.command == "run":
        weights = {label: Path(path) for label, _, path in (w.partition("=") for w in args.weights)}
        run(
            args.pack_dir,
            weights,
            args.out_dir,
            args.compute_profile,
            [m for m in args.order.split(",") if m],
            config_path=args.ball_config,
            proposer_path=args.ball_proposer,
            log_sweeps=args.log_sweeps,
            limit_frames=args.limit_frames,
            matches=[m for m in args.matches.split(",") if m],
            tracker=args.ball_tracker,
        )
    elif args.command == "resolve":
        print(json.dumps(resolve(args.pack_dir, args.results_dir, args.out_dir)))
    else:
        print(json.dumps(splice(args.bundle, args.results_dir, args.match, args.out_bundle)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
