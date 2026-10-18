"""Why the ball tracker runs its broad searches, and whether they pay off (BALL_SWEEP_BUDGET_2026_10.md).

`track` runs the production ball tracker on one camera of a match with the search log on
(`log_sweeps`: one record per detector search, local or broad) and writes the camera's ball
timeline next to the log. The log only records, so the timeline is the one a normal run gives.

  DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=product_pipeline/src \\
  caffeinate -i .vision/bin/python -m product_pipeline.research.ball_sweep_budget track --camera left \\
    --left-video <cam0.mp4> --right-video <cam1.mp4> --calibration-points <calibration.yaml> \\
    --camera-intrinsics <intrinsics.json> --field-spec product_pipeline/calibration/field_37_25x27_75.yaml \\
    --undistort-mode fisheye --fisheye-balance 0.0 --start 9000 --frames 1800 --output-dir <run>

`analyze` joins both cameras' logs with their timelines projected to the pitch and writes
`budget.json` and figures into the run folder (same calibration arguments, `--run-dir <run>`).

`gate-check` tests the cross-camera gate on one camera pair of paired_benchmark_v2 against its
ground-truth labels, from an existing benchmark run (`--pair`, `--runs-root`, `--gt-root`).

Short warm-ups with the static spots known (BALL_WARMUP_SPOTS_2026_10.md): `track --warm-up-frames N`
tracks N frames before `--start` first, `--survey-frames M` runs the survey-only warm-up over the M frames
before those, and `--seed-static-spots` hands the tracker spots learned elsewhere (`--warm-up-pitch-guard-m`
keeps both to static spots that far off the pitch); `analyze` then reports
the frames from `--start` on and prices the warm-up apart. `survey` runs the survey-only warm-up alone and
writes the spots it learned as a hand-over file. `warm-up-compare` sets runs side by side: the cost and
the ball shown in each stretch, and when each known piece of junk stopped being followed.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from product_pipeline.ball_track_manager_v2 import BallTrackConfig, BallTrackManagerV2
from product_pipeline.ball_tracking import default_product_ball_track_config_path, load_ball_track_config
from product_pipeline.calibrate_field import load_field_spec, solve_field_calibration
from product_pipeline.field_of_play import build_field_of_play_mask
from product_pipeline.io_models import FieldSpec
from product_pipeline.metric_projection import ImagePointTransform, transform_points

CAMERAS = ("left", "right")
OTHER = {"left": "right", "right": "left"}
LOCAL_TRIGGERS = ("local", "pending_local")
# Model-call time on a T4 with 4 CPUs (AWS g4dn.xlarge), gpu profile, by traced batch size: the broad
# searches' traces of 8, 16, 24 and 32 tiles and the local search's single crop (9.5-10 ms), as measured
# on the tracker's real QF-1 inputs (GPU_COMPUTE_PROFILE_2026_10_13.md, 2026-10-15).
T4_CALL_MS = {1: 10.0, 8: 61.0, 16: 118.0, 24: 178.0, 32: 236.0}
GATE_DISTANCES_M = (5.0, 10.0, 15.0)
# An acquisition lasts when the camera then shows the same track in at least 15 of the next 30 frames.
LASTING_WINDOW, LASTING_FRAMES = 30, 15
# A stationary object: candidates taken again and again within the static-spot wander for 10 s or more.
STATIONARY_PX, STATIONARY_FRAMES = 6.0, 300
OFF_PITCH_M = 0.5
# Live split processing (gpu/live_slices.py, gpu/match_chunks.py on feature/live-processing).
BALL_WARMUP_FRAMES, SLICE_FRAMES, TAIL_FRAMES, TAIL_WINDOW_FRAMES, ALIGN_FRAMES = 960, 4440, 1200, 6240, 120


def _calibration_args(args: argparse.Namespace):
    """run_game's own reading of the calibration: the homographies and per-camera image-point transforms."""
    from product_pipeline import run_game

    game_args = run_game.build_parser().parse_args(
        [
            "--left-video",
            str(args.left_video),
            "--right-video",
            str(args.right_video),
            "--calibration-points",
            str(args.calibration_points),
            "--field-spec",
            str(args.field_spec),
            "--output-dir",
            "/tmp/unused",
            *(["--camera-intrinsics", str(args.camera_intrinsics)] if args.camera_intrinsics else []),
            *(["--undistort-mode", str(args.undistort_mode)] if args.undistort_mode else []),
            *(["--fisheye-balance", str(args.fisheye_balance)] if args.fisheye_balance is not None else []),
        ]
    )
    _, transforms = run_game.image_point_transforms_for(game_args)
    calibration = solve_field_calibration(args.calibration_points, args.field_spec)
    homographies = {
        camera: np.asarray(calibration[f"{camera}_camera"]["homography_img_to_field"], dtype=np.float64)
        for camera in CAMERAS
    }
    return homographies, {camera: transforms.get(f"{camera}_camera") for camera in CAMERAS}


def _git(*argv: str) -> str:
    try:
        return subprocess.run(["git", *argv], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _spots_path(path: Optional[Path], camera: str) -> Optional[Path]:
    """A static-spot file for one camera: "{camera}" in the path stands for left or right."""
    return None if path is None else Path(str(path).replace("{camera}", camera))


def track(args: argparse.Namespace) -> int:
    from product_pipeline.ball_tracking import load_static_spots, run_ball_tracking_single_camera
    from product_pipeline.compute_profile import resolve_compute_profile

    homographies, transforms = _calibration_args(args)
    field_spec = load_field_spec(args.field_spec)
    config_path = args.ball_config or default_product_ball_track_config_path()
    config = load_ball_track_config(config_path)
    profile = resolve_compute_profile(args.compute_profile)
    videos = {"left": args.left_video, "right": args.right_video}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    git = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
    }
    # The analysed stretch starts at --start; a warm-up runs before it (survey-only first, then tracked).
    tracked_from = int(args.start) - int(args.warm_up_frames)
    survey_from = tracked_from - int(args.survey_frames) if args.survey_frames else None
    if min(tracked_from, tracked_from if survey_from is None else survey_from) < 0:
        raise ValueError(f"The warm-up would start before frame 0 ({survey_from or tracked_from})")
    for camera in CAMERAS if args.camera == "both" else (args.camera,):
        seed_path = _spots_path(args.seed_static_spots, camera)
        started = time.time()
        result = run_ball_tracking_single_camera(
            video_path=videos[camera],
            camera_id=camera,
            weights_path=args.weights,
            model_name=args.model_name,
            homography_img_to_field=homographies[camera],
            field_spec=field_spec,
            config=config,
            image_point_transform=transforms[camera],
            compute_profile=profile,
            start_frame=tracked_from,
            end_frame=int(args.start) + int(args.frames),
            log_sweeps=True,
            survey_from=survey_from,
            seed_static_spots=None if seed_path is None else load_static_spots(seed_path, camera),
            survey_global_tiles=bool(args.survey_global_tiles),
            warm_up_pitch_guard_m=args.warm_up_pitch_guard_m,
            warm_up_confirm_frames=args.warm_up_confirm_frames,
        )
        wall_s = time.time() - started
        log = result.pop("sweep_log")
        with (args.output_dir / f"sweep_log_{camera}.jsonl").open("w", encoding="utf-8") as f:
            for record in log:
                f.write(json.dumps(record) + "\n")
        (args.output_dir / f"ball_{camera}.json").write_text(json.dumps(result), encoding="utf-8")
        manifest = {
            "camera": camera,
            "video": str(videos[camera]),
            "start_frame": int(args.start),
            "frames": int(args.frames),
            "warm_up_frames": int(args.warm_up_frames),
            "survey_frames": int(args.survey_frames),
            "tracked_from": tracked_from,
            "survey_from": survey_from,
            "survey_global_tiles": bool(args.survey_global_tiles),
            "seed_static_spots": None if seed_path is None else str(seed_path),
            "warm_up_pitch_guard_m": args.warm_up_pitch_guard_m,
            "warm_up_confirm_frames": args.warm_up_confirm_frames,
            "ball_config": str(config_path),
            "weights": str(args.weights),
            "compute_profile": profile.to_dict(),
            "calibration_points": str(args.calibration_points),
            "camera_intrinsics": str(args.camera_intrinsics),
            "undistort_mode": args.undistort_mode,
            "fisheye_balance": args.fisheye_balance,
            "wall_s": round(wall_s, 1),
            "searches_logged": len(log),
            **git,  # as the run started
            "machine": platform.platform(),
            "argv": sys.argv,
        }
        (args.output_dir / f"manifest_{camera}.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        print(json.dumps({k: manifest[k] for k in ("camera", "wall_s", "searches_logged")}), flush=True)
    return 0


def survey(args: argparse.Namespace) -> int:
    """The survey-only warm-up alone, over frames --start to --end of one camera's video: the static spots
    it learns, written as a hand-over file (`track --seed-static-spots`, run_ball_track_v2 --seed-static-spots).
    The field-of-play filter comes from --field-of-play-mask, or from the calibration as `track` builds it."""
    from product_pipeline.ball_tracking import make_ball_detector
    from product_pipeline.compute_profile import resolve_compute_profile
    from product_pipeline.field_of_play import load_field_of_play_mask
    from product_pipeline.video_frames import frame_reader

    config_path = args.ball_config or default_product_ball_track_config_path()
    config = load_ball_track_config(config_path)
    if args.no_field_of_play:
        config = replace(config, field_of_play_filter_enabled=False)
    video = args.video or {"left": args.left_video, "right": args.right_video}[args.camera]
    if video is None:
        raise ValueError("Pass --video, or the camera's video with the calibration arguments")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    field_of_play = None
    if config.field_of_play_filter_enabled:
        if args.field_of_play_mask is not None:
            field_of_play = load_field_of_play_mask(args.field_of_play_mask)
        elif args.calibration_points is not None:
            homographies, transforms = _calibration_args(args)
            field_of_play = build_field_of_play_mask(
                width,
                height,
                homographies[args.camera],
                load_field_spec(args.field_spec),
                transforms[args.camera],
                margin_m=float(config.field_of_play_margin_m),
            )
        else:
            raise ValueError("The config filters the field of play: pass --field-of-play-mask or the calibration")
    profile = resolve_compute_profile(args.compute_profile)
    manager = BallTrackManagerV2(
        detector=make_ball_detector(args.model_name, args.weights, profile),
        frame_width=width,
        frame_height=height,
        config=config,
        field_of_play=field_of_play,
        batch_tiles=profile.batch_ball_tiles,
        log_sweeps=True,
    )
    started = time.time()
    read = frame_reader(cap, Path(video), int(args.start), int(args.end))
    frame_index = int(args.start)
    while True:
        ok, frame = read()
        if not ok:
            break
        manager.survey_step(frame, frame_index, global_tiles=bool(args.global_tiles))
        frame_index += 1
    cap.release()
    if frame_index < int(args.end):
        raise RuntimeError(f"{video} ended at frame {frame_index}, before {args.end}")
    log = manager.sweep_log or []
    result = {
        "camera_id": args.camera,
        "video": str(video),
        "survey_from": int(args.start),
        "survey_to": int(args.end),
        "surveys": int(manager.stats.get("warmup_surveys", 0)),
        "global_surveys": int(manager.stats.get("warmup_global_surveys", 0)),
        "t4_model_ms": round(sum(t4_call_ms(int(r["tiles"])) for r in log)),
        "wall_s": round(time.time() - started, 1),
        # The hand-over: the spots known when tracking would start at --end.
        "static_spots": [
            {"x_px": float(s["x"]), "y_px": float(s["y"]), "first_frame": int(s["first"]), "last_frame": int(s["last"])}
            for s in manager.static_spots
        ],
        "learned": [{"frame": int(r["frame"]), "xy": xy} for r in log for xy in r.get("new_static_spot_xy", [])],
        "places_still_watched": len(manager.static_cells),
        "ball_config": str(config_path),
        "field_of_play": (
            None if field_of_play is None else str(args.field_of_play_mask or f"calibration {args.calibration_points}")
        ),
        "weights": str(args.weights),
        "compute_profile": profile.to_dict(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "argv": sys.argv,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("camera_id", "surveys", "static_spots", "wall_s")}), flush=True)
    return 0


# ---- geometry: what each camera sees of the ground ------------------------------------------------


def t4_call_ms(tiles: int) -> float:
    """Model-call time of one search on a T4: one crop, or broad tiles in the smallest trace that holds them."""
    if tiles <= 1:
        return T4_CALL_MS[1]
    full, rest = divmod(int(tiles), 32)
    return full * T4_CALL_MS[32] + (T4_CALL_MS[min(s for s in (8, 16, 24, 32) if s >= rest)] if rest else 0.0)


@dataclass(frozen=True)
class PitchGrid:
    """Square cells over the pitch and its surroundings, in pitch metres."""

    x0: float
    y0: float
    cell: float
    cols: int
    rows: int

    @classmethod
    def around(cls, field_spec: FieldSpec, margin_m: float = 30.0, cell_m: float = 0.1) -> "PitchGrid":
        cols = int(math.ceil((field_spec.length_m + 2 * margin_m) / cell_m))
        rows = int(math.ceil((field_spec.width_m + 2 * margin_m) / cell_m))
        return cls(-margin_m, -margin_m, cell_m, cols, rows)

    def centres(self) -> np.ndarray:
        xs = self.x0 + (np.arange(self.cols) + 0.5) * self.cell
        ys = self.y0 + (np.arange(self.rows) + 0.5) * self.cell
        gx, gy = np.meshgrid(xs, ys)
        return np.stack([gx.ravel(), gy.ravel()], axis=1)

    def lookup(self, values: np.ndarray, x: float, y: float) -> Tuple[Any, float]:
        """The value at the cell holding (x, y), clamped to the grid, and how far outside the grid the point is."""
        col = int(math.floor((x - self.x0) / self.cell))
        row = int(math.floor((y - self.y0) / self.cell))
        x1, y1 = self.x0 + self.cols * self.cell, self.y0 + self.rows * self.cell
        beyond = math.hypot(max(0.0, self.x0 - x, x - x1), max(0.0, self.y0 - y, y - y1))
        return values[min(max(row, 0), self.rows - 1), min(max(col, 0), self.cols - 1)], beyond

    def contains(self, mask: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """For each point, whether it falls in a True cell of `mask` (False off the grid)."""
        cols = np.floor((xy[:, 0] - self.x0) / self.cell).astype(np.int64)
        rows = np.floor((xy[:, 1] - self.y0) / self.cell).astype(np.int64)
        on_grid = (cols >= 0) & (cols < self.cols) & (rows >= 0) & (rows < self.rows)
        out = np.zeros(len(xy), dtype=bool)
        out[on_grid] = mask[rows[on_grid], cols[on_grid]]
        return out


def _homography_sign(homography: np.ndarray, field_spec: FieldSpec) -> float:
    """Sign of the homogeneous scale for ground points in front of the camera (the pitch centre's)."""
    centre = np.linalg.inv(homography) @ np.array([field_spec.length_m / 2.0, field_spec.width_m / 2.0, 1.0])
    return float(np.sign(centre[2]))


def raw_pixels_of_ground(
    points_xy: np.ndarray, homography: np.ndarray, transform: Optional[ImagePointTransform], field_spec: FieldSpec
) -> Tuple[np.ndarray, np.ndarray]:
    """Where ground points appear in the raw frame (the tracker's projection run backwards) and which are valid:
    in front of the camera, and mapping back to the same undistorted pixel (a fisheye model folds back on
    itself beyond its field of view)."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        hom = np.c_[points_xy, np.ones(len(points_xy))] @ np.linalg.inv(homography).T
        in_front = np.sign(hom[:, 2]) == _homography_sign(homography, field_spec)
        undistorted = hom[:, :2] / hom[:, 2:3]
        if transform is None or transform.mode == "none":
            return undistorted, in_front & np.isfinite(undistorted).all(axis=1)
        normalized = np.c_[undistorted, np.ones(len(undistorted))] @ np.linalg.inv(transform.P).T
        normalized = normalized[:, :2] / normalized[:, 2:3]
        finite = np.isfinite(normalized).all(axis=1) & (np.abs(normalized) < 1e6).all(axis=1)
        normalized[~finite] = 0.0
        if transform.mode == "fisheye":
            raw = cv2.fisheye.distortPoints(
                normalized.reshape(-1, 1, 2).astype(np.float64), transform.K, transform.dist.reshape(-1, 1)
            ).reshape(-1, 2)
        else:
            raw, _ = cv2.projectPoints(
                np.c_[normalized, np.ones(len(normalized))], np.zeros(3), np.zeros(3), transform.K, transform.dist
            )
            raw = raw.reshape(-1, 2)
        back = transform_points(raw, transform).astype(np.float64)
        round_trip = np.linalg.norm(back - undistorted, axis=1) < 1.0
    return raw, in_front & finite & np.isfinite(raw).all(axis=1) & round_trip


def ground_points_of_pixels(
    pixels_xy: np.ndarray, homography: np.ndarray, transform: Optional[ImagePointTransform], field_spec: FieldSpec
) -> Tuple[np.ndarray, np.ndarray]:
    """The tracker's own projection of raw pixels to the ground, with the in-front check of field_of_play."""
    ground = transform_points(pixels_xy, transform).astype(np.float64)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        projected = np.c_[ground, np.ones(len(ground))] @ np.asarray(homography, dtype=np.float64).T
        xy = projected[:, :2] / projected[:, 2:3]
    in_front = np.sign(projected[:, 2]) == np.sign(
        np.linalg.solve(homography, [field_spec.length_m / 2.0, field_spec.width_m / 2.0, 1.0])[2]
    )
    return xy, in_front & np.isfinite(xy).all(axis=1)


def ground_footprint(
    grid: PitchGrid,
    width: int,
    height: int,
    homography: np.ndarray,
    transform: Optional[ImagePointTransform],
    field_spec: FieldSpec,
) -> np.ndarray:
    """Grid cells whose ground point lies inside the camera's raw frame."""
    raw, ok = raw_pixels_of_ground(grid.centres(), homography, transform, field_spec)
    inside = ok & (raw[:, 0] >= 0) & (raw[:, 0] < width) & (raw[:, 1] >= 0) & (raw[:, 1] < height)
    return inside.reshape(grid.rows, grid.cols)


def distance_outside(grid: PitchGrid, footprint: np.ndarray) -> np.ndarray:
    """Metres from each cell to the nearest cell the camera sees (0 inside its view)."""
    from scipy.ndimage import distance_transform_edt

    return distance_transform_edt(~footprint, sampling=grid.cell)


def searched_tiles(
    width: int,
    height: int,
    homography: np.ndarray,
    transform: Optional[ImagePointTransform],
    field_spec: FieldSpec,
    config: BallTrackConfig,
) -> Dict[str, List[Tuple[str, np.ndarray]]]:
    """The tiles each broad search runs on this camera: the tracker's own grids, less those off the pitch."""
    mask = None
    if config.field_of_play_filter_enabled:
        mask = build_field_of_play_mask(
            width, height, homography, field_spec, transform, margin_m=float(config.field_of_play_margin_m)
        )
    manager = BallTrackManagerV2(
        detector=None, frame_width=width, frame_height=height, config=config, field_of_play=mask
    )

    def on_pitch(tiles):
        return [(tile_id, box) for tile_id, box in tiles if mask is None or mask.overlaps_box(box)]

    return {"global": on_pitch(manager._build_tiles()), "full_frame": on_pitch(manager._build_full_frame_tiles())}


def tile_ground_samples(
    tiles: List[Tuple[str, np.ndarray]],
    homography: np.ndarray,
    transform: Optional[ImagePointTransform],
    field_spec: FieldSpec,
    margin_m: float = 3.0,
    step_px: int = 8,
) -> List[Tuple[str, np.ndarray]]:
    """Each tile's pitch (within margin_m), as ground points under an 8-px grid of its pixels."""
    out = []
    for tile_id, box in tiles:
        xs = np.arange(float(box[0]) + step_px / 2.0, float(box[2]), step_px)
        ys = np.arange(float(box[1]) + step_px / 2.0, float(box[3]), step_px)
        gx, gy = np.meshgrid(xs, ys)
        xy, ok = ground_points_of_pixels(np.stack([gx.ravel(), gy.ravel()], axis=1), homography, transform, field_spec)
        ok &= (xy[:, 0] >= -margin_m) & (xy[:, 0] <= field_spec.length_m + margin_m)
        ok &= (xy[:, 1] >= -margin_m) & (xy[:, 1] <= field_spec.width_m + margin_m)
        out.append((tile_id, xy[ok]))
    return out


# A gated search could still run the tiles where the ball would come into view: those whose pitch lies
# within this band beyond the nearest point of the view to the other camera's ball.
ENTRY_BAND_M = 5.0


def entry_tile_count(samples: List[Tuple[str, np.ndarray]], ball_xy: Sequence[float], outside_m: float) -> int:
    reach = float(outside_m) + ENTRY_BAND_M
    bx, by = float(ball_xy[0]), float(ball_xy[1])
    return sum(1 for _tile, xy in samples if len(xy) and float(np.min(np.hypot(xy[:, 0] - bx, xy[:, 1] - by))) <= reach)


# ---- joining the logs ----------------------------------------------------------------------------

# When the other camera "holds a confident track", by its timeline. `shown`: it reports a ball, detected
# or coasting; `detected`: a detection in this frame; `detected_live`: as the tracker sees it live, so
# also the positions dropped after the run as a static object (a live gate cannot know those yet).
CONFIDENCE: Dict[str, Callable[[Dict[str, Any]], bool]] = {
    "shown": lambda p: not p["static"],
    "detected": lambda p: not p["static"] and p["source"] == "detection",
    "detected_live": lambda p: p["source"] == "detection",
}


def _read_camera(run_dir: Path, camera: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    log = [json.loads(line) for line in (run_dir / f"sweep_log_{camera}.jsonl").read_text().splitlines() if line]
    ball = json.loads((run_dir / f"ball_{camera}.json").read_text())
    return log, ball


def _read_manifest(run_dir: Path, camera: str) -> Dict[str, Any]:
    path = run_dir / f"manifest_{camera}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _stretch_start(manifest: Dict[str, Any], ball: Dict[str, Any]) -> int:
    """The first frame of the stretch a run reports on; frames before it are its warm-up."""
    if manifest.get("start_frame") is not None:
        return int(manifest["start_frame"])
    return min(int(f["frame_index"]) for f in ball["frames"])


def split_warm_up(
    log: List[Dict[str, Any]], ball: Dict[str, Any], start: int
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """A run's searches and frames from `start` on, and what its warm-up before `start` ran and cost:
    the survey-only warm-up's surveys, then the tracked warm-up frames."""
    before = [r for r in log if int(r["frame"]) < start]
    surveys = [r for r in before if r["trigger"].startswith("warmup")]
    tracked = [r for r in before if not r["trigger"].startswith("warmup")]
    tracked_frames = [f for f in ball["frames"] if int(f["frame_index"]) < start]
    survey_ms = sum(t4_call_ms(int(r["tiles"])) for r in surveys)
    tracked_ms = sum(t4_call_ms(int(r["tiles"])) for r in tracked)
    warm_up = {
        "surveys": sum(1 for r in surveys if r["trigger"] == "warmup_survey"),
        "global_surveys": sum(1 for r in surveys if r["trigger"] == "warmup_global_survey"),
        "survey_t4_ms": round(survey_ms),
        "tracked_frames": len(tracked_frames),
        "tracked_t4_ms": round(tracked_ms),
        "tracked_t4_ms_per_frame": round(tracked_ms / len(tracked_frames), 1) if tracked_frames else None,
        "tracked_frames_shown": sum(1 for f in tracked_frames if f.get("ball_detected")),
        "t4_model_ms": round(survey_ms + tracked_ms),
        "static_spots_learned": [
            {"frame": int(r["frame"]), "xy": xy} for r in before for xy in r.get("new_static_spot_xy", [])
        ],
        "static_spots_seeded": int((ball.get("warm_up") or {}).get("static_spots_seeded") or 0),
    }
    provisional = [{"frame": int(r["frame"]), "xy": xy} for r in before for xy in r.get("new_provisional_spot_xy", [])]
    if provisional:
        warm_up["static_spots_provisional"] = provisional
    after = [r for r in log if int(r["frame"]) >= start]
    return after, {**ball, "frames": [f for f in ball["frames"] if int(f["frame_index"]) >= start]}, warm_up


def ball_positions(
    ball: Dict[str, Any], homography: np.ndarray, transform: Optional[ImagePointTransform], field_spec: FieldSpec
) -> Dict[int, Dict[str, Any]]:
    """Each frame's ball on the pitch (unclamped ground projection), with what kind of sighting it is."""
    out: Dict[int, Dict[str, Any]] = {}
    for frame in ball["frames"]:
        index = int(frame["frame_index"])
        if frame.get("ball_detected"):
            out[index] = {
                "xy": [float(v) for v in frame["ball_xy_m_unclamped"]],
                "source": str(frame["source"]),
                "score": float(frame["score"]),
                "track_id": int(frame["track_id"]),
                "static": False,
            }
        elif frame.get("dropped_on_static_spot_px") is not None:
            xy, _ok = ground_points_of_pixels(
                np.asarray([frame["dropped_on_static_spot_px"]], dtype=np.float64), homography, transform, field_spec
            )
            out[index] = {"xy": [float(v) for v in xy[0]], "source": "detection", "score": None, "static": True}
    return out


def _acquisition_lasts(
    record: Dict[str, Any], shown_track: Dict[int, int], records_by_frame: Dict[int, List[Dict[str, Any]]]
) -> bool:
    """Whether a search's candidate became a track the camera then showed in 15 of the next 30 frames."""
    frame, track_id = int(record["frame"]), record.get("ball_track_id")
    if record["outcome"] == "probation":  # committed (or not) by the next frame's confirming search
        commits = [r for r in records_by_frame.get(frame + 1, []) if r["outcome"] == "ball"]
        if not commits:
            return False
        frame, track_id = frame + 1, commits[0]["ball_track_id"]
    if track_id is None:
        return False
    shown = sum(1 for t in range(frame, frame + LASTING_WINDOW) if shown_track.get(t) == track_id)
    return shown >= LASTING_FRAMES


def live_slice_starts(total_frames: int) -> List[int]:
    """First frames of the slices live split processing cuts a whole match into once it is recorded: 2.5-min
    slices, then 40-s tail slices for the last 6,240 frames (LivePlan, gpu/live_slices.py)."""
    starts, start = [], 0
    tail_from = max(0, total_frames - TAIL_WINDOW_FRAMES)
    tail_from -= tail_from % ALIGN_FRAMES
    while start < tail_from:
        starts.append(start)
        start = min(start + SLICE_FRAMES, tail_from)
    while start < total_frames:
        starts.append(start)
        start = min(start + TAIL_FRAMES, total_frames)
    return starts


def _share(part: float, whole: float) -> float:
    return round(part / whole, 4) if whole else 0.0


def analyze_camera(
    camera: str,
    log: List[Dict[str, Any]],
    ball: Dict[str, Any],
    other_positions: Dict[int, Dict[str, Any]],
    distance_map: np.ndarray,
    grid: PitchGrid,
    tile_samples: Dict[str, List[Tuple[str, np.ndarray]]],
    metres_off_pitch: Callable[[Sequence[float]], float],
    raw_pixel_of: Callable[[Sequence[float]], Optional[Tuple[float, float]]],
) -> Dict[str, Any]:
    """One camera's search budget, joined with what the other camera held one frame earlier.
    `metres_off_pitch` maps a raw pixel to how far outside the pitch its ground point lies (0 on it);
    `raw_pixel_of` maps a pitch point to this camera's raw pixel (None where it cannot see it)."""
    records_by_frame: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for record in log:
        records_by_frame[int(record["frame"])].append(record)
    shown_track = {int(f["frame_index"]): int(f["track_id"]) for f in ball["frames"] if f.get("ball_detected")}
    first_frame = min(int(f["frame_index"]) for f in ball["frames"])
    frames = len(ball["frames"])

    def cost(record):
        return t4_call_ms(int(record["tiles"]))

    total_ms = sum(cost(r) for r in log)
    broad = [r for r in log if r["trigger"] not in LOCAL_TRIGGERS]
    broad_ms = sum(cost(r) for r in broad)
    later_ms = sum(cost(r) for r in log if int(r["frame"]) - first_frame >= BALL_WARMUP_FRAMES)

    # The other camera's ball one frame earlier, and how far outside this camera's view it is.
    def other_at(frame: int) -> Optional[Dict[str, Any]]:
        return other_positions.get(frame - 1)

    def outside_m(position: Dict[str, Any]) -> float:
        inside, beyond = grid.lookup(distance_map, *position["xy"])
        return float(inside) + beyond

    def entry_tiles_for(record) -> int:  # the tiles a gated search would still run: where the ball comes in
        position = other_at(int(record["frame"]))
        samples = tile_samples["full_frame" if "full_frame" in record["trigger"] else "global"]
        return entry_tile_count(samples, position["xy"], outside_m(position))

    # The gate would skip searches for the ball, not the static-spot survey: that looks for static objects
    # and is what frees a camera locked on one.
    gateable = [r for r in broad if r["trigger"] != "survey"]
    gate: Dict[str, Dict[str, Any]] = {}
    for level, confident in CONFIDENCE.items():
        gate[level] = {}
        for distance in GATE_DISTANCES_M:
            gated = [
                r
                for r in gateable
                if (p := other_at(int(r["frame"]))) is not None and confident(p) and outside_m(p) > distance
            ]
            gated_ms = sum(cost(r) for r in gated)
            entry = [entry_tiles_for(r) for r in gated]
            kept_ms = sum(t4_call_ms(n) for n in entry if n)
            taken = [r for r in gated if r["outcome"] in ("ball", "probation")]
            gate[level][f"{distance:g}m"] = {
                "gated_searches": len(gated),
                "gated_t4_ms": round(gated_ms),
                "share_of_broad_time": _share(gated_ms, broad_ms),
                "share_of_ball_model_time": _share(gated_ms, total_ms),
                "later_frames_share_of_ball_model_time": _share(
                    sum(cost(r) for r in gated if int(r["frame"]) - first_frame >= BALL_WARMUP_FRAMES), later_ms
                ),
                "entry_tiles_per_gated_search": round(float(np.mean(entry)), 1) if entry else None,
                "saving_share_keeping_entry_tiles": _share(gated_ms - kept_ms, total_ms),
                "gated_searches_taking_a_candidate": len(taken),
                "of_which_lasting": sum(1 for r in taken if _acquisition_lasts(r, shown_track, records_by_frame)),
                "by_trigger": {
                    t: round(sum(cost(r) for r in gated if r["trigger"] == t))
                    for t in sorted({r["trigger"] for r in gated})
                },
            }

    # Where this camera's broad-search time goes, by what the other camera held (one frame earlier).
    # Gateable searches only: the survey looks for static objects whatever the other camera holds.
    situation_ms: Dict[str, Dict[str, float]] = {"all": defaultdict(float), "later_frames": defaultdict(float)}
    for r in gateable:
        p = other_at(int(r["frame"]))
        if p is None or p["static"]:
            key = "other_camera_shows_no_ball"
        elif outside_m(p) > 10.0:
            key = "other_camera_ball_over_10m_outside_this_view"
        elif outside_m(p) > 0.0:
            key = "other_camera_ball_0_10m_outside_this_view"
        else:
            key = "other_camera_ball_inside_this_view"
        situation_ms["all"][key] += cost(r)
        if int(r["frame"]) - first_frame >= BALL_WARMUP_FRAMES:
            situation_ms["later_frames"][key] += cost(r)

    # Frames this camera shows a ball while the other shows one far outside this camera's view: one is wrong.
    conflicts = {
        f"{distance:g}m": sum(
            1
            for frame in shown_track
            if (p := other_positions.get(frame)) is not None and CONFIDENCE["detected"](p) and outside_m(p) > distance
        )
        for distance in GATE_DISTANCES_M
    }

    per_frame = np.zeros(frames)
    for r in log:
        per_frame[int(r["frame"]) - first_frame] += cost(r)
    warm, steady = per_frame[:BALL_WARMUP_FRAMES], per_frame[BALL_WARMUP_FRAMES:]
    first_shown = min(shown_track) - first_frame if shown_track else None

    def grid_of(trigger: str) -> str:
        return "full_frame" if "full_frame" in trigger else "global"

    # Stationary objects: places where the tracker took a candidate again and again for 10 s or more
    # without it moving more than the static-spot wander (6 px). Broad searches that took one, or ran
    # while the held track sat on one, are search time spent on an object rather than the ball.
    clusters: List[Dict[str, Any]] = []
    for r in (r for r in log if r["outcome"] in ("ball", "probation") and r.get("xy") is not None):
        x, y = r["xy"]
        home = next((c for c in clusters if math.hypot(x - c["x"], y - c["y"]) <= STATIONARY_PX), None)
        if home is None:
            clusters.append({"x": x, "y": y, "first": r["frame"], "last": r["frame"], "takes": 1})
        else:
            home.update(last=r["frame"], takes=home["takes"] + 1)
    stationary = [c for c in clusters if c["last"] - c["first"] >= STATIONARY_FRAMES and c["takes"] >= 20]
    # Off the pitch it is junk (a spare ball, bags); on it, the real ball waiting for a set piece.
    for c in stationary:
        c["metres_off_pitch"] = round(float(metres_off_pitch((c["x"], c["y"]))), 2)
        c["kind"] = "object_off_pitch" if c["metres_off_pitch"] >= OFF_PITCH_M else "at_rest_on_pitch"
    objects = [c for c in stationary if c["kind"] == "object_off_pitch"]

    def on_object(xy: Optional[Sequence[float]], frame: int) -> bool:
        return xy is not None and any(
            c["first"] <= frame <= c["last"] + 30 and math.hypot(xy[0] - c["x"], xy[1] - c["y"]) <= STATIONARY_PX
            for c in objects
        )

    def spent_on_object(record) -> bool:  # took the object, or ran while the held track sat on it
        return on_object(record.get("xy") if record["outcome"] != "none" else None, int(record["frame"])) or (
            on_object(record.get("track_xy"), int(record["frame"]))
        )

    def trigger_table(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """Per trigger: searches, model time, and what they took: off-pitch junk, or a ball that lasted."""
        rows_ms = sum(cost(r) for r in rows)
        out: Dict[str, Dict[str, Any]] = {}
        for trigger in sorted(
            {r["trigger"] for r in rows}, key=lambda t: -sum(cost(r) for r in rows if r["trigger"] == t)
        ):
            mine = [r for r in rows if r["trigger"] == trigger]
            taken = [r for r in mine if r["outcome"] in ("ball", "probation")]
            junk = [r for r in taken if on_object(r.get("xy"), int(r["frame"]))]
            out[trigger] = {
                "searches": len(mine),
                "tiles_per_search": round(float(np.mean([r["tiles"] for r in mine])), 1),
                "t4_ms": round(sum(cost(r) for r in mine)),
                "share_of_ball_model_time": _share(sum(cost(r) for r in mine), rows_ms),
                "mac_ms": round(sum(float(r["ms"]) for r in mine)),
                "with_candidates": sum(1 for r in mine if int(r["candidates"]) > 0),
                "candidate_taken": len(taken),
                "taken_off_pitch_object": len(junk),
                "taken_as_shown_ball": sum(1 for r in taken if r["outcome"] == "ball" and r.get("confirmed")),
                "taken_and_lasting": sum(1 for r in taken if _acquisition_lasts(r, shown_track, records_by_frame)),
                "taken_ball_and_lasting": sum(
                    1 for r in taken if r not in junk and _acquisition_lasts(r, shown_track, records_by_frame)
                ),
            }
        return out

    # Fewer tiles: which tiles the taken candidates (junk aside) came from, and how far from where this
    # camera last showed the ball a broad search found the one it took (a bounded search looks nearby).
    taken_broad = [
        r for r in gateable if r["outcome"] in ("ball", "probation") and not on_object(r.get("xy"), int(r["frame"]))
    ]
    junk_taken: Dict[str, Dict[str, int]] = {name: {} for name in tile_samples}
    for r in gateable:
        if r["outcome"] in ("ball", "probation") and on_object(r.get("xy"), int(r["frame"])):
            junk_taken[grid_of(r["trigger"])][r["tile"]] = junk_taken[grid_of(r["trigger"])].get(r["tile"], 0) + 1
    tiles_taken: Dict[str, Dict[str, int]] = {
        name: {tile: 0 for tile, _ in samples} for name, samples in tile_samples.items()
    }
    for r in taken_broad:
        tiles_taken[grid_of(r["trigger"])][r["tile"]] = tiles_taken[grid_of(r["trigger"])].get(r["tile"], 0) + 1
    never = {name: [tile for tile, n in counts.items() if n == 0] for name, counts in tiles_taken.items()}

    def pruned_cost(record) -> float:  # surveys keep every tile: static objects sit where balls rarely do
        left = int(record["tiles"]) - len(never[grid_of(record["trigger"])])
        return t4_call_ms(left) if left > 0 else 0.0

    pruned_ms = sum(cost(r) - pruned_cost(r) for r in gateable)
    shown_px = {int(f["frame_index"]): f["center_px"] for f in ball["frames"] if f.get("ball_detected")}
    reacquired: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    for r in taken_broad:
        before = [t for t in shown_px if t < int(r["frame"])]
        if before and r.get("xy") is not None:
            last = max(before)
            gap = int(r["frame"]) - last
            reacquired[_group(r["trigger"])].append((gap, float(np.hypot(*np.subtract(r["xy"], shown_px[last])))))
    reacquisition = {
        group: {
            "taken": len(rows),
            "frames_since_last_shown_median": float(np.median([g for g, _ in rows])),
            "px_from_last_shown_median": round(float(np.median([d for _, d in rows])), 1),
            "within_135_px": sum(1 for _, d in rows if d <= 135.0),
            "within_320_px": sum(1 for _, d in rows if d <= 320.0),
        }
        for group, rows in sorted(reacquired.items())
    }

    # Cueing: searches for the ball while the other camera showed it inside this view. Where one took the
    # ball (junk aside), how far was it from the other camera's ball projected into this frame? Both cameras
    # hang on one pole, so a ball in the air projects along nearly the same ray for both.
    cue_rows = [
        r for r in gateable if (p := other_at(int(r["frame"]))) is not None and not p["static"] and outside_m(p) <= 0.0
    ]
    cue_errors = []
    for r in cue_rows:
        if r["outcome"] in ("ball", "probation") and not on_object(r.get("xy"), int(r["frame"])):
            pixel = raw_pixel_of(other_at(int(r["frame"]))["xy"])
            if pixel is not None:
                cue_errors.append(float(math.hypot(r["xy"][0] - pixel[0], r["xy"][1] - pixel[1])))
    cue = {
        "searches": len(cue_rows),
        "share_of_ball_model_time": _share(sum(cost(r) for r in cue_rows), total_ms),
        "later_frames_share_of_ball_model_time": _share(
            sum(cost(r) for r in cue_rows if int(r["frame"]) - first_frame >= BALL_WARMUP_FRAMES), later_ms
        ),
        "took_the_ball": len(cue_errors),
        "cue_error_px_median": round(float(np.median(cue_errors)), 1) if cue_errors else None,
        "cue_error_within_135_px": sum(1 for e in cue_errors if e <= 135.0),
        "cue_error_within_320_px": sum(1 for e in cue_errors if e <= 320.0),
        # if each ran as one 8-tile search around the cue instead
        "saving_share_with_8_tile_cued_search": _share(sum(cost(r) - T4_CALL_MS[8] for r in cue_rows), total_ms),
        "later_frames_saving_share_with_8_tile_cued_search": _share(
            sum(cost(r) - T4_CALL_MS[8] for r in cue_rows if int(r["frame"]) - first_frame >= BALL_WARMUP_FRAMES),
            later_ms,
        ),
    }

    # Bounded lost-track search: a held track's lost frames run a global sweep and, if that finds nothing,
    # a full-frame search; what if each lost frame ran one 8-tile search around the last position instead?
    def lost_track_saving(rows: List[Dict[str, Any]]) -> float:
        lost = [r for r in rows if r["trigger"] in ("held_lost_global", "held_full_frame")]
        lost_frames = {int(r["frame"]) for r in lost}
        return sum(cost(r) for r in lost) - len(lost_frames) * T4_CALL_MS[8]

    later_rows = [r for r in log if int(r["frame"]) - first_frame >= BALL_WARMUP_FRAMES]
    bounded_lost = {
        "share_of_ball_model_time": _share(
            sum(cost(r) for r in log if r["trigger"] in ("held_lost_global", "held_full_frame")), total_ms
        ),
        "saving_share_with_8_tile_bounded_search": _share(lost_track_saving(log), total_ms),
        "later_frames_saving_share_with_8_tile_bounded_search": _share(lost_track_saving(later_rows), later_ms),
    }

    phases = {"first_960_frames": lambda f: f - first_frame < BALL_WARMUP_FRAMES}
    phases["later_frames"] = lambda f: f - first_frame >= BALL_WARMUP_FRAMES
    by_phase = {}
    for name, in_phase in phases.items():
        rows = [r for r in log if in_phase(int(r["frame"]))]
        n_frames = sum(1 for f in range(first_frame, first_frame + frames) if in_phase(f))
        phase_ms = sum(cost(r) for r in rows)
        phase_broad = [r for r in rows if r["trigger"] not in LOCAL_TRIGGERS]
        by_phase[name] = {
            "frames": n_frames,
            "t4_model_ms_per_frame": round(phase_ms / max(1, n_frames), 1),
            "broad_share": _share(sum(cost(r) for r in phase_broad), phase_ms),
            "off_pitch_object_share": _share(sum(cost(r) for r in phase_broad if spent_on_object(r)), phase_ms),
            "by_group_ms_per_frame": {
                group: round(sum(cost(r) for r in rows if _group(r["trigger"]) == group) / max(1, n_frames), 1)
                for group in TRIGGER_GROUPS
            },
            "frames_shown": sum(1 for f in shown_track if in_phase(f)),
            "by_trigger": trigger_table(rows),
        }

    return {
        "camera": camera,
        "frames": frames,
        "frames_with_ball_shown": len(shown_track),
        "first_ball_shown_after_frames": first_shown,
        "searches": len(log),
        "t4_model_ms": round(total_ms),
        "t4_model_ms_per_frame": round(total_ms / frames, 1),
        "broad_share_of_ball_model_time": _share(broad_ms, total_ms),
        "mac_wall_ms_logged": round(sum(float(r["ms"]) for r in log)),
        "tiles_per_broad_search": {name: len(samples) for name, samples in tile_samples.items()},
        "by_trigger": trigger_table(log),
        # share of the ball model time (all frames, or the frames after the first 960) spent on searches for
        # the ball while the other camera held what
        "search_time_by_other_camera_state": {
            "all": {k: _share(v, total_ms) for k, v in sorted(situation_ms["all"].items())},
            "later_frames": {k: _share(v, later_ms) for k, v in sorted(situation_ms["later_frames"].items())},
        },
        "cross_camera_gate": gate,
        "cross_camera_cue": cue,
        "bounded_lost_track_search": bounded_lost,
        "frames_shown_while_other_detects_ball_outside_this_view": conflicts,
        "tiles_taken_from": tiles_taken,
        "tiles_junk_taken_from": junk_taken,
        "tiles_never_taken": never,
        "saving_share_dropping_never_taken_tiles": _share(pruned_ms, total_ms),
        "broad_reacquisition_vs_last_shown_ball": reacquisition,
        "stationary_objects": [
            {k: (round(v, 1) if isinstance(v, float) else v) for k, v in c.items()} for c in stationary
        ],
        "off_pitch_object_share_of_ball_model_time": _share(
            sum(cost(r) for r in broad if spent_on_object(r)), total_ms
        ),
        "phases": by_phase,
        "warm_up": {
            "first_960_frames_ms_per_frame": round(float(warm.mean()), 1),
            "later_frames_ms_per_frame": round(float(steady.mean()), 1) if len(steady) else None,
            "first_120_frames_ms_per_frame": round(float(per_frame[:120].mean()), 1),
        },
    }


def warm_up_budget(
    per_frame_ms_warm: float,
    per_frame_ms_steady: float,
    per_frame_ms_first_120: float,
    measured_warm_up_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """Ball work the 960-frame warm-up adds to a slice, and over a 60-min match cut as live slices: in frames,
    and in model time with this run's per-frame costs (a cold start's first 960 frames, the frames after).
    `measured_warm_up_ms` is the model time a camera's warm-up took in this run, where it had one (a short
    warm-up knowing the static spots); it is set against the same slices."""
    out: Dict[str, Any] = {
        "per_frame_ms": {
            "first_960": per_frame_ms_warm,
            "first_120": per_frame_ms_first_120,
            "later": per_frame_ms_steady,
        }
    }
    for name, frames in (("slice_2_5_min", SLICE_FRAMES), ("tail_slice_40_s", TAIL_FRAMES)):
        own = frames * per_frame_ms_steady
        out[name] = {
            "own_frames": frames,
            "added_frames_share": _share(BALL_WARMUP_FRAMES, frames),
            "added_model_time_share": _share(BALL_WARMUP_FRAMES * per_frame_ms_warm, own),
            # if the slice started knowing the static spots, 120 frames would settle the track state
            "added_model_time_share_120_known_spots": _share(120 * per_frame_ms_first_120, own),
        }
        if measured_warm_up_ms is not None:
            out[name]["added_model_time_share_measured_warm_up"] = _share(measured_warm_up_ms, own)
    match_frames = 60 * 60 * 30
    starts = live_slice_starts(match_frames)
    warm = sum(min(BALL_WARMUP_FRAMES, s) for s in starts)
    warm_120 = sum(min(120, s) for s in starts)
    own = match_frames * per_frame_ms_steady
    out["match_60_min"] = {
        "slices": len(starts),
        "warm_up_frames": warm,
        "added_frames_share": _share(warm, match_frames),
        "added_model_time_share": _share(warm * per_frame_ms_warm, own),
        "added_model_time_share_120_known_spots": _share(warm_120 * per_frame_ms_first_120, own),
    }
    if measured_warm_up_ms is not None:  # every slice but the first has a warm-up
        out["match_60_min"]["added_model_time_share_measured_warm_up"] = _share(
            sum(1 for s in starts if s) * measured_warm_up_ms, own
        )
    return out


def analyze(args: argparse.Namespace) -> int:
    homographies, transforms = _calibration_args(args)
    field_spec = load_field_spec(args.field_spec)
    config = load_ball_track_config(args.ball_config or default_product_ball_track_config_path())
    grid = PitchGrid.around(field_spec)
    width, height = int(args.frame_width), int(args.frame_height)
    footprints = {c: ground_footprint(grid, width, height, homographies[c], transforms[c], field_spec) for c in CAMERAS}
    distance_maps = {c: distance_outside(grid, footprints[c]) for c in CAMERAS}
    tiles = {c: searched_tiles(width, height, homographies[c], transforms[c], field_spec, config) for c in CAMERAS}
    samples = {
        c: {name: tile_ground_samples(t, homographies[c], transforms[c], field_spec) for name, t in tiles[c].items()}
        for c in CAMERAS
    }
    data = {c: _read_camera(args.run_dir, c) for c in CAMERAS}
    # A run with a warm-up before its stretch (track --warm-up-frames / --survey-frames): the stretch is
    # analysed as any run, the warm-up priced apart.
    warm_ups: Dict[str, Dict[str, Any]] = {}
    for c in CAMERAS:
        log, ball = data[c]
        log, ball, warm_ups[c] = split_warm_up(log, ball, _stretch_start(_read_manifest(args.run_dir, c), ball))
        data[c] = (log, ball)
    positions = {c: ball_positions(data[c][1], homographies[c], transforms[c], field_spec) for c in CAMERAS}

    cameras = {
        c: analyze_camera(
            c,
            data[c][0],
            data[c][1],
            positions[OTHER[c]],
            distance_maps[c],
            grid,
            samples[c],
            partial(_metres_off_pitch, homographies[c], transforms[c], field_spec),
            partial(_raw_pixel_of, homographies[c], transforms[c], field_spec, width, height),
        )
        for c in CAMERAS
    }
    for c in CAMERAS:
        cameras[c]["warm_up_run"] = warm_ups[c]
    had_warm_up = any(w["surveys"] or w["tracked_frames"] for w in warm_ups.values())
    pitch_cells = _pitch_cells(grid, field_spec)
    seen = {c: footprints[c] & pitch_cells for c in CAMERAS}
    warm = float(np.mean([cameras[c]["warm_up"]["first_960_frames_ms_per_frame"] for c in CAMERAS]))
    later = [cameras[c]["warm_up"]["later_frames_ms_per_frame"] for c in CAMERAS]
    steady = float(np.mean(later)) if None not in later else warm  # a run shorter than the warm-up
    first_120 = float(np.mean([cameras[c]["warm_up"]["first_120_frames_ms_per_frame"] for c in CAMERAS]))
    summary = {
        "run_dir": str(args.run_dir),
        "cost_model": {"t4_call_ms_by_traced_batch": T4_CALL_MS, "source": "GPU_COMPUTE_PROFILE_2026_10_13.md"},
        "pitch_seen": {
            "left_only": _share(float((seen["left"] & ~seen["right"]).sum()), float(pitch_cells.sum())),
            "right_only": _share(float((seen["right"] & ~seen["left"]).sum()), float(pitch_cells.sum())),
            "both": _share(float((seen["left"] & seen["right"]).sum()), float(pitch_cells.sum())),
            "neither": _share(float((pitch_cells & ~seen["left"] & ~seen["right"]).sum()), float(pitch_cells.sum())),
        },
        "entry_band_m": ENTRY_BAND_M,
        "cameras": cameras,
        "warm_up_budget": warm_up_budget(
            round(warm, 1),
            round(steady, 1),
            round(first_120, 1),
            float(np.mean([warm_ups[c]["t4_model_ms"] for c in CAMERAS])) if had_warm_up else None,
        ),
    }
    (args.run_dir / "budget.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if not args.no_figures:
        figures = args.run_dir / "figures"
        figures.mkdir(exist_ok=True)
        _plot_footprints(figures / "footprints_and_gated_balls.png", grid, footprints, positions, cameras, field_spec)
        _plot_timeline(figures / "sweep_timeline.png", data, positions, distance_maps, grid)
        videos = {"left": args.left_video, "right": args.right_video}
        start = min(int(f["frame_index"]) for f in data["left"][1]["frames"])
        for c in CAMERAS:
            _draw_tiles(figures / f"tiles_{c}.jpg", videos[c], start + 900, tiles[c]["global"], cameras[c])
    print(
        json.dumps(
            {
                c: {k: cameras[c][k] for k in ("t4_model_ms_per_frame", "broad_share_of_ball_model_time")}
                for c in CAMERAS
            }
        )
    )
    return 0


def _metres_off_pitch(
    homography: np.ndarray, transform: Optional[ImagePointTransform], field_spec: FieldSpec, pixel: Sequence[float]
) -> float:
    xy, ok = ground_points_of_pixels(np.asarray([pixel], dtype=np.float64), homography, transform, field_spec)
    if not ok[0]:
        return float("inf")
    x, y = float(xy[0][0]), float(xy[0][1])
    return math.hypot(max(0.0, -x, x - field_spec.length_m), max(0.0, -y, y - field_spec.width_m))


def _raw_pixel_of(
    homography: np.ndarray,
    transform: Optional[ImagePointTransform],
    field_spec: FieldSpec,
    width: int,
    height: int,
    xy: Sequence[float],
) -> Optional[Tuple[float, float]]:
    raw, ok = raw_pixels_of_ground(np.asarray([xy], dtype=np.float64), homography, transform, field_spec)
    x, y = float(raw[0][0]), float(raw[0][1])
    return (x, y) if ok[0] and 0 <= x < width and 0 <= y < height else None


def _pitch_cells(grid: PitchGrid, field_spec: FieldSpec) -> np.ndarray:
    centres = grid.centres()
    inside = (
        (centres[:, 0] >= 0)
        & (centres[:, 0] <= field_spec.length_m)
        & (centres[:, 1] >= 0)
        & (centres[:, 1] <= field_spec.width_m)
    )
    return inside.reshape(grid.rows, grid.cols)


# ---- gate check on paired ground truth --------------------------------------------------------------


def _tracker_positions(
    coco_json: Path, homography: np.ndarray, transform: Optional[ImagePointTransform], field_spec: FieldSpec
) -> Dict[int, Dict[str, Any]]:
    """A benchmark run's reported ball per frame (best score, as the evaluator reads it), on the pitch."""
    coco = json.loads(coco_json.read_text())
    frame_of = {int(im["id"]): int(im.get("frame_index", int(im["id"]) - 1)) for im in coco.get("images", [])}
    best: Dict[int, Dict[str, Any]] = {}
    for ann in coco.get("annotations", []):
        frame = frame_of.get(int(ann.get("image_id", -1)))
        if frame is None or (frame in best and best[frame]["score"] >= float(ann.get("score", 0.0))):
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        best[frame] = {
            "px": [x + w / 2.0, y + h / 2.0],
            "score": float(ann.get("score", 0.0)),
            "source": ann.get("source"),
        }
    if best:
        frames = sorted(best)
        xy, ok = ground_points_of_pixels(np.asarray([best[f]["px"] for f in frames]), homography, transform, field_spec)
        for frame, point, valid in zip(frames, xy, ok):
            best[frame]["xy"] = [float(point[0]), float(point[1])] if valid else None
    return best


def gate_check(args: argparse.Namespace) -> int:
    """For one camera pair of paired_benchmark_v2: would the gate have blinded a camera that could see the ball?

    The gate fires on camera c at frame t when the other camera's tracker reported a detection at t-1 that
    projects more than d metres outside c's view. Truth is c's own ground-truth label at t, so the other
    camera's labels are not needed; where the other camera has a labelled box, its projection also checks
    the geometry itself (a ball labelled visible in c should never sit metres outside c's view)."""
    homographies, transforms = _calibration_args(args)
    field_spec = load_field_spec(args.field_spec)
    grid = PitchGrid.around(field_spec)
    width, height = int(args.frame_width), int(args.frame_height)
    clips = {"left": f"{args.pair}_cam0", "right": f"{args.pair}_cam1"}
    distance_maps = {
        c: distance_outside(grid, ground_footprint(grid, width, height, homographies[c], transforms[c], field_spec))
        for c in CAMERAS
    }
    runs = {
        c: _tracker_positions(
            args.runs_root / clips[c] / f"detections_coco_{args.variant}.json",
            homographies[c],
            transforms[c],
            field_spec,
        )
        for c in CAMERAS
    }
    gts = {
        c: {
            int(f["frame_index"]): f
            for f in json.loads((args.gt_root / f"{clips[c]}.gt.json").read_text())["frames"]
            if f.get("visibility") in ("visible", "occluded", "out_of_frame")
        }
        for c in CAMERAS
    }

    def outside(camera: str, xy: Sequence[float]) -> float:
        inside, beyond = grid.lookup(distance_maps[camera], *xy)
        return float(inside) + beyond

    result: Dict[str, Any] = {"pair": args.pair, "calibration": str(args.calibration_points), "cameras": {}}
    for c in CAMERAS:
        o = OTHER[c]
        gt, own, other = gts[c], runs[c], runs[o]
        visible = [t for t, f in gt.items() if f["visibility"] == "visible"]
        hidden = [t for t, f in gt.items() if f["visibility"] != "visible"]
        false_sightings = [t for t in hidden if t in own]
        rows: Dict[str, Any] = {
            "labelled_frames": len(gt),
            "visible_frames": len(visible),
            "visible_frames_found": sum(1 for t in visible if t in own),
            "false_sighting_frames": len(false_sightings),
        }
        for distance in GATE_DISTANCES_M:

            def gated(t: int) -> bool:
                p = other.get(t - 1)
                return (
                    p is not None
                    and p.get("xy") is not None
                    and p["source"] == "detection"
                    and outside(c, p["xy"]) > distance
                )

            rows[f"{distance:g}m"] = {
                "gated_frames_of_labelled": sum(1 for t in gt if gated(t)),
                "visible_frames_gated": sum(1 for t in visible if gated(t)),
                "visible_frames_gated_yet_found": sum(1 for t in visible if gated(t) and t in own),
                "false_sighting_frames_gated": sum(1 for t in false_sightings if gated(t)),
            }
        # Geometry: the other camera's labelled ball, projected, against this camera's own label.
        geometry = []
        for t, f in gts[o].items():
            if f["visibility"] != "visible" or not f.get("bbox_xyxy") or t not in gt:
                continue
            x1, y1, x2, y2 = [float(v) for v in f["bbox_xyxy"]]
            xy, ok = ground_points_of_pixels(
                np.asarray([[(x1 + x2) / 2.0, (y1 + y2) / 2.0]]), homographies[o], transforms[o], field_spec
            )
            if ok[0]:
                geometry.append(
                    {"frame": t, "outside_m": round(outside(c, xy[0]), 2), "label_here": gt[t]["visibility"]}
                )
        rows["other_camera_labelled_balls"] = {
            "count": len(geometry),
            "visible_here_but_over_5m_outside": sum(
                1 for g in geometry if g["label_here"] == "visible" and g["outside_m"] > 5
            ),
            "not_visible_here": sum(1 for g in geometry if g["label_here"] != "visible"),
            "max_outside_m_while_visible_here": max(
                (g["outside_m"] for g in geometry if g["label_here"] == "visible"), default=None
            ),
        }
        result["cameras"][c] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result))
    return 0


# ---- short warm-ups set side by side ----------------------------------------------------------------

FIRST_FRAMES = 960  # a slice's first frames: what the 960-frame warm-up paid for on a cold start


def _near(xy: Optional[Sequence[float]], spot: Sequence[float], radius: float) -> bool:
    return xy is not None and math.hypot(float(xy[0]) - spot[0], float(xy[1]) - spot[1]) <= radius


def junk_check(
    log: List[Dict[str, Any]],
    ball: Dict[str, Any],
    manifest: Dict[str, Any],
    spot: Sequence[float],
    start: int,
    radius: float,
) -> Dict[str, Any]:
    """For one known piece of junk (a pixel): from which frame the tracker knew it as a static spot, and
    from the stretch's start on, when it first dropped a candidate there, how often it still took the
    junk as the ball, and in how many frames it reported the ball there (dropped after the run or not)."""
    known = [s for s in ball.get("static_spots", []) if _near((s["x_px"], s["y_px"]), spot, radius)]
    learned = [int(r["frame"]) for r in log for xy in r.get("new_static_spot_xy", []) if _near(xy, spot, radius)]
    if not learned and known and not any("new_static_spot_xy" in r for r in log):
        # A log from before positions were logged: the search that created a spot, after its first sighting.
        first = min(int(s["first_frame"]) for s in known)
        learned = [int(r["frame"]) for r in log if r.get("new_static_spots") and int(r["frame"]) >= first][:1]
    seeded = any(s.get("seeded") for s in known)
    confirmed = [int(s["confirmed_frame"]) for s in known if "confirmed_frame" in s]
    first_read = next((manifest[k] for k in ("survey_from", "tracked_from") if manifest.get(k) is not None), start)
    if confirmed:  # learned or handed over, then provisional until the tracked frames confirmed it
        known_from = min(confirmed)
    else:
        known_from = int(first_read) if seeded else (min(learned) if learned else None)
    logged_suppression = any("suppressed_xy" in r for r in log)
    suppressed = [
        int(r["frame"])
        for r in log
        if int(r["frame"]) >= start
        for xy in r.get("suppressed_xy", [])
        if _near(xy, spot, radius)
    ]
    taken = [
        int(r["frame"])
        for r in log
        if int(r["frame"]) >= start and r["outcome"] in ("ball", "probation") and _near(r.get("xy"), spot, radius)
    ]
    on_it = [
        int(f["frame_index"])
        for f in ball["frames"]
        if int(f["frame_index"]) >= start
        and (_near(f.get("dropped_on_static_spot_px"), spot, radius) or _near(f.get("center_px"), spot, radius))
    ]

    def first_and_rest(frames: List[int]) -> Dict[str, int]:
        return {
            f"first_{FIRST_FRAMES}": sum(1 for f in frames if f < start + FIRST_FRAMES),
            "after": sum(1 for f in frames if f >= start + FIRST_FRAMES),
        }

    return {
        "spot_px": [float(spot[0]), float(spot[1])],
        "static_spot": [{k: v for k, v in s.items()} for s in known],
        "seeded": seeded,
        "known_from_frame": known_from,
        "known_at_stretch_start": known_from is not None and known_from <= start,
        "first_suppressed_frame": (min(suppressed) if suppressed else None) if logged_suppression else "not logged",
        "suppressed_candidates": first_and_rest(suppressed) if logged_suppression else "not logged",
        "taken_as_ball": first_and_rest(taken),
        "frames_reported_on_it": first_and_rest(on_it),
    }


def compare_camera(
    log: List[Dict[str, Any]],
    ball: Dict[str, Any],
    manifest: Dict[str, Any],
    junk: Sequence[Sequence[float]],
    radius: float,
) -> Dict[str, Any]:
    """One camera of one run: model time and ball shown in the warm-up and in the stretch's first 960
    frames and the rest, and the junk check."""
    start = _stretch_start(manifest, ball)
    after, stretch, warm_up = split_warm_up(log, ball, start)
    end = max(int(f["frame_index"]) for f in stretch["frames"]) + 1 if stretch["frames"] else start
    per_frame = np.zeros(end - start)
    for r in after:
        per_frame[int(r["frame"]) - start] += t4_call_ms(int(r["tiles"]))
    shown = np.zeros(end - start, dtype=bool)
    positions = []  # where the ball was reported over the first frames: (x, y, dropped after the run)
    for f in stretch["frames"]:
        shown[int(f["frame_index"]) - start] = bool(f.get("ball_detected"))
        if int(f["frame_index"]) < start + FIRST_FRAMES:
            if f.get("ball_detected"):
                positions.append((*f["center_px"], False))
            elif f.get("dropped_on_static_spot_px") is not None:
                positions.append((*f["dropped_on_static_spot_px"], True))

    def part(lo: int, hi: int) -> Dict[str, Any]:
        hi = min(hi, len(per_frame))
        if hi <= lo:
            return {"frames": 0}
        rows = [r for r in after if lo <= int(r["frame"]) - start < hi]
        broad = sum(t4_call_ms(int(r["tiles"])) for r in rows if r["trigger"] not in LOCAL_TRIGGERS)
        return {
            "frames": hi - lo,
            "t4_model_ms": round(float(per_frame[lo:hi].sum())),
            "t4_model_ms_per_frame": round(float(per_frame[lo:hi].mean()), 1),
            "broad_share": _share(broad, float(per_frame[lo:hi].sum())),
            "frames_shown": int(shown[lo:hi].sum()),
            "searches": len(rows),
        }

    return {
        "stretch_start": start,
        "tracked_from": manifest.get("tracked_from", start),
        "survey_from": manifest.get("survey_from"),
        "seed_static_spots": manifest.get("seed_static_spots"),
        "warm_up": warm_up,
        f"first_{FIRST_FRAMES}": part(0, FIRST_FRAMES),
        "after": part(FIRST_FRAMES, len(per_frame)),
        "stretch": part(0, len(per_frame)),
        "static_spot_stats": {
            k: v for k, v in (ball.get("stats") or {}).items() if "static_spot" in k or k == "warmup_surveys"
        },
        "junk": [junk_check(log, ball, manifest, spot, start, radius) for spot in junk],
        "_per_frame_ms": per_frame,
        "_shown": shown,
        "_positions": positions,
    }


def warm_up_compare(args: argparse.Namespace) -> int:
    runs = dict(item.split("=", 1) for item in args.run)
    junk: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for item in args.junk:
        camera, xy = item.split("=", 1)
        x, y = (float(v) for v in xy.split(","))
        junk[camera].append((x, y))
    results: Dict[str, Dict[str, Any]] = {}
    for name, run_dir in runs.items():
        results[name] = {}
        for camera in CAMERAS:
            if not (Path(run_dir) / f"ball_{camera}.json").exists():
                continue
            log, ball = _read_camera(Path(run_dir), camera)
            manifest = _read_manifest(Path(run_dir), camera)
            results[name][camera] = compare_camera(log, ball, manifest, junk.get(camera, []), float(args.radius_px))
    # A slice's ball model time: its warm-up plus its own frames at the steady-state cost of each run.
    for name, cameras in results.items():
        for camera, row in cameras.items():
            steady = row["after"].get("t4_model_ms_per_frame")
            if steady:
                row["slice_budget"] = {
                    label: {
                        "own_frames_t4_s": round(frames * steady / 1000.0, 1),
                        "warm_up_t4_s": round(row["warm_up"]["t4_model_ms"] / 1000.0, 1),
                        "warm_up_share_of_own": _share(row["warm_up"]["t4_model_ms"], frames * steady),
                    }
                    for label, frames in (("slice_2_5_min", SLICE_FRAMES), ("tail_slice_40_s", TAIL_FRAMES))
                }
    if args.figure is not None:
        _plot_compare(args.figure, results)
    videos = dict(item.split("=", 1) for item in args.video)
    if args.positions_figure is not None:
        for camera, video in videos.items():
            rows = [(name, cameras[camera]) for name, cameras in results.items() if camera in cameras]
            frame = int(args.positions_frame if args.positions_frame is not None else rows[0][1]["stretch_start"])
            _draw_positions(
                Path(f"{args.positions_figure}_{camera}.jpg"), Path(video), frame, camera, rows, float(args.radius_px)
            )
    summary = {
        "runs": runs,
        "junk": dict(junk),
        "radius_px": float(args.radius_px),
        "cost_model": {"t4_call_ms_by_traced_batch": T4_CALL_MS, "source": "GPU_COMPUTE_PROFILE_2026_10_13.md"},
        "results": {
            name: {camera: {k: v for k, v in row.items() if not k.startswith("_")} for camera, row in cameras.items()}
            for name, cameras in results.items()
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    for name, cameras in summary["results"].items():
        for camera, row in cameras.items():
            first = row[f"first_{FIRST_FRAMES}"]
            print(
                f"{name:>12} {camera:>5}: warm-up {row['warm_up']['t4_model_ms'] / 1000:6.1f} s "
                f"({row['warm_up']['surveys']} surveys, {row['warm_up']['tracked_frames']} tracked frames); "
                f"first {FIRST_FRAMES}: {first.get('t4_model_ms_per_frame')} ms/frame, "
                f"ball shown in {first.get('frames_shown')}; after: {row['after'].get('t4_model_ms_per_frame')} "
                f"ms/frame, shown in {row['after'].get('frames_shown')} of {row['after'].get('frames')}; junk known "
                + ", ".join(str(j["known_from_frame"]) for j in row["junk"]),
                flush=True,
            )
    return 0


def _draw_positions(
    path: Path, video: Path, frame_index: int, camera: str, rows: List[Tuple[str, Dict[str, Any]]], radius: float
) -> None:
    """One panel per run on a frame of `camera`: where the run reported the ball over its stretch's first 960
    frames (green: kept; red: reported live, then dropped after the run as a static object), the known junk
    circled in yellow."""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, image = cap.read()
    cap.release()
    if not ok:
        return
    panels = []
    for name, row in rows:
        panel = image.copy()
        for x, y, dropped in row["_positions"]:
            cv2.circle(panel, (int(x), int(y)), 6, (40, 40, 230) if dropped else (60, 200, 60), -1)
        for junk in row["junk"]:
            x, y = junk["spot_px"]
            cv2.circle(panel, (int(x), int(y)), int(max(radius, 14)), (0, 220, 255), 3)
        kept = sum(1 for *_xy, dropped in row["_positions"] if not dropped)
        dropped = len(row["_positions"]) - kept
        label = f"{name}: first {FIRST_FRAMES} frames, ball shown {kept}, reported on junk then dropped {dropped}"
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 64), (0, 0, 0), -1)
        cv2.putText(panel, label, (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
        panels.append(cv2.resize(panel, None, fx=0.5, fy=0.5))
    while len(panels) % 2:
        panels.append(np.zeros_like(panels[0]))
    grid = np.vstack([np.hstack(panels[i : i + 2]) for i in range(0, len(panels), 2)])
    cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


def _plot_compare(path: Path, results: Dict[str, Dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = ["#5f6368", "#1a73e8", "#188038", "#f29900", "#a142f4"]
    fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    for ax, camera in zip(axes, CAMERAS):
        rows = [(name, cameras[camera]) for name, cameras in results.items() if camera in cameras]
        for i, (name, row) in enumerate(rows):
            colour = colours[i % len(colours)]
            start = int(row["stretch_start"])
            x = np.arange(start, start + len(row["_per_frame_ms"]))
            smooth = np.convolve(row["_per_frame_ms"], np.ones(31) / 31.0, mode="same")
            ax.plot(x, smooth, color=colour, lw=1.4, label=f"{name}: T4 model ms per frame (31-frame mean)")
            band = np.where(row["_shown"], -12.0 - 9.0 * i, np.nan)
            ax.plot(x, band, color=colour, lw=4, solid_capstyle="butt")
            for j in row["junk"]:
                if isinstance(j["known_from_frame"], int):
                    ax.axvline(j["known_from_frame"], color=colour, lw=0.8, ls="--")
        ax.axvspan(start, start + FIRST_FRAMES, color="#fce8e6", alpha=0.5, lw=0)
        ax.set_ylim(-12.0 - 9.0 * len(rows), 330)
        ax.set_ylabel("T4 model ms per frame")
        ax.set_title(
            f"{camera} camera: model time per frame (lines) and frames showing the ball (bars below 0); dashed: "
            "the frames the junk became known static spots; shaded: the stretch's first 960 frames",
            fontsize=9,
        )
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("frame")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---- figures -------------------------------------------------------------------------------------

TRIGGER_GROUPS = {
    "local": ("local", "pending_local"),
    "held: lost track": ("held_lost_global", "held_full_frame"),
    "held: periodic": ("held_periodic_global",),
    "idle / weak track": (
        "idle_global",
        "weak_track_global",
        "cold_start_full_frame",
        "pending_global",
        "pending_full_frame",
    ),
    "survey": ("survey",),
}
GROUP_COLOURS = {
    "local": "#9aa0a6",
    "held: lost track": "#d93025",
    "held: periodic": "#f29900",
    "idle / weak track": "#1a73e8",
    "survey": "#188038",
}


def _group(trigger: str) -> str:
    return next(name for name, triggers in TRIGGER_GROUPS.items() if trigger in triggers)


def _plot_footprints(path: Path, grid: PitchGrid, footprints, positions, cameras, field_spec: FieldSpec) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    extent = (grid.x0, grid.x0 + grid.cols * grid.cell, grid.y0, grid.y0 + grid.rows * grid.cell)
    for ax, camera in zip(axes, CAMERAS):
        other = OTHER[camera]
        distance = distance_outside(grid, footprints[camera])
        ax.imshow(footprints[camera], origin="lower", extent=extent, cmap="Blues", alpha=0.35, vmin=0, vmax=1.4)
        contours = ax.contour(
            distance, levels=list(GATE_DISTANCES_M), origin="lower", extent=extent, colors="#5f6368", linewidths=0.8
        )
        ax.clabel(contours, fmt="%g m", fontsize=7)
        ax.add_patch(plt.Rectangle((0, 0), field_spec.length_m, field_spec.width_m, fill=False, lw=1.5, color="k"))
        points = [p for p in positions[other].values() if CONFIDENCE["detected"](p)]
        xy = np.asarray([p["xy"] for p in points]).reshape(-1, 2)
        far = np.asarray(
            [grid.lookup(distance, *p["xy"])[0] + grid.lookup(distance, *p["xy"])[1] > 10.0 for p in points]
        )
        if len(xy):
            ax.scatter(*xy[~far].T, s=4, c="#f29900", label=f"{other} camera's ball, within 10 m of this view")
            ax.scatter(*xy[far].T, s=4, c="#d93025", label=f"{other} camera's ball, over 10 m outside it")
        share = cameras[camera]["cross_camera_gate"]["detected"]["10m"]["share_of_broad_time"]
        ax.set_title(
            f"{camera} camera's view (blue); {share:.0%} of its broad-search time is spent while\n"
            f"the {other} camera detects the ball over 10 m outside it",
            fontsize=9,
        )
        ax.set_xlim(-12, field_spec.length_m + 12)
        ax.set_ylim(-12, field_spec.width_m + 12)
        ax.set_aspect("equal")
        ax.set_xlabel("pitch x (m)")
        ax.set_ylabel("pitch y (m)")
        ax.legend(loc="lower left", fontsize=7, markerscale=3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _draw_tiles(path: Path, video: Path, frame_index: int, tiles, camera: Dict[str, Any]) -> None:
    """A frame with the global search's tiles (off-pitch tiles are never run), each labelled with how many
    taken candidates it gave; tiles that never gave one are red."""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, image = cap.read()
    cap.release()
    if not ok:
        return
    counts = camera["tiles_taken_from"]["global"]
    overlay = image.copy()
    for tile_id, box in tiles:
        x1, y1, x2, y2 = [int(v) for v in box]
        colour = (40, 40, 220) if counts.get(tile_id, 0) == 0 else (60, 200, 60)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), colour, 3)
        label = f"{tile_id}: {counts.get(tile_id, 0)}"
        cv2.putText(overlay, label, (x1 + 8, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)
    image = cv2.addWeighted(overlay, 0.75, image, 0.25, 0)
    cv2.putText(
        image,
        f"{camera['camera']} camera, frame {frame_index}: global-search tiles run ({len(tiles)}), taken candidates per tile",
        (20, image.shape[0] - 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(path), cv2.resize(image, None, fx=0.6, fy=0.6), [cv2.IMWRITE_JPEG_QUALITY, 85])


def _plot_timeline(path: Path, data, positions, distance_maps, grid: PitchGrid) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(15, 7.5), sharex=True)
    for ax, camera in zip(axes, CAMERAS):
        log, ball = data[camera]
        first = min(int(f["frame_index"]) for f in ball["frames"])
        n = len(ball["frames"])
        stacks = {name: np.zeros(n) for name in TRIGGER_GROUPS}
        for r in log:
            stacks[_group(r["trigger"])][int(r["frame"]) - first] += t4_call_ms(int(r["tiles"]))
        x = np.arange(first, first + n)
        bottom = np.zeros(n)
        for name, values in stacks.items():
            ax.bar(x, values, bottom=bottom, width=1.0, color=GROUP_COLOURS[name], label=name, linewidth=0)
            bottom += values
        shown = np.asarray([1.0 if f.get("ball_detected") else np.nan for f in ball["frames"]])
        ax.plot(x, shown * -25, color="k", lw=3, solid_capstyle="butt", label="this camera shows the ball")
        ax.set_ylabel("T4 model ms in the frame")
        ax.set_ylim(-45, 420)
        twin = ax.twinx()
        other = positions[OTHER[camera]]
        outside = [
            float(sum(grid.lookup(distance_maps[camera], *other[t]["xy"])))
            if t in other and CONFIDENCE["detected"](other[t])
            else np.nan
            for t in x
        ]
        twin.plot(x, outside, color="#a142f4", lw=0.9, label=f"{OTHER[camera]} camera's ball: m outside this view")
        for distance in GATE_DISTANCES_M:
            twin.axhline(distance, color="#a142f4", lw=0.5, ls=":")
        twin.set_ylim(-3, 30)
        twin.set_ylabel("m outside this camera's view", color="#a142f4")
        ax.set_title(f"{camera} camera: model time per frame by what set the search off", fontsize=10)
        handles = ax.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
        labels = ax.get_legend_handles_labels()[1] + twin.get_legend_handles_labels()[1]
        ax.legend(handles, labels, loc="upper right", fontsize=7, ncol=4)
    axes[-1].set_xlabel("frame (QF-1)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _add_calibration_arguments(parser: argparse.ArgumentParser, required: bool = True) -> None:
    parser.add_argument("--left-video", type=Path, required=required)
    parser.add_argument("--right-video", type=Path, required=required)
    parser.add_argument("--calibration-points", type=Path, required=required)
    parser.add_argument("--camera-intrinsics", type=Path, default=None)
    parser.add_argument("--field-spec", type=Path, required=required)
    parser.add_argument("--undistort-mode", default=None)
    parser.add_argument("--fisheye-balance", type=float, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("track", help="track one or both cameras with the search log on")
    _add_calibration_arguments(run)
    run.add_argument("--camera", choices=("left", "right", "both"), default="both")
    run.add_argument("--start", type=int, required=True)
    run.add_argument("--frames", type=int, required=True)
    run.add_argument("--weights", type=Path, default=Path("models/ball-rfdetr-base-phase2i.pth"))
    run.add_argument("--model-name", default="rfdetr-base")
    run.add_argument("--ball-config", type=Path, default=None, help="default: the production config")
    run.add_argument("--compute-profile", default="standard")
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument(
        "--warm-up-frames", type=int, default=0, help="track this many frames before --start first (default 0)"
    )
    run.add_argument(
        "--survey-frames",
        type=int,
        default=0,
        help="survey-only warm-up over this many frames before the tracked warm-up (default 0: none)",
    )
    run.add_argument(
        "--seed-static-spots",
        type=Path,
        default=None,
        help='static spots to hand the tracker (a survey or ball file); "{camera}" stands for left or right',
    )
    run.add_argument(
        "--survey-global-tiles", action="store_true", help="the survey-only warm-up also uses the global tiles"
    )
    run.add_argument(
        "--warm-up-pitch-guard-m",
        type=float,
        default=None,
        help="the survey and the spots handed over keep only static spots more than this many metres off the pitch",
    )
    run.add_argument(
        "--warm-up-confirm-frames",
        type=int,
        default=None,
        help="the spots the survey learned or was handed are only watched over this many tracked frames, "
        "released if they wander and confirmed if not",
    )
    run.set_defaults(func=track)

    look = sub.add_parser("survey", help="the survey-only warm-up alone: write the static spots it learns")
    _add_calibration_arguments(look, required=False)
    look.add_argument("--camera", choices=CAMERAS, required=True)
    look.add_argument("--video", type=Path, default=None, help="default: the camera's video (--left/right-video)")
    look.add_argument("--start", type=int, required=True)
    look.add_argument("--end", type=int, required=True, help="the first frame tracking would start at")
    look.add_argument("--field-of-play-mask", type=Path, default=None, help="research.build_field_of_play_mask")
    look.add_argument("--no-field-of-play", action="store_true", help="survey with the field-of-play filter off")
    look.add_argument("--global-tiles", action="store_true", help="also survey with the global sweep's tiles")
    look.add_argument("--weights", type=Path, default=Path("models/ball-rfdetr-base-phase2i.pth"))
    look.add_argument("--model-name", default="rfdetr-base")
    look.add_argument("--ball-config", type=Path, default=None, help="default: the production config")
    look.add_argument("--compute-profile", default="standard")
    look.add_argument("--out", type=Path, required=True)
    look.set_defaults(func=survey)

    side = sub.add_parser("warm-up-compare", help="runs side by side: warm-up cost, ball shown, junk followed")
    side.add_argument("--run", action="append", required=True, metavar="NAME=RUN_DIR")
    side.add_argument("--junk", action="append", default=[], metavar="CAMERA=X,Y", help="a known junk pixel")
    side.add_argument("--radius-px", type=float, default=10.0, help="the static-spot radius (default 10)")
    side.add_argument("--figure", type=Path, default=None)
    side.add_argument("--video", action="append", default=[], metavar="CAMERA=VIDEO", help="for --positions-figure")
    side.add_argument(
        "--positions-figure", default=None, help="path prefix: <prefix>_<camera>.jpg, the reported ball per run"
    )
    side.add_argument("--positions-frame", type=int, default=None, help="the frame drawn (default: stretch start)")
    side.add_argument("--out", type=Path, required=True)
    side.set_defaults(func=warm_up_compare)

    report = sub.add_parser("analyze", help="join both cameras' logs and timelines into budget.json and figures")
    _add_calibration_arguments(report)
    report.add_argument("--run-dir", type=Path, required=True)
    report.add_argument("--ball-config", type=Path, default=None, help="default: the production config")
    report.add_argument("--frame-width", type=int, default=1920)
    report.add_argument("--frame-height", type=int, default=1080)
    report.add_argument("--no-figures", action="store_true")
    report.set_defaults(func=analyze)

    check = sub.add_parser("gate-check", help="test the cross-camera gate on one paired_benchmark_v2 camera pair")
    _add_calibration_arguments(check)
    check.add_argument("--pair", required=True, help="clip prefix, e.g. anchor_jan19 (cam0 = left, cam1 = right)")
    check.add_argument("--runs-root", type=Path, required=True, help="folder of <clip>/detections_coco_<variant>.json")
    check.add_argument("--variant", default="combined")
    check.add_argument("--gt-root", type=Path, required=True)
    check.add_argument("--frame-width", type=int, default=1920)
    check.add_argument("--frame-height", type=int, default=1080)
    check.add_argument("--out", type=Path, required=True)
    check.set_defaults(func=gate_check)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
