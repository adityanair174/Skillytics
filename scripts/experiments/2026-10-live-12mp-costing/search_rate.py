"""How often the production ball tracker searches per frame it is fed, at a lower frame rate or another
resolution, priced at the T4 model time of those searches (LIVE_12MP_COSTING_2026_10_17.md).

Feeds every `--stride`-th frame of a stretch of video to BallTrackManagerV2 (standard profile, the
production config), numbering the fed frames consecutively as a camera recording at 1/stride the
rate would. Optionally downscales each frame (`--downscale 1920x1080`) and optionally starts with
static spots already known (`--seed-spots`), as a slice's own frames start once its warm-up has
learned them. `--measure-from` also summarises the fed frames from that source frame on
(`window`), once the run has had time to find the ball. Every detector call is counted, never
changed: a broad search is priced at the T4 trace that holds its tiles (61/118/178/236 ms for
8/16/24/32 tiles), a local search at 10 ms (GPU_COMPUTE_PROFILE_2026_10_13.md). Without
`--calibration-points` the field-of-play filter is off.

Checked against the search log of BALL_SWEEP_BUDGET_2026_10.md (QF-1 left, frames 9000-9149, 30 fps):
the same 33 broad searches on the same frames with the same tiles, the same 141 local searches.
"""

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np

T4_CALL_MS = {1: 10.0, 8: 61.0, 16: 118.0, 24: 178.0, 32: 236.0}


def t4_ms(tiles: int) -> float:
    if tiles <= 0:
        return 0.0
    return T4_CALL_MS[min(size for size in T4_CALL_MS if size >= tiles)]


def summary(rows):
    n = max(1, len(rows))
    kinds = {}
    for row in rows:
        for kind, tiles in row["broad"]:
            kinds.setdefault(kind, []).append(tiles)
    return {
        "fed_frames": len(rows),
        "t4_model_ms_per_fed_frame": round(sum(r["t4_ms"] for r in rows) / n, 2),
        "broad_searches_per_fed_frame": round(sum(len(r["broad"]) for r in rows) / n, 4),
        "local_searches_per_fed_frame": round(sum(r["local"] for r in rows) / n, 4),
        "broad_by_kind": {k: {"searches": len(v), "mean_tiles": round(float(np.mean(v)), 2)} for k, v in kinds.items()},
        "motion_scores_per_fed_frame": round(sum(r["motion_scores"] for r in rows) / n, 3),
        "ball_shown_fraction": round(sum(r["ball"] for r in rows) / n, 4),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--src", type=Path, default=Path(__file__).resolve().parents[3] / "product_pipeline" / "src")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--camera", choices=("left", "right"), required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--source-frames", type=int, required=True)
    p.add_argument("--measure-from", type=int, default=None, help="source frame the 'window' summary starts at")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--downscale", default=None, help="WxH to resize each frame to (INTER_AREA)")
    p.add_argument("--seed-spots", default=None, help="x,y;x,y static spots known from the first frame")
    p.add_argument("--calibration-points", type=Path, default=None)
    p.add_argument("--camera-intrinsics", type=Path, default=None)
    p.add_argument("--field-spec", type=Path, default=None)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.src))

    from product_pipeline.ball_track_manager_v2 import BallTrackManagerV2
    from product_pipeline.ball_tracking import load_ball_track_config, make_ball_detector
    from product_pipeline.compute_profile import ComputeProfile

    config = load_ball_track_config()  # the production config
    cap = cv2.VideoCapture(str(args.video))
    assert cap.isOpened(), args.video
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    size = tuple(int(v) for v in args.downscale.split("x")) if args.downscale else (width, height)

    field_of_play = None
    if args.calibration_points is not None:
        from product_pipeline.calibrate_field import load_field_spec, solve_field_calibration
        from product_pipeline.field_of_play import build_field_of_play_mask

        from product_pipeline import run_game

        rg_args = run_game.build_parser().parse_args(
            ["--left-video", str(args.video), "--right-video", str(args.video)]
            + ["--calibration-points", str(args.calibration_points), "--field-spec", str(args.field_spec)]
            + (["--camera-intrinsics", str(args.camera_intrinsics)] if args.camera_intrinsics else [])
            + ["--undistort-mode", "fisheye", "--fisheye-balance", "0.0", "--output-dir", "/tmp/unused"]
        )
        field_spec = load_field_spec(args.field_spec)
        calibration = solve_field_calibration(args.calibration_points, args.field_spec)
        _, transforms = run_game.image_point_transforms_for(rg_args)
        homography = np.asarray(calibration[f"{args.camera}_camera"]["homography_img_to_field"], dtype=np.float64)
        field_of_play = build_field_of_play_mask(
            size[0],
            size[1],
            homography,
            field_spec,
            transforms.get(f"{args.camera}_camera"),
            margin_m=float(config.field_of_play_margin_m),
        )
    elif config.field_of_play_filter_enabled:
        config = replace(config, field_of_play_filter_enabled=False)  # no calibration for this footage

    detector = make_ball_detector("rfdetr-base", args.weights, ComputeProfile())
    manager = BallTrackManagerV2(
        detector=detector,
        frame_width=size[0],
        frame_height=size[1],
        config=config,
        batch_tiles=False,
        field_of_play=field_of_play,
    )

    # Count every detector call; a broad search is the calls made inside one _tiled_candidates.
    calls = {"n": 0}
    real_detect = detector.detect

    def detect(*a, **k):
        calls["n"] += 1
        return real_detect(*a, **k)

    detector.detect = detect
    searches = []  # (fed frame, kind, tiles run)
    real_tiled = manager._tiled_candidates

    def tiled(frame_bgr, tiles, upscale, score_min):
        before = calls["n"]
        out = real_tiled(frame_bgr, tiles, upscale, score_min)
        kind = "global" if len(tiles) == config.tile_rows * config.tile_cols else "full_frame"
        searches.append((manager.current_frame_index, kind, calls["n"] - before))
        return out

    manager._tiled_candidates = tiled
    motion = {"n": 0}
    real_motion = manager._motion_score

    def motion_score(*a, **k):
        motion["n"] += 1
        return real_motion(*a, **k)

    manager._motion_score = motion_score

    first_index = int(args.start)
    if args.seed_spots:
        for xy in args.seed_spots.split(";"):
            x, y = (float(v) for v in xy.split(","))
            spot = {"x": x, "y": y, "first": first_index, "last": first_index}
            manager.static_spots.append(spot)
            manager.static_spot_history.append(spot)

    measure_from = int(args.start if args.measure_from is None else args.measure_from)
    per_frame = []
    started = time.time()

    def write(complete: bool) -> Dict[str, Any]:
        result = {
            "complete": complete,
            "args": {k: str(v) for k, v in vars(args).items()},
            "frame_size": list(size),
            "source_size": [width, height],
            "mac_wall_s": round(time.time() - started, 1),
            "all": summary(per_frame),
            "window": summary([r for r in per_frame if r["source_frame"] >= measure_from]),
            "stats": {k: v for k, v in manager.stats.items() if isinstance(v, (int, float))},
            "static_spots": [{k: float(v) for k, v in s.items()} for s in manager.static_spot_history],
            "per_frame": per_frame,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result))
        return result

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start))
    index = first_index
    for i in range(int(args.source_frames)):
        ok, frame = cap.read()
        if not ok:
            break
        if i % int(args.stride):
            continue
        if args.downscale:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        calls_before, searches_before, motion_before = calls["n"], len(searches), motion["n"]
        observation, _debug = manager.step(frame, index)
        broad = searches[searches_before:]
        broad_tiles = sum(t for _f, _k, t in broad)
        local_calls = calls["n"] - calls_before - broad_tiles
        per_frame.append(
            {
                "fed": index - first_index,
                "source_frame": int(args.start) + i,
                "broad": [[k, t] for _f, k, t in broad],
                "local": local_calls,
                "t4_ms": sum(t4_ms(t) for _f, _k, t in broad) + T4_CALL_MS[1] * local_calls,
                "motion_scores": motion["n"] - motion_before,
                "ball": bool(observation is not None and observation.confirmed),
            }
        )
        index += 1
        if len(per_frame) % 100 == 0:
            write(complete=False)  # a stopped run keeps what it measured
            print(f"{len(per_frame)} fed frames, {time.time() - started:.0f} s", flush=True)
    cap.release()

    result = write(complete=True)
    print(json.dumps({k: result[k] for k in ("frame_size", "mac_wall_s", "all", "window")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
