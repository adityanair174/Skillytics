"""One live slice, as a slice job tracks it, with what each stage costs the machine
(LIVE_12MP_COSTING_2026_10_17.md, "Measured on a T4").

`slice` runs match_chunks.run_live_slice (player detection and tracking, identity features, ball
tracking; both cameras at once on the gpu profile) over frames `--start` to `--end` of two files that
start at match frame `--first-frame`, then with `--footage` the app's footage
(app_replay.encode_piece, one camera after the other, as process_live_slice does). Every second it
samples the CPU time the machine spent (cgroup cpu.stat in a container, else this process and its
children) and the GPU's busy % and memory (nvidia-smi), and splits them by stage at the stage
boundaries match_chunks itself times. `decode` reads `--frames` frames of both files at once, as the
two camera threads do, and nothing else.

`--downscale 1920x1080` resizes every frame after decoding (INTER_AREA to half size, then linear),
in every reader: a tracker on 1080p frames read from 12-MP files.

No calibration exists for the June 12-MP footage, so the pitch filter is off (otherwise the
production ball config) and a placeholder calibration (the template's image points scaled to the
frame width) serves only the projection of the output.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2

# T4 trace time of one ball model call by tiles (GPU_COMPUTE_PROFILE_2026_10_13.md); without the pitch
# filter a global sweep is 32 tiles, a full-frame search and a static-spot survey 16.
T4_MS = {"global_sweeps": 236.0, "full_frame_sweeps": 118.0, "static_spot_surveys": 118.0, "local_searches": 10.0}


# ---- sampling --------------------------------------------------------------------------------------
def _cpu_now() -> Tuple[float, int, float]:
    """CPU seconds spent so far, and the cgroup's throttled periods and seconds."""
    stat = Path("/sys/fs/cgroup/cpu.stat")
    if stat.exists():
        fields = dict(line.split() for line in stat.read_text().splitlines() if line.strip())
        return (
            int(fields["usage_usec"]) / 1e6,
            int(fields.get("nr_throttled", 0)),
            int(fields.get("throttled_usec", 0)) / 1e6,
        )
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system, 0, 0.0


class Sampler:
    def __init__(self, period_s: float = 1.0) -> None:
        self.cpu: List[Tuple[float, float, int, float]] = []
        self.gpu: List[Tuple[float, float, float]] = []
        self._stop = threading.Event()
        self._period = period_s
        self._smi = None

    def start(self) -> "Sampler":
        threading.Thread(target=self._cpu_loop, daemon=True).start()
        try:
            self._smi = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                    "-lms",
                    str(int(self._period * 1000)),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            threading.Thread(target=self._gpu_loop, daemon=True).start()
        except OSError:
            self._smi = None
        return self

    def _cpu_loop(self) -> None:
        while not self._stop.is_set():
            self.cpu.append((time.time(), *_cpu_now()))
            self._stop.wait(self._period)

    def _gpu_loop(self) -> None:
        for line in self._smi.stdout:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit():
                self.gpu.append((time.time(), float(parts[0]), float(parts[1])))

    def stop(self) -> None:
        self.cpu.append((time.time(), *_cpu_now()))
        self._stop.set()
        if self._smi is not None:
            self._smi.terminate()

    def window(self, t0: float, t1: float) -> Dict[str, Any]:
        inside = [row for row in self.cpu if t0 <= row[0] <= t1]
        out: Dict[str, Any] = {}
        if len(inside) >= 2:
            (a, ca, na, ta), (b, cb, nb, tb) = inside[0], inside[-1]
            out["cpu_cores_busy"] = round((cb - ca) / (b - a), 2)
            out["cpu_throttled_periods"] = nb - na
            out["cpu_throttled_s"] = round(tb - ta, 1)
        gpu = [row for row in self.gpu if t0 <= row[0] <= t1]
        if gpu:
            out["gpu_busy_pct"] = round(sum(r[1] for r in gpu) / len(gpu), 1)
            out["gpu_mem_used_max_mib"] = int(max(r[2] for r in gpu))
        return out


def machine() -> Dict[str, Any]:
    info: Dict[str, Any] = {"os_cpu_count": os.cpu_count()}
    if hasattr(os, "sched_getaffinity"):
        info["affinity_cpus"] = len(os.sched_getaffinity(0))
    for path, key in (("/sys/fs/cgroup/cpu.max", "cgroup_cpu_max"), ("/proc/cpuinfo", "cpu_model")):
        if Path(path).exists():
            text = Path(path).read_text()
            info[key] = (
                text.strip()
                if key == "cgroup_cpu_max"
                else next(
                    (line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith("model name")), None
                )
            )
    try:
        info["gpu"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        ).stdout.strip()
    except OSError:
        pass
    info["cv2_threads"] = cv2.getNumThreads()
    return info


# ---- 1080p frames from 12-MP files ------------------------------------------------------------------
def install_downscale(width: int, height: int) -> None:
    real = cv2.VideoCapture

    def shrink(frame):
        if frame is None:
            return frame
        if frame.shape[1] >= 2 * width:
            frame = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2), interpolation=cv2.INTER_AREA)
        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        return frame

    class Downscaled:
        def __init__(self, *args, **kwargs) -> None:
            self._cap = real(*args, **kwargs)

        def read(self, *args):
            ok, frame = self._cap.read(*args)
            return ok, shrink(frame) if ok else frame

        def retrieve(self, *args):
            ok, frame = self._cap.retrieve(*args)
            return ok, shrink(frame) if ok else frame

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return float(width)
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return float(height)
            return self._cap.get(prop)

        def __getattr__(self, name):
            return getattr(self._cap, name)

    cv2.VideoCapture = Downscaled


# ---- stage clock -----------------------------------------------------------------------------------
class StageClock:
    """Stands in for match_chunks' `time` module: keeps every time.time() _track_chunk takes (each
    stage's start and end), and the GPU memory peak since the previous one."""

    def __init__(self) -> None:
        self.calls: List[Tuple[float, float | None, float | None]] = []

    def time(self) -> float:
        peak = reserved = None
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_initialized():
                peak = torch.cuda.max_memory_allocated() / 1e9
                reserved = torch.cuda.max_memory_reserved() / 1e9
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        now = time.time()
        self.calls.append((now, peak, reserved))
        return now

    def __getattr__(self, name):
        return getattr(time, name)


# ---- runs ------------------------------------------------------------------------------------------
def placeholder_calibration(template: Path, frame_width: int, out: Path) -> Path:
    import yaml

    payload = yaml.safe_load(template.read_text(encoding="utf-8"))
    for side in ("left_camera", "right_camera"):
        cam = payload[side]
        scale = frame_width / float(cam["image_size_px"]["width_px"])
        cam["image_points"] = [[round(x * scale, 3), round(y * scale, 3)] for x, y in cam["image_points"]]
        cam["image_size_px"] = {k: int(round(v * scale)) for k, v in cam["image_size_px"].items()}
    payload["placeholder"] = f"{template.name} scaled x{scale:.3f} for a cost run; not a calibration"
    out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out


def ball_config_without_pitch_filter(out: Path) -> Path:
    from product_pipeline.ball_tracking import default_product_ball_track_config_path

    config = json.loads(default_product_ball_track_config_path().read_text(encoding="utf-8"))
    config["field_of_play_filter_enabled"] = False
    out.write_text(json.dumps(config, indent=1), encoding="utf-8")
    return out


def frame_size(video: Path) -> Tuple[int, int]:
    cap = cv2.VideoCapture(str(video))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()


def run_slice(args: argparse.Namespace) -> Dict[str, Any]:
    from product_pipeline import run_game
    from product_pipeline.gpu import match_chunks
    from product_pipeline.gpu.app_replay import encode_piece

    if args.ball_warmup is not None:  # smoke tests only: production is 960
        match_chunks.BALL_WARMUP_FRAMES = int(args.ball_warmup)
    if args.player_warmup is not None:  # smoke tests only: production is 120
        match_chunks.PLAYER_WARMUP_FRAMES = int(args.player_warmup)
    args.out.mkdir(parents=True, exist_ok=True)
    width = frame_size(args.left)[0]
    if args.downscale:
        w, h = (int(v) for v in args.downscale.split("x"))
        install_downscale(w, h)
        width = w
    calibration = placeholder_calibration(args.calibration_template, width, args.out / "placeholder_calibration.yaml")
    ball_config = ball_config_without_pitch_filter(args.out / "ball_config_no_pitch_filter.json")
    argv = [
        "--left-video",
        str(args.left),
        "--right-video",
        str(args.right),
        "--right-offset-frames",
        "0",
        "--calibration-points",
        str(calibration),
        "--field-spec",
        str(args.field_spec),
        "--ball-weights",
        str(args.ball_weights),
        "--ball-config",
        str(ball_config),
        "--identity-mode",
        "reid",
        "--session-type",
        "match",
        "--compute-profile",
        args.compute_profile,
        "--output-dir",
        str(args.out / "slice"),
    ]
    clock = StageClock()
    match_chunks.time = clock
    chunk = match_chunks.Chunk(0, args.start, args.end)
    sampler = Sampler().start()
    started = time.time()
    meta = match_chunks.run_live_slice(
        run_game.build_parser().parse_args(argv), chunk, {"left": args.first_frame, "right": args.first_frame}
    )
    tracked = time.time()
    footage: Dict[str, float] = {}
    if args.footage:
        for side, video in (("left", args.left), ("right", args.right)):
            t0 = time.time()
            encode_piece(video, args.first_frame, args.start, args.end, args.out / f"replay_{side}.mp4")
            footage[side] = time.time() - t0
    finished = time.time()
    sampler.stop()

    frames = {
        "detect_track": chunk.end - chunk.player_from,
        "identity_features": chunk.end - chunk.start,
        "ball_tracking": chunk.end - chunk.ball_from,
        "app_footage": chunk.end - chunk.start,
    }
    names = list(meta["timings_s"])  # in the order _track_chunk ran them, two clock calls each
    stages: Dict[str, Any] = {}
    for i, name in enumerate(names):
        (t0, _p0, _r0), (t1, peak, reserved) = clock.calls[2 * i], clock.calls[2 * i + 1]
        stages[name] = {
            "wall_s": round(t1 - t0, 1),
            "frames": frames[name],
            "ms_per_frame_pair": round(1000 * (t1 - t0) / frames[name], 1),
            **sampler.window(t0, t1),
            "cuda_peak_allocated_gb": round(peak, 2) if peak is not None else None,
            "cuda_peak_reserved_gb": round(reserved, 2) if reserved is not None else None,
        }
    if args.footage:
        stages["app_footage"] = {
            "wall_s": round(finished - tracked, 1),
            "per_camera_s": {k: round(v, 1) for k, v in footage.items()},
            "frames": frames["app_footage"],
            "ms_per_frame_pair": round(1000 * (finished - tracked) / frames["app_footage"], 1),
            **sampler.window(tracked, finished),
        }

    ball: Dict[str, Any] = {}
    for side in ("left", "right"):
        path = args.out / "slice" / f"ball_{side}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        stats = payload.get("stats") or {}
        own = [f for f in payload["frames"] if int(f["frame_index"]) >= chunk.start]
        searches = {k: int(stats.get(k, 0)) for k in T4_MS}
        ball[side] = {
            **searches,
            "expanded_local_searches": int(stats.get("expanded_local_searches", 0)),
            "t4_model_s_priced": round(sum(T4_MS[k] * v for k, v in searches.items()) / 1000, 1),
            "frames_with_ball": sum(1 for f in payload["frames"] if f.get("ball_detected")),
            "frames": len(payload["frames"]),
            "own_frames_with_ball": sum(1 for f in own if f.get("ball_detected")),
            "own_frames": len(own),
        }
    players = {}
    for side in ("left", "right"):
        path = args.out / "slice" / f"detections_{side}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            players[side] = {
                "frames": len(payload["frames"]),
                "boxes": sum(len(f["tracks"]) for f in payload["frames"]),
            }
    peaks = [p for _t, p, _r in clock.calls if p is not None]
    return {
        "mode": "slice",
        "downscale": args.downscale,
        "frame_width_seen": width,
        "chunk": {
            "start": chunk.start,
            "end": chunk.end,
            "player_from": chunk.player_from,
            "ball_from": chunk.ball_from,
        },
        "first_frame": args.first_frame,
        "compute_profile": args.compute_profile,
        "machine": machine(),
        "total_wall_s": round(finished - started, 1),
        "slice_wall_s": round(tracked - started, 1),
        "stages": stages,
        "whole": sampler.window(started, finished),
        "cuda_peak_memory_gb": round(max(peaks), 2) if peaks else None,
        "identity": meta.get("identity"),
        "ball": ball,
        "players": players,
    }


def run_decode(args: argparse.Namespace) -> Dict[str, Any]:
    from product_pipeline.video_frames import frame_reader, set_first_frame

    if args.downscale:
        w, h = (int(v) for v in args.downscale.split("x"))
        install_downscale(w, h)
    per_camera: Dict[str, float] = {}

    def read(side: str, video: Path) -> None:
        set_first_frame(video, args.first_frame)
        cap = cv2.VideoCapture(str(video))
        reader = frame_reader(cap, video, args.start, args.start + args.frames)
        t0 = time.time()
        n = 0
        while reader()[0]:
            n += 1
        per_camera[side] = (time.time() - t0) * 1000 / max(1, n)
        cap.release()

    sampler = Sampler().start()
    started = time.time()
    threads = [threading.Thread(target=read, args=(s, v)) for s, v in (("left", args.left), ("right", args.right))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    finished = time.time()
    sampler.stop()
    return {
        "mode": "decode",
        "downscale": args.downscale,
        "frames_per_camera": args.frames,
        "ms_per_frame_per_camera": {k: round(v, 1) for k, v in per_camera.items()},
        "ms_per_frame_pair_wall": round((finished - started) * 1000 / args.frames, 1),
        "machine": machine(),
        **sampler.window(started, finished),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=("slice", "decode"))
    p.add_argument("--left", type=Path, required=True)
    p.add_argument("--right", type=Path, required=True)
    p.add_argument("--first-frame", type=int, required=True, help="match frame both files start at")
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--frames", type=int, default=300, help="decode: frames per camera")
    p.add_argument("--downscale", default=None, help="WxH every reader resizes frames to, e.g. 1920x1080")
    p.add_argument("--footage", action="store_true", help="slice: also encode the app's footage")
    p.add_argument("--compute-profile", default="gpu")
    p.add_argument(
        "--calibration-template", type=Path, default=Path("product_pipeline/calibration/calibration_points.yaml")
    )
    p.add_argument("--field-spec", type=Path, default=Path("product_pipeline/calibration/field_37_25x27_75.yaml"))
    p.add_argument("--ball-weights", type=Path, default=Path("models/ball-rfdetr-base-phase2i.pth"))
    p.add_argument("--ball-warmup", type=int, default=None, help="smoke tests only")
    p.add_argument("--player-warmup", type=int, default=None, help="smoke tests only")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = run_slice(args) if args.mode == "slice" else run_decode(args)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"probe_{args.mode}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
