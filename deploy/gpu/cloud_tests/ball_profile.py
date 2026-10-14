"""Where the ball tracker's time goes on a T4 with 4 CPUs (an AWS g4dn.xlarge).

Ball tracking is about 80% of a slice's time on a real match. This tracks the ball over 60 s of
QF-1 (frames 9000-10800, real play) with the production
setting and the gpu compute profile, three times on the same machine:

1. one camera alone, with stage timers: frame decoding, crop and upscale, the model calls, the
   tracker's own logic, the field projection;
2. the same with a sampling profile (pyinstrument), for the call tree inside each stage;
3. both cameras at once, as slices run them, to see whether they wait for each other.

Every run also records GPU utilisation (NVML, every 100 ms) and CPU time. The timers and the
profiler only measure; the tracker runs unchanged.

  modal run deploy/gpu/cloud_tests/ball_profile.py [--tag NAME] [--start 9000 --frames 1800]

Outputs on the `skillytics-bench` volume under /ball_profile/<tag>/: summary.json and the
profiles. Needs /code_gpu.tar.gz, /payload (models, the QF-era calibration) and /qf1_videos.
"""

import json
import os
import shutil
import subprocess
import tarfile
import time

import modal

app = modal.App("skillytics-ball-profile")
volume = modal.Volume.from_name("skillytics-bench", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "ffmpeg")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        "numpy==2.0.2",
        "opencv-python-headless==4.10.0.84",
        "opencv-python==4.10.0.84",
        "PyYAML==6.0.2",
        "rfdetr==1.4.3",
        "supervision==0.26.1",
        "trackers==2.2.0",
        "transformers==4.57.6",
        "peft==0.18.1",
        "scipy==1.17.1",
        "pyinstrument==4.7.3",
        "nvidia-ml-py==12.570.86",
    )
)
WORK = "/root/skillytics"
GPU = dict(image=image, gpu="T4", cpu=(4.0, 4.0), memory=16384, timeout=3 * 3600, volumes={"/bench": volume})

PROFILE = r'''
import json
import resource
import sys
import threading
import time
from collections import defaultdict
from functools import partial, wraps
from pathlib import Path

import cv2
import numpy as np
import pynvml

import product_pipeline.ball_track_manager_v2 as btm
import product_pipeline.ball_tracking as bt
import product_pipeline.run_game as run_game
from product_pipeline.calibrate_field import load_field_spec, solve_field_calibration
from product_pipeline.compute_profile import resolve_compute_profile
from product_pipeline.parallel_cameras import run_cameras

out_dir, start, frames = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
end = start + frames
videos = {"left": Path("/root/videos/cam0.mp4"), "right": Path("/root/videos/cam1.mp4")}
args = run_game.build_parser().parse_args([
    "--left-video", str(videos["left"]), "--right-video", str(videos["right"]),
    "--calibration-points", "output/qf_era_calibration/calibration_qf_era_camera_model.yaml",
    "--field-spec", "product_pipeline/calibration/field_37_25x27_75.yaml",
    "--camera-intrinsics", "output/qf_era_calibration/camera_intrinsics_qf_era.json",
    "--undistort-mode", "fisheye", "--fisheye-balance", "0.0", "--output-dir", "/tmp/unused",
])
field_spec = load_field_spec(args.field_spec)
calibration = solve_field_calibration(args.calibration_points, args.field_spec)
_, transforms = run_game.image_point_transforms_for(args)
config = bt.load_ball_track_config(bt.default_product_ball_track_config_path())
profile = resolve_compute_profile("gpu")
weights = Path("models/ball-rfdetr-base-phase2i.pth")

# ---- stage timers: inclusive seconds and calls, summed over threads ----
totals, calls, lock = defaultdict(float), defaultdict(int), threading.Lock()

def timed(name, fn):
    @wraps(fn)
    def wrapper(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            dt = time.perf_counter() - t0
            with lock:
                totals[name] += dt
                calls[name] += 1
    return wrapper

real_reader = bt.frame_reader
bt.frame_reader = lambda *a, **k: timed("decode frame (cv2 read)", real_reader(*a, **k))
for name in (
    "step", "_static_spot_survey", "_local_candidates", "_global_candidates", "_full_frame_candidates",
    "_confirm_pending_fallback", "_rank_for_update", "_rank_global", "_candidates_from_detections", "_nms",
    "_build_tiles", "_motion_score", "_observe_static_candidates", "_static_spot_filter",
):
    if hasattr(btm.BallTrackManagerV2, name):
        setattr(btm.BallTrackManagerV2, name, timed(f"manager.{name}", getattr(btm.BallTrackManagerV2, name)))
for name in ("detect", "detect_batch", "_model_input"):
    setattr(btm.RFDETRRoiBallDetector, name, timed(f"detector.{name}", getattr(btm.RFDETRRoiBallDetector, name)))
# The model calls (prepare the batch, the trace, copy the results back), split by batch size.
model_calls = {
    n: timed(f"model call [{label}]", btm.RFDETRRoiBallDetector._gpu_predict)
    for n, label in ((1, "one ROI"), (32, "batch of 32 tiles"))
}
btm.RFDETRRoiBallDetector._gpu_predict = lambda self, model, images, threshold: model_calls[
    1 if len(images) == 1 else 32
](self, model, images, threshold)
bt._observation_to_frame_entry = timed("projection (_observation_to_frame_entry)", bt._observation_to_frame_entry)

class _Cv2(object):
    """cv2 for the tracker module, with resize timed (the crop upscale before every model call)."""
    def __getattr__(self, name):
        return getattr(cv2, name)
proxy = _Cv2()
proxy.resize = timed("cv2.resize (crop upscale)", cv2.resize)
btm.cv2 = proxy

detector = bt.make_ball_detector("rfdetr-base", weights, profile)

pynvml.nvmlInit()
gpu = pynvml.nvmlDeviceGetHandleByIndex(0)

def track(camera):
    return bt.run_ball_tracking_single_camera(
        video_path=videos[camera], camera_id=camera, weights_path=weights, model_name="rfdetr-base",
        homography_img_to_field=np.asarray(calibration[f"{camera}_camera"]["homography_img_to_field"], dtype=np.float64),
        field_spec=field_spec, config=config, image_point_transform=transforms.get(f"{camera}_camera"),
        compute_profile=profile, detector=detector, start_frame=start, end_frame=end,
    )

def measure(label, work):
    totals.clear(); calls.clear()
    samples, stop = [], threading.Event()
    def sample():
        while not stop.is_set():
            samples.append(pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu)
            time.sleep(0.1)
    thread = threading.Thread(target=sample, daemon=True); thread.start()
    usage0, wall0 = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
    results = work()
    wall = time.perf_counter() - wall0
    usage1 = resource.getrusage(resource.RUSAGE_SELF)
    stop.set(); thread.join()
    cpu = (usage1.ru_utime - usage0.ru_utime) + (usage1.ru_stime - usage0.ru_stime)
    tracked = sum(r["total_frames"] for r in results)
    util = np.asarray(samples, float)
    summary = {
        "run": label,
        "frames_tracked": tracked,
        "wall_s": round(wall, 1),
        "ms_per_frame_wall": round(1000 * wall / max(1, tracked / len(results)), 1),
        "cpu_s": round(cpu, 1),
        "cpu_cores_busy": round(cpu / wall, 2),
        "gpu_util_pct": {"mean": round(float(util.mean()), 1), "p50": float(np.percentile(util, 50)), "p90": float(np.percentile(util, 90)), "zero_pct": round(float((util == 0).mean() * 100), 1)},
        "stages_s": {k: round(v, 2) for k, v in sorted(totals.items(), key=lambda kv: -kv[1])},
        "stage_calls": dict(calls),
        "tracker_stats": [{k: v for k, v in r["stats"].items() if isinstance(v, (int, float))} for r in results],
        "ball_frames": [sum(1 for f in r["frames"] if f.get("ball_detected")) for r in results],
    }
    print(json.dumps({k: summary[k] for k in ("run", "wall_s", "ms_per_frame_wall", "cpu_cores_busy", "gpu_util_pct")}), flush=True)
    return summary

runs = []
runs.append(measure("one camera, timers", lambda: [track("left")]))

from pyinstrument import Profiler
profiler = Profiler(interval=0.002)
profiler.start()
runs.append(measure("one camera, timers + sampling profile", lambda: [track("left")]))
profiler.stop()
(out_dir / "one_camera_profile.txt").write_text(profiler.output_text(unicode=False, color=False, show_all=False))
(out_dir / "one_camera_profile.html").write_text(profiler.output_html())

runs.append(measure("both cameras at once, timers", lambda: run_cameras([partial(track, "left"), partial(track, "right")], True)))
(out_dir / "summary.json").write_text(json.dumps({"start_frame": start, "frames": frames, "runs": runs}, indent=1))
'''


@app.function(**GPU)
def profile_ball(tag: str, start: int, frames: int) -> dict:
    os.makedirs(WORK, exist_ok=True)
    with tarfile.open("/bench/code_gpu.tar.gz") as archive:
        archive.extractall(WORK)
    for sub in ("models", "output"):
        shutil.copytree(f"/bench/payload/{sub}", f"{WORK}/{sub}", dirs_exist_ok=True)
    os.makedirs("/root/videos", exist_ok=True)  # local disk, so decoding is not timed over the network volume
    for camera in ("cam0", "cam1"):
        shutil.copy(f"/bench/qf1_videos/{camera}_2025-07-05_16-52-17.mp4", f"/root/videos/{camera}.mp4")
    with open(f"{WORK}/profile_ball.py", "w") as f:
        f.write(PROFILE)
    out = f"/root/out/{tag}"
    started = time.time()
    proc = subprocess.run(
        ["python", "-u", "profile_ball.py", out, str(start), str(frames)],
        cwd=WORK, env=dict(os.environ, PYTHONPATH="product_pipeline/src"), capture_output=True, text=True,
    )
    shutil.copytree(out, f"/bench/ball_profile/{tag}", dirs_exist_ok=True) if os.path.isdir(out) else None
    volume.commit()
    return {"exit": proc.returncode, "wall_s": round(time.time() - started, 1), "log_tail": (proc.stdout + proc.stderr)[-4000:]}


@app.local_entrypoint()
def main(tag: str = "qf1_9000", start: int = 9000, frames: int = 1800):
    print(json.dumps(profile_ball.remote(tag, start, frames), indent=1), flush=True)
