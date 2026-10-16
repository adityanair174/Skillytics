"""Same ball answers, faster? Builds of the code side by side on one T4 with 4 CPUs (an AWS g4dn.xlarge).

Each build tracks the ball over 60 s of QF-1 (frames 9000-10800, real play) with the production
setting and the gpu profile: one camera, then both cameras at once (as slices run them). Builds
take turns on the same machine, so their times compare. For every run the script records the time
per frame, GPU utilisation (NVML, every 100 ms) and CPU time, and checks that each build's ball
output (every frame of both cameras, the tracker's counters) equals the first build's, byte for byte.

  modal run deploy/gpu/cloud_tests/ball_speed_ab.py --builds "before=code_gpu_base.tar.gz,after=code_gpu.tar.gz"

A build is NAME=TARBALL[:ENV=VALUE...], a code tarball on the `skillytics-bench` volume (made as in
README.md) with optional environment settings: BALL_COMPUTE_PROFILE (default gpu) picks the compute
profile, e.g. "trt=code_gpu.tar.gz:BALL_COMPUTE_PROFILE=gpu-tensorrt:SKILLYTICS_TENSORRT_CACHE=/bench/tensorrt_cache"
(engines built on first use are kept on the volume). Outputs: /ball_speed_ab/<tag>/ on the volume
(summary.json and each run's ball output). Needs /payload (models, the QF-era calibration) and
/qf1_videos, as ball_profile.py.
"""

import json
import os
import shutil
import subprocess
import tarfile

import modal

app = modal.App("skillytics-ball-speed-ab")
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
        "nvidia-ml-py==12.570.86",
        "onnx==1.17.0",
        "tensorrt-cu12==10.13.3.9",
    )
)
GPU = dict(image=image, gpu="T4", cpu=(4.0, 4.0), memory=16384, timeout=4 * 3600, volumes={"/bench": volume})

RUN = r'''
import json
import os
import resource
import sys
import threading
import time
from functools import partial
from pathlib import Path

import numpy as np
import pynvml

import product_pipeline.ball_tracking as bt
import product_pipeline.run_game as run_game
from product_pipeline.calibrate_field import load_field_spec, solve_field_calibration
from product_pipeline.compute_profile import resolve_compute_profile
from product_pipeline.parallel_cameras import run_cameras

out_dir, start, frames, cameras = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(",")
out_dir.mkdir(parents=True, exist_ok=True)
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
profile = resolve_compute_profile(os.environ.get("BALL_COMPUTE_PROFILE", "gpu"))
weights = Path("models/ball-rfdetr-base-phase2i.pth")
loaded = time.perf_counter()
detector = bt.make_ball_detector("rfdetr-base", weights, profile)
load_s = time.perf_counter() - loaded

def track(camera):
    return bt.run_ball_tracking_single_camera(
        video_path=videos[camera], camera_id=camera, weights_path=weights, model_name="rfdetr-base",
        homography_img_to_field=np.asarray(calibration[f"{camera}_camera"]["homography_img_to_field"], dtype=np.float64),
        field_spec=field_spec, config=config, image_point_transform=transforms.get(f"{camera}_camera"),
        compute_profile=profile, detector=detector, start_frame=start, end_frame=start + frames,
    )

def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))

pynvml.nvmlInit()
gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
samples, stop = [], threading.Event()
def sample():
    while not stop.is_set():
        samples.append(pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu)
        time.sleep(0.1)
thread = threading.Thread(target=sample, daemon=True)
thread.start()
usage0, wall0 = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
results = run_cameras([partial(track, camera) for camera in cameras], True)
wall = time.perf_counter() - wall0
usage1 = resource.getrusage(resource.RUSAGE_SELF)
stop.set()
thread.join()
for camera, result in zip(cameras, results):
    (out_dir / f"{camera}.json").write_text(json.dumps({"frames": result["frames"], "stats": result["stats"]}, sort_keys=True, default=plain))
cpu = (usage1.ru_utime - usage0.ru_utime) + (usage1.ru_stime - usage0.ru_stime)
util = np.asarray(samples, float)
print("RESULT " + json.dumps({
    "cameras": cameras,
    "wall_s": round(wall, 1),
    "ms_per_frame": round(1000 * wall / frames, 1),
    "cpu_cores_busy": round(cpu / wall, 2),
    "gpu_util_pct": round(float(util.mean()), 1),
    "detector_load_s": round(load_s, 1),
    "ball_frames": [sum(1 for f in r["frames"] if f.get("ball_detected")) for r in results],
}), flush=True)
'''


def _parse_builds(spec: str) -> list:
    builds = []
    for item in spec.split(","):
        name, rest = item.split("=", 1)
        tarball, *settings = rest.split(":")
        builds.append({"name": name, "tarball": tarball, "env": dict(s.split("=", 1) for s in settings)})
    return builds


@app.function(**GPU)
def compare(builds: list, tag: str, start: int, frames: int) -> dict:
    os.makedirs("/root/videos", exist_ok=True)  # local disk, so decoding is not timed over the network volume
    for camera in ("cam0", "cam1"):
        shutil.copy(f"/bench/qf1_videos/{camera}_2025-07-05_16-52-17.mp4", f"/root/videos/{camera}.mp4")
    for build in builds:
        work = f"/root/build_{build['name']}"
        os.makedirs(work, exist_ok=True)
        with tarfile.open(f"/bench/{build['tarball']}") as archive:
            archive.extractall(work)
        for sub in ("models", "output"):
            shutil.copytree(f"/bench/payload/{sub}", f"{work}/{sub}", dirs_exist_ok=True)
        with open(f"{work}/ball_run.py", "w") as f:
            f.write(RUN)
    runs = []
    for cameras in ("left", "left,right"):  # the builds take turns: one camera each, then both each
        for build in builds:
            out = f"/root/out/{tag}/{build['name']}/{cameras.replace(',', '_')}"
            proc = subprocess.run(
                ["python", "-u", "ball_run.py", out, str(start), str(frames), cameras],
                cwd=f"/root/build_{build['name']}",
                env=dict(os.environ, PYTHONPATH="product_pipeline/src", **build["env"]),
                capture_output=True, text=True,
            )
            lines = [line for line in proc.stdout.splitlines() if line.startswith("RESULT ")]
            run = {"build": build["name"], "exit": proc.returncode}
            run.update(json.loads(lines[-1][7:]) if lines else {"log_tail": (proc.stdout + proc.stderr)[-3000:]})
            if lines:
                first = f"/root/out/{tag}/{builds[0]['name']}/{cameras.replace(',', '_')}"
                run["same_output_as_" + builds[0]["name"]] = {
                    camera: open(f"{out}/{camera}.json").read() == open(f"{first}/{camera}.json").read()
                    for camera in cameras.split(",")
                }
            print(json.dumps(run), flush=True)
            runs.append(run)
    summary = {"start_frame": start, "frames": frames, "builds": builds, "runs": runs}
    os.makedirs(f"/root/out/{tag}", exist_ok=True)
    with open(f"/root/out/{tag}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    shutil.copytree(f"/root/out/{tag}", f"/bench/ball_speed_ab/{tag}", dirs_exist_ok=True)
    volume.commit()
    return summary


@app.local_entrypoint()
def main(builds: str = "before=code_gpu_base.tar.gz,after=code_gpu.tar.gz", tag: str = "free_fixes", start: int = 9000, frames: int = 1800):
    summary = compare.remote(_parse_builds(builds), tag, start, frames)
    print(json.dumps(summary["runs"], indent=1), flush=True)
