"""Does the GPU compute profile give the same ball answers? Paired benchmark on GPU, one clip per GPU.

Baseline = the validated Mac run (standard profile) of the production ball config, scored as is;
candidate = the same config on the GPU (L4 by default, `--gpu T4` for the production GPU), gpu
profile (default), standard profile (`--profile standard`, which separates NVIDIA-vs-Apple numerics
from the gpu profile's batching) or gpu-tensorrt (`--profile gpu-tensorrt`; its engines are built
once on the same GPU type and kept on the volume, /tensorrt_cache). Both use the clip's
field-of-play mask (the night clips have none and run with the filter off).

  modal run deploy/gpu/cloud_tests/ball_parity.py [--profile standard] [--gpu T4] [--code code_gpu.tar.gz] [--tag NAME]

Results land in /pb_results_<tag>/ (tag defaults to the profile name).
"""

import json
import os
import shutil
import subprocess
import tarfile
import time

import modal

app = modal.App("skillytics-gpu-profile-parity")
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
        "boto3==1.35.78",
        "fastapi==0.115.6",
        "uvicorn==0.32.1",
        "onnx==1.17.0",
        "tensorrt-cu12==10.13.3.9",
    )
)
ENGINE_CACHE = "/bench/tensorrt_cache"
WORK = "/root/skillytics"
PROD = "product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json"
CLIPS = [
    "anchor_jan19_cam0", "anchor_jan19_cam1", "jan19_g2_cam0", "jan19_g2_cam1", "night_cam0",
    "night_cam1", "prokick_game1_cam0", "prokick_game1_cam1", "qf1_cam0", "qf1_cam1",
]


# One clip per L4; at most 8 at once (the starter plan allows 10 GPUs at a time).
@app.function(
    image=image, gpu="L4", cpu=4.0, memory=16384, timeout=3 * 3600, volumes={"/bench": volume}, max_containers=8
)
def ab_clip(clip: str, profile: str = "gpu", code: str = "code_gpu.tar.gz", tag: str = "") -> dict:
    os.makedirs(WORK, exist_ok=True)
    with tarfile.open(f"/bench/{code}") as archive:
        archive.extractall(WORK)
    shutil.copytree("/bench/payload/models", f"{WORK}/models", dirs_exist_ok=True)
    out = f"/root/ab/{clip}"
    # Baseline = the validated Mac run (standard profile) of the same config: the driver scores it as is
    # and runs only the candidate here.
    shutil.copytree(f"/bench/pb_mac_baseline/{clip}", f"{out}/baseline/{clip}", dirs_exist_ok=True)
    started = time.time()
    proc = subprocess.run(
        [
            "python", "-u", "-m", "product_pipeline.research.ab_ball_track_v2_paired_benchmark",
            "--baseline-config", PROD, "--candidate-config", PROD,
            "--field-of-play-masks", "/bench/pb/masks",
            "--video-root", "/bench/pb/videos", "--gt-root", "/bench/pb/gt_labels",
            "--output-root", out, "--clip", clip,
        ]
        + (["--candidate-compute-profile", profile] if profile != "standard" else []),
        cwd=WORK,
        env=dict(os.environ, PYTHONPATH="product_pipeline/src", SKILLYTICS_TENSORRT_CACHE=ENGINE_CACHE),
        capture_output=True,
        text=True,
    )
    result = {"clip": clip, "profile": profile, "exit": proc.returncode, "wall_s": round(time.time() - started, 1)}
    summary = f"{out}/ab_summary.json"
    if os.path.exists(summary):
        result["row"] = json.load(open(summary))["per_clip"][0]
        shutil.copytree(out, f"/bench/pb_results_{tag or profile}/{clip}", dirs_exist_ok=True)
        volume.commit()
    else:
        result["log_tail"] = (proc.stdout + proc.stderr)[-3000:]
    return result


@app.function(image=image, gpu="L4", cpu=4.0, memory=16384, timeout=3600, volumes={"/bench": volume})
def build_engines(code: str) -> dict:
    """Build the gpu-tensorrt ball engines once for this GPU type, into the volume's engine cache."""
    os.makedirs(WORK, exist_ok=True)
    with tarfile.open(f"/bench/{code}") as archive:
        archive.extractall(WORK)
    shutil.copytree("/bench/payload/models", f"{WORK}/models", dirs_exist_ok=True)
    started = time.time()
    script = (
        "from product_pipeline.ball_tracking import make_ball_detector; "
        "from product_pipeline.compute_profile import resolve_compute_profile; "
        "make_ball_detector('rfdetr-base', 'models/ball-rfdetr-base-phase2i.pth', resolve_compute_profile('gpu-tensorrt'))"
    )
    proc = subprocess.run(
        ["python", "-c", script],
        cwd=WORK,
        env=dict(os.environ, PYTHONPATH="product_pipeline/src", SKILLYTICS_TENSORRT_CACHE=ENGINE_CACHE),
        capture_output=True,
        text=True,
    )
    volume.commit()
    return {"exit": proc.returncode, "wall_s": round(time.time() - started, 1), "engines": sorted(os.listdir(ENGINE_CACHE)) if os.path.isdir(ENGINE_CACHE) else [], "log_tail": (proc.stdout + proc.stderr)[-2000:]}


@app.local_entrypoint()
def main(profile: str = "gpu", gpu: str = "L4", code: str = "code_gpu.tar.gz", tag: str = ""):
    if profile == "gpu-tensorrt":
        built = build_engines.with_options(gpu=gpu).remote(code)
        print(json.dumps(built, indent=1), flush=True)
        if built["exit"] != 0:
            raise SystemExit("the TensorRT engines did not build; no clips run")
    rows = list(ab_clip.with_options(gpu=gpu).map(CLIPS, kwargs={"profile": profile, "code": code, "tag": tag}))
    print(json.dumps(rows, indent=1))
