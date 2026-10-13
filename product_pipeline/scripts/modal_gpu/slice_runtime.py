"""Full run_game on a 30-s slice of the Pro Kick practice (both cameras), per GPU and variant.

A variant is a compute profile plus extra run_game flags, e.g. "gpu --sequential-cameras". One
container per GPU type and CPU count runs the variants one after the other on the same hardware.
CPUs are a hard cap, like an AWS machine's vCPUs (a g4dn.xlarge / g6.xlarge has 4, a g4dn.2xlarge /
g6.2xlarge 8): Modal's plain `cpu=4.0` is only a reservation, and such a container may use up to 20
CPUs (cgroup quota measured 2026-10-13). Per-stage times and peak GPU
memory come from the run manifest; every output JSON is fingerprinted and each pair of variants is
compared byte for byte (list a variant twice to see whether a run repeats itself exactly).
Code: /code_gpu.tar.gz; inputs under /payload on the `skillytics-bench` volume.

  modal run product_pipeline/scripts/modal_gpu/slice_runtime.py --variants "gpu,gpu --sequential-cameras" --cpus 4,8
"""

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import time

import modal

app = modal.App("skillytics-gpu-slice")
volume = modal.Volume.from_name("skillytics-bench", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "ffmpeg")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        "numpy==2.0.2",
        "opencv-python-headless==4.10.0.84",
        "opencv-python==4.10.0.84",  # supervision/trackers pull opencv-python; keep cv2 at the Mac's 4.10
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
    )
)
WORK = "/root/skillytics"
ARGS = [
    "--left-video", "data/test_clips/prokick_practice_cam0_1790_30s.mp4",
    "--right-video", "data/test_clips/prokick_practice_cam1_1790_30s.mp4",
    "--calibration-points", "output/pose_check_practice_1710_end_v2/game_calibration.yaml",
    "--field-spec", "product_pipeline/calibration/field_37_25x27_75.yaml",
    "--camera-intrinsics", "product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json",
    "--undistort-mode", "fisheye", "--fisheye-balance", "0.0",
    "--ball-weights", "models/ball-rfdetr-base-phase2i.pth",
    "--identity-mode", "reid", "--session-type", "practice",
]


def _run_variant(gpu_label: str, index: int, variant: str) -> dict:
    profile, *extra = variant.split()
    out_dir = f"output/slice_{gpu_label}_{index}_{'_'.join(t.strip('-') for t in variant.split())}"
    util_log = open(f"{WORK}/gpu_util.log", "w")
    dmon = subprocess.Popen(["nvidia-smi", "dmon", "-s", "u", "-d", "2"], stdout=util_log, stderr=subprocess.STDOUT)
    started = time.time()
    proc = subprocess.run(
        ["python", "-u", "-m", "product_pipeline.run_game", *ARGS, "--output-dir", out_dir,
         "--compute-profile", profile, *extra],
        cwd=WORK, env=dict(os.environ, PYTHONPATH="product_pipeline/src"), capture_output=True, text=True,
    )
    wall_s = time.time() - started
    dmon.terminate()
    util_log.close()
    utils = [int(p[1]) for p in (line.split() for line in open(f"{WORK}/gpu_util.log")) if len(p) > 1 and p[0].isdigit()]
    result = {"gpu": gpu_label, "variant": variant, "exit": proc.returncode, "wall_s": round(wall_s, 1),
              "gpu_util_mean": round(sum(utils) / len(utils), 1) if utils else None, "cpus": os.cpu_count()}
    manifest = f"{WORK}/{out_dir}/run_manifest.json"
    if os.path.exists(manifest):
        m = json.load(open(manifest))
        result["timings_s"] = {k: round(v, 1) for k, v in (m.get("timings_s") or {}).items() if v >= 1}
        result["cuda_peak_memory_gb"] = (m.get("runtime") or {}).get("cuda_peak_memory_gb")
        result["fingerprints"] = {
            name: hashlib.sha256(open(f"{WORK}/{out_dir}/{name}", "rb").read()).hexdigest()[:16]
            for name in sorted(os.listdir(f"{WORK}/{out_dir}"))
            if name.endswith(".json") and name != "run_manifest.json"
        }
        shutil.copytree(f"{WORK}/{out_dir}", f"/bench/slice_results/{os.path.basename(out_dir)}",
                        ignore=shutil.ignore_patterns("*.mp4"), dirs_exist_ok=True)
        volume.commit()
    else:
        result["log_tail"] = (proc.stdout + proc.stderr)[-2500:]
    return result


def _run(gpu_label: str, variants: list) -> list:
    os.makedirs(WORK, exist_ok=True)
    with tarfile.open("/bench/code_gpu.tar.gz") as archive:
        archive.extractall(WORK)
    for sub in ("models", "data", "output"):
        shutil.copytree(f"/bench/payload/{sub}", f"{WORK}/{sub}", dirs_exist_ok=True)
    return [_run_variant(gpu_label, index, variant) for index, variant in enumerate(variants)]


@app.function(image=image, gpu="T4", cpu=(4.0, 4.0), memory=16384, timeout=3 * 3600, volumes={"/bench": volume})
def slice_t4(label: str, variants: list) -> list:
    return _run(label, variants)


@app.function(image=image, gpu="L4", cpu=(4.0, 4.0), memory=16384, timeout=3 * 3600, volumes={"/bench": volume})
def slice_l4(label: str, variants: list) -> list:
    return _run(label, variants)


@app.local_entrypoint()
def main(variants: str = "gpu,gpu --sequential-cameras", gpus: str = "t4,l4", cpus: str = "4"):
    functions = {"t4": slice_t4, "l4": slice_l4}
    calls = {}
    for gpu in gpus.split(","):
        for count in (int(c) for c in cpus.split(",")):
            function = functions[gpu] if count == 4 else functions[gpu].with_options(cpu=(float(count), float(count)))
            calls[f"{gpu}_{count}cpu"] = function.spawn(f"{gpu}_{count}cpu", variants.split(","))
    for label, call in calls.items():
        rows = call.get()
        for row in rows:
            print(json.dumps({k: v for k, v in row.items() if k != "fingerprints"}, indent=1), flush=True)
        for i, a in enumerate(rows):
            for j in range(i + 1, len(rows)):
                fa, fb = a.get("fingerprints") or {}, rows[j].get("fingerprints") or {}
                differ = sorted(n for n in set(fa) | set(fb) if fa.get(n) != fb.get(n))
                print(f"{label}: [{i}] '{a['variant']}' vs [{j}] '{rows[j]['variant']}' differing outputs: {differ or 'none'}")
