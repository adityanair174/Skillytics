"""The 4.9-min Pro Kick practice, whole on one GPU and split into chunks on several, for comparison.

Every container is a T4 with 4 CPUs capped (an AWS g4dn.xlarge). The whole run and the chunk runs
start together; when the chunks are done, one more container stitches them (`match_chunks merge`)
and runs the whole-match stages on the stitched bundle (`run_game --reuse-detections-from`).
Outputs land in /chunked/<chunks>/{whole,chunks,bundle,game} on the `skillytics-bench` volume.
Code: /code_gpu.tar.gz; inputs under /payload.

  modal run --detach product_pipeline/scripts/modal_gpu/chunked_match.py --chunks 4 [--no-whole --tag NAME]
"""

import json
import os
import shutil
import subprocess
import tarfile
import time

import modal

app = modal.App("skillytics-chunked-match")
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
GAME = [
    "--left-video", "data/test_clips/prokick_practice_cam0_1710_end.mp4",
    "--right-video", "data/test_clips/prokick_practice_cam1_1710_end.mp4",
    "--calibration-points", "output/pose_check_practice_1710_end_v2/game_calibration.yaml",
    "--field-spec", "product_pipeline/calibration/field_37_25x27_75.yaml",
    "--camera-intrinsics", "product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json",
    "--undistort-mode", "fisheye", "--fisheye-balance", "0.0",
    "--ball-weights", "models/ball-rfdetr-base-phase2i.pth",
    "--identity-mode", "reid", "--session-type", "practice",
    "--compute-profile", "gpu",
]
# The finish step must not get --ball-weights: with it, run_game re-runs the ball tracker over the
# whole match instead of taking the bundle's stitched ball tracks.
FINISH = [arg for i, arg in enumerate(GAME) if arg != "--ball-weights" and (i == 0 or GAME[i - 1] != "--ball-weights")]
GPU = dict(image=image, gpu="T4", cpu=(4.0, 4.0), memory=16384, timeout=4 * 3600, volumes={"/bench": volume})


def _setup() -> None:
    os.makedirs(WORK, exist_ok=True)
    with tarfile.open("/bench/code_gpu.tar.gz") as archive:
        archive.extractall(WORK)
    for sub in ("models", "data", "output"):
        shutil.copytree(f"/bench/payload/{sub}", f"{WORK}/{sub}", dirs_exist_ok=True)


def _python(args: list) -> dict:
    started = time.time()
    proc = subprocess.run(
        ["python", "-u", "-m", *args], cwd=WORK, env=dict(os.environ, PYTHONPATH="product_pipeline/src"),
        capture_output=True, text=True,
    )
    result = {"exit": proc.returncode, "wall_s": round(time.time() - started, 1)}
    if proc.returncode:
        result["log_tail"] = (proc.stdout + proc.stderr)[-3000:]
    return result


def _keep(local: str, remote: str) -> None:
    shutil.copytree(f"{WORK}/{local}", f"/bench/{remote}", ignore=shutil.ignore_patterns("*.mp4"), dirs_exist_ok=True)
    volume.commit()


@app.function(**GPU)
def whole_run(tag: str) -> dict:
    _setup()
    result = _python(["product_pipeline.run_game", *GAME, "--output-dir", "output/whole"])
    _keep("output/whole", f"chunked/{tag}/whole")
    return {"step": "whole", **result}


@app.function(**GPU, max_containers=8)
def chunk_run(index: int, chunks: int, tag: str) -> dict:
    _setup()
    out = f"output/chunks/chunk_{index}"
    result = _python(
        ["product_pipeline.match_chunks", "chunk", "--chunk-index", str(index), "--chunks", str(chunks), *GAME,
         "--output-dir", out]
    )
    _keep(out, f"chunked/{tag}/chunks/chunk_{index}")
    return {"step": f"chunk_{index}", **result}


@app.function(**GPU)
def merge_and_finish(tag: str) -> dict:
    _setup()
    volume.reload()
    shutil.copytree(f"/bench/chunked/{tag}/chunks", f"{WORK}/output/chunks", dirs_exist_ok=True)
    merge = _python(["product_pipeline.match_chunks", "merge", "--chunks-dir", "output/chunks", "--output-dir", "output/bundle"])
    game = _python(
        ["product_pipeline.run_game", *FINISH, "--reuse-detections-from", "output/bundle", "--output-dir", "output/game"]
    )
    _keep("output/bundle", f"chunked/{tag}/bundle")
    _keep("output/game", f"chunked/{tag}/game")
    return {"step": "merge+finish", "merge": merge, "game": game}


@app.local_entrypoint()
def main(chunks: int = 4, whole: bool = True, tag: str = ""):
    tag = tag or f"{chunks}chunks"
    started = time.time()
    whole_call = whole_run.spawn(tag) if whole else None
    for row in chunk_run.map(range(chunks), kwargs={"chunks": chunks, "tag": tag}):
        print(json.dumps(row), flush=True)
    print(json.dumps({"chunks_done_s": round(time.time() - started, 1)}), flush=True)
    print(json.dumps(merge_and_finish.remote(tag)), flush=True)
    print(json.dumps({"chunked_total_s": round(time.time() - started, 1)}), flush=True)
    if whole_call is not None:
        print(json.dumps(whole_call.get()), flush=True)
        print(json.dumps({"whole_total_s": round(time.time() - started, 1)}), flush=True)
