"""A match split into chunks on several GPUs (and, for comparison, whole on one).

Every container is a T4 with 4 CPUs capped (an AWS g4dn.xlarge). The whole run and the chunk runs
start together; when the chunks are done, one more container stitches them (`match_chunks merge`)
and runs the whole-match stages on the stitched bundle (`run_game --reuse-detections-from`).
Outputs land in /chunked/<tag>/{whole,chunks,bundle,game} on the `skillytics-bench` volume.
Code: /code_gpu.tar.gz; inputs under /payload.

`--game practice` (default): the 4.9-min Pro Kick practice. `--game qf1`: the 24.4-min QF-1 match
(2025-07-05), videos read from /qf1_videos on the volume, the QF-era calibration and lenses under
/payload/output/qf_era_calibration; team detection is skipped (no team seeds).

  modal run --detach deploy/gpu/cloud_tests/chunked_match.py --chunks 4 [--no-whole --tag NAME]
  modal run --detach deploy/gpu/cloud_tests/chunked_match.py --game qf1 --chunks 10 --no-whole

Ball-only comparisons (BALL_WARMUP_SPOTS_2026_10.md): `--code` picks the code tarball on the volume,
`--chunk-args` passes options to every `match_chunks chunk` (e.g. "--ball-warm-up survey-global"),
`--players mock` swaps player detection for the mock detector and drops ReID, and `--no-finish` stops
after the merge.

  modal run --detach deploy/gpu/cloud_tests/chunked_match.py --game qf1 --chunks 10 --no-whole --no-finish \
    --players mock --code code_warmup_guard.tar.gz --chunk-args "--ball-warm-up survey-global" --tag NAME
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
COMMON = [
    "--field-spec", "product_pipeline/calibration/field_37_25x27_75.yaml",
    "--undistort-mode", "fisheye", "--fisheye-balance", "0.0",
    "--ball-weights", "models/ball-rfdetr-base-phase2i.pth",
    "--identity-mode", "reid", "--compute-profile", "gpu",
]
GAMES = {
    "practice": [
        "--left-video", "data/test_clips/prokick_practice_cam0_1710_end.mp4",
        "--right-video", "data/test_clips/prokick_practice_cam1_1710_end.mp4",
        "--calibration-points", "output/pose_check_practice_1710_end_v2/game_calibration.yaml",
        "--camera-intrinsics", "product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json",
        "--session-type", "practice", *COMMON,
    ],
    # QF-era files keep their labels (left = the cam0 file); the QF-era lens file carries the swap.
    "qf1": [
        "--left-video", "/bench/qf1_videos/cam0_2025-07-05_16-52-17.mp4",
        "--right-video", "/bench/qf1_videos/cam1_2025-07-05_16-52-17.mp4",
        "--calibration-points", "output/qf_era_calibration/calibration_qf_era_camera_model.yaml",
        "--camera-intrinsics", "output/qf_era_calibration/camera_intrinsics_qf_era.json",
        "--session-type", "match", "--skip-team-detection", *COMMON,
    ],
}


def game_args(game: str, players: str = "real") -> list:
    """The run_game inputs; with `players="mock"` the mock player detector and no ReID (ball-only runs)."""
    args = GAMES[game]
    if players == "real":
        return args
    if players != "mock":
        raise SystemExit("--players must be real or mock")
    i = args.index("--identity-mode")
    return [*args[:i], *args[i + 2:], "--detection-mode", "mock"]


def finish_args(game: list) -> list:
    """The finish step must not get --ball-weights: with it, run_game re-runs the ball tracker over the
    whole match instead of taking the bundle's stitched ball tracks."""
    return [arg for i, arg in enumerate(game) if arg != "--ball-weights" and (i == 0 or game[i - 1] != "--ball-weights")]


GPU = dict(image=image, gpu="T4", cpu=(4.0, 4.0), memory=16384, timeout=4 * 3600, volumes={"/bench": volume})


def _setup(code: str = "code_gpu.tar.gz") -> None:
    os.makedirs(WORK, exist_ok=True)
    with tarfile.open(f"/bench/{code}") as archive:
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
def whole_run(tag: str, game: str) -> dict:
    _setup()
    result = _python(["product_pipeline.run_game", *GAMES[game], "--output-dir", "output/whole"])
    _keep("output/whole", f"chunked/{tag}/whole")
    return {"step": "whole", **result}


@app.function(**GPU, max_containers=10)  # the starter plan runs at most 10 GPUs at a time
def chunk_run(
    index: int, chunks: int, tag: str, game: str, code: str = "code_gpu.tar.gz", chunk_args: str = "",
    players: str = "real",
) -> dict:
    _setup(code)
    out = f"output/chunks/chunk_{index}"
    result = _python(
        ["product_pipeline.gpu.match_chunks", "chunk", "--chunk-index", str(index), "--chunks", str(chunks),
         *chunk_args.split(), *game_args(game, players), "--output-dir", out]
    )
    _keep(out, f"chunked/{tag}/chunks/chunk_{index}")
    return {"step": f"chunk_{index}", **result}


@app.function(**GPU)
def merge_and_finish(tag: str, game: str, code: str = "code_gpu.tar.gz", finish: bool = True) -> dict:
    _setup(code)
    volume.reload()
    shutil.copytree(f"/bench/chunked/{tag}/chunks", f"{WORK}/output/chunks", dirs_exist_ok=True)
    merge = _python(["product_pipeline.gpu.match_chunks", "merge", "--chunks-dir", "output/chunks", "--output-dir", "output/bundle"])
    if not finish:
        _keep("output/bundle", f"chunked/{tag}/bundle")
        return {"step": "merge", "merge": merge}
    game = _python(
        ["product_pipeline.run_game", *finish_args(GAMES[game]), "--reuse-detections-from", "output/bundle",
         "--output-dir", "output/game"]
    )
    _keep("output/bundle", f"chunked/{tag}/bundle")
    _keep("output/game", f"chunked/{tag}/game")
    return {"step": "merge+finish", "merge": merge, "game": game}


@app.local_entrypoint()
def main(
    chunks: int = 4, whole: bool = True, tag: str = "", game: str = "practice", code: str = "code_gpu.tar.gz",
    chunk_args: str = "", players: str = "real", finish: bool = True,
):
    if game not in GAMES:
        raise SystemExit(f"--game must be one of {sorted(GAMES)}")
    game_args(game, players)  # checks --players before any GPU starts
    tag = tag or (f"{chunks}chunks" if game == "practice" else f"{game}_{chunks}chunks")
    started = time.time()
    whole_call = whole_run.spawn(tag, game) if whole else None
    kwargs = {"chunks": chunks, "tag": tag, "game": game, "code": code, "chunk_args": chunk_args, "players": players}
    for row in chunk_run.map(range(chunks), kwargs=kwargs):
        print(json.dumps(row), flush=True)
    print(json.dumps({"chunks_done_s": round(time.time() - started, 1)}), flush=True)
    print(json.dumps(merge_and_finish.remote(tag, game, code, finish)), flush=True)
    print(json.dumps({"chunked_total_s": round(time.time() - started, 1)}), flush=True)
    if whole_call is not None:
        print(json.dumps(whole_call.get()), flush=True)
        print(json.dumps({"whole_total_s": round(time.time() - started, 1)}), flush=True)
