"""One live slice at 12 MP on a T4 with 4 CPUs (LIVE_12MP_COSTING_2026_10_17.md, "Measured on a T4").

One container per footage set, each a T4 hard-capped to 4 CPUs like an AWS g4dn.xlarge (cpu=(4, 4):
a plain cpu=4.0 only reserves 4). A container copies the set's raw H.264 from the volume, joins its
segments and remuxes them as a slice job does (ground_ingest.tag_mp4), then runs slice_probe.py's
steps one after the other, each in its own process, on the same machine. Results (each step's probe
JSON and the slice's JSON outputs) land in /live_12mp/<tag>/<set>/ on the `skillytics-bench` volume.

- `june`: the Pi's June 12-MP test (4608 x 2592 at 9.96 fps; one player drilling with a ball),
  frames 1200-6599 of cam0/cam1 uploaded as 600-frame segments, as the Pi uploads 60-s ones, slice
  2160-6600: as recorded, then read down to 1080p.
- `qf1`: QF-1 (1080p at 30 fps), frames 7920-13319, slice 8880-13320 (its chunk 2 of 10): an
  upscale of it to 4608 x 2592 encoded like the Pi's stream (constrained baseline, level 6.0,
  1 Mbit a frame, a keyframe every 30), then the 1080p original. `prepare_qf1` (CPUs only) cuts and
  encodes both from /qf1_videos on the volume.

Inputs on the volume: the code tarball (`--code`), /payload/models and /live_12mp_inputs/<set>/.

  modal run --detach scripts/experiments/2026-10-live-12mp-costing/t4_slice.py --sets qf1
  modal run --detach scripts/experiments/2026-10-live-12mp-costing/t4_slice.py --sets june
"""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

app = modal.App("skillytics-live-12mp-slice")
volume = modal.Volume.from_name("skillytics-bench", create_if_missing=True)
image = (  # deploy/gpu/cloud_tests/slice_runtime.py's image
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
PROBE = "scripts/experiments/2026-10-live-12mp-costing/slice_probe.py"
SETS = {
    "june": {
        "first_frame": 1200,
        "start": 2160,
        "end": 6600,
        "files": {"12mp": {"left": ("cam0_f1200", 9.961), "right": ("cam1_f1200", 9.959)}},
        "steps": [
            ("decode_12mp", "decode", "12mp", []),
            ("decode_12mp_read_as_1080p", "decode", "12mp", ["--downscale", "1920x1080"]),
            ("slice_12mp", "slice", "12mp", ["--footage"]),
            ("slice_12mp_read_as_1080p", "slice", "12mp", ["--downscale", "1920x1080"]),
        ],
    },
    "qf1": {
        "first_frame": 7920,
        "start": 8880,
        "end": 13320,
        "files": {
            "12mp": {"left": ("cam0_f7920_12mp", 30.0), "right": ("cam1_f7920_12mp", 30.0)},
            "1080p": {"left": ("cam0_f7920_1080p", 30.0), "right": ("cam1_f7920_1080p", 30.0)},
        },
        "steps": [
            ("decode_12mp", "decode", "12mp", []),
            ("decode_1080p", "decode", "1080p", []),
            ("slice_12mp", "slice", "12mp", ["--footage"]),
            ("slice_1080p", "slice", "1080p", ["--footage"]),
        ],
    },
}


QF1_KEYFRAME_PTS = 263.99736  # frame 7920 of both QF-1 files, a keyframe
UPSCALE = [
    "-vf", "scale=4608:2592:flags=bicubic", "-c:v", "libx264", "-preset", "veryfast", "-profile:v", "baseline",
    "-level:v", "6.0", "-b:v", "30M", "-maxrate", "30M", "-bufsize", "30M",
    "-x264-params", "keyint=30:min-keyint=30:scenecut=0", "-pix_fmt", "yuv420p", "-f", "h264",
]  # fmt: skip


def _ffmpeg(*args: str) -> str:
    proc = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args], capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1500:])
    return proc.stdout.strip()


def _packets(path: str) -> str:
    return subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-show_entries", "stream=nb_read_packets,width,height,profile,level",
         "-of", "csv=p=0", path],
        capture_output=True, text=True,
    ).stdout.strip()  # fmt: skip


@app.function(image=image, cpu=8.0, memory=8192, timeout=2 * 3600, volumes={"/bench": volume})
def prepare_qf1() -> list:
    """QF-1 frames 7920-13319 of both cameras, as cut (1080p) and upscaled to 12 MP, into /live_12mp_inputs/qf1."""
    out = "/bench/live_12mp_inputs/qf1"
    os.makedirs(out, exist_ok=True)

    def one(cam: str) -> dict:
        names = (f"{cam}_f7920_1080p.h264", f"{cam}_f7920_12mp.h264")
        if all(os.path.exists(f"{out}/{n}") for n in names):
            return {"camera": cam, "skipped": "already on the volume"}
        src = f"/bench/qf1_videos/{cam}_2025-07-05_16-52-17.mp4"
        cut, big = (f"/root/{n}" for n in names)
        t0 = time.time()
        _ffmpeg("-ss", str(QF1_KEYFRAME_PTS), "-i", src, "-frames:v", "5400", "-c", "copy",
                "-bsf:v", "h264_mp4toannexb", "-f", "h264", cut)  # fmt: skip
        first = _ffmpeg("-i", cut, "-frames:v", "1", "-f", "md5", "-")
        want = _ffmpeg(
            "-i", src, "-vf", "select=eq(n\\,7920)", "-frames:v", "1", "-fps_mode", "passthrough", "-f", "md5", "-"
        )
        if first != want:
            raise RuntimeError(f"{cam}: the cut does not start at frame 7920 ({first} vs {want})")
        t1 = time.time()
        _ffmpeg("-filter_threads", "4", "-r", "30", "-i", cut, *UPSCALE, big)
        row = {"camera": cam, "first_frame_is_7920": first == want, "cut_s": round(t1 - t0, 1),
               "upscale_s": round(time.time() - t1, 1), "cut": _packets(cut), "12mp": _packets(big)}  # fmt: skip
        for path in (cut, big):
            shutil.copyfile(path, f"{out}/{os.path.basename(path)}")
        return row

    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(one, ("cam0", "cam1")))
    volume.commit()
    return rows


@app.function(image=image, gpu="T4", cpu=(4.0, 4.0), memory=16384, timeout=3 * 3600, volumes={"/bench": volume})
def run_set(name: str, code: str, tag: str) -> list:
    spec = SETS[name]
    os.makedirs(WORK, exist_ok=True)
    with tarfile.open(f"/bench{code}") as archive:
        archive.extractall(WORK)
    shutil.copytree("/bench/payload/models", f"{WORK}/models", dirs_exist_ok=True)
    sys.path.insert(0, f"{WORK}/product_pipeline/src")
    from product_pipeline.ground_ingest import tag_mp4

    done = f"/bench/live_12mp/{tag}/{name}"
    os.makedirs(done, exist_ok=True)
    # A preempted container restarts the function with the same input: keep what a step already put
    # on the volume instead of running it again.
    kept = json.load(open(f"{done}/results.json")) if os.path.exists(f"{done}/results.json") else []
    rows = []
    videos = {}
    for variant, files in spec["files"].items():
        for side, (stem, fps) in files.items():
            t0 = time.time()
            raw = f"/root/video/{stem}.h264"
            os.makedirs("/root/video", exist_ok=True)
            segments = sorted(Path(f"/bench/live_12mp_inputs/{name}").glob(f"{stem}*.h264"))
            with open(raw, "wb") as joined:  # ground_ingest.join_segments: segments appended in order
                for segment in segments:
                    with open(segment, "rb") as part:
                        shutil.copyfileobj(part, joined, 8 * 1024 * 1024)
            copied = time.time() - t0
            mp4 = f"/root/video/{stem}.mp4"
            tag_mp4(Path(raw), Path(mp4), fps)
            os.unlink(raw)
            videos.setdefault(variant, {})[side] = mp4
            rows.append(
                {
                    "step": f"fetch_{variant}_{side}",
                    "segments": len(segments),
                    "copy_s": round(copied, 1),
                    "remux_s": round(time.time() - t0 - copied, 1),
                    "bytes": os.path.getsize(mp4),
                }
            )
    print(json.dumps(rows), flush=True)

    for step, mode, variant, extra in spec["steps"]:
        if os.path.exists(f"{done}/{step}/probe_{mode}.json"):
            print(json.dumps({"step": step, "skipped": "already on the volume"}), flush=True)
            continue
        out = f"/root/out/{step}"
        argv = [
            sys.executable,
            "-u",
            PROBE,
            mode,
            "--left",
            videos[variant]["left"],
            "--right",
            videos[variant]["right"],
            "--first-frame",
            str(spec["first_frame"]),
            "--start",
            str(spec["start"]),
            "--end",
            str(spec["end"]),
            "--out",
            out,
            *extra,
        ]
        started = time.time()
        proc = subprocess.run(
            argv, cwd=WORK, env=dict(os.environ, PYTHONPATH="product_pipeline/src"), capture_output=True, text=True
        )
        row = {"step": step, "exit": proc.returncode, "wall_s": round(time.time() - started, 1)}
        result = f"{out}/probe_{mode}.json"
        if os.path.exists(result):
            row["probe"] = json.load(open(result))
        if proc.returncode:
            row["log_tail"] = (proc.stdout + proc.stderr)[-3000:]
        os.makedirs(out, exist_ok=True)
        open(f"{out}/log.txt", "w").write(proc.stdout + proc.stderr)
        shutil.copytree(
            out,
            f"{done}/{step}",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("*.mp4", "identity_*"),
        )
        names = {r["step"] for r in rows + [row]}
        json.dump(
            [r for r in kept if r["step"] not in names] + rows + [row], open(f"{done}/results.json", "w"), indent=1
        )
        volume.commit()
        print(json.dumps({k: v for k, v in row.items() if k != "probe"}), flush=True)
        rows.append(row)
    return rows


@app.function(image=image, cpu=0.25, memory=1024, timeout=5 * 3600, volumes={"/bench": volume})
def run_sets(sets: list, code: str, tag: str) -> dict:
    """Runs in the cloud, so a dropped laptop connection (`modal run --detach`) stops nothing."""
    results = {"prepare_qf1": prepare_qf1.remote()} if "qf1" in sets else {}
    print(json.dumps(results), flush=True)
    calls = {name: run_set.spawn(name, code, tag) for name in sets}
    results.update({name: call.get() for name, call in calls.items()})
    return results


@app.local_entrypoint()
def main(sets: str = "june,qf1", code: str = "/code_live12mp.tar.gz", tag: str = "run1"):
    results = run_sets.remote(sets.split(","), code, tag)
    print(json.dumps(results.pop("prepare_qf1", None)), flush=True)
    for name, rows in results.items():
        for row in rows:
            probe = row.get("probe") or {}
            brief = {
                k: probe.get(k)
                for k in (
                    "total_wall_s",
                    "slice_wall_s",
                    "cuda_peak_memory_gb",
                    "ms_per_frame_pair_wall",
                    "ms_per_frame_per_camera",
                )
                if k in probe
            }
            stages = {
                s: {
                    k: v
                    for k, v in d.items()
                    if k in ("wall_s", "ms_per_frame_pair", "cpu_cores_busy", "gpu_busy_pct", "cuda_peak_allocated_gb")
                }
                for s, d in (probe.get("stages") or {}).items()
            }
            print(
                name,
                json.dumps({k: v for k, v in row.items() if k != "probe"}),
                json.dumps(brief),
                json.dumps(stages),
                flush=True,
            )
