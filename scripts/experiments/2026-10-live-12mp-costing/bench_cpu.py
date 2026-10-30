"""CPU-side costs that grow with the frame: the Pi's 12 MP (4608x2592) against 1080p, as the GPU path does them.

LIVE_12MP_COSTING_2026_10_17.md uses these as ratios (12 MP over 1080p) on top of the T4 runs at
1080p. Measured on this machine:

- decode: cv2.VideoCapture.read() as the pipeline reads (default FFmpeg threads, and 1 thread):
  wall and process CPU per frame; and the main thread's share of a read when the decoder threads
  have time to run ahead between reads, as they do while the tracker works (the T4 profile
  sampled this: about 2.5 ms per 1080p frame, GPU_COMPUTE_PROFILE_2026_10_13.md);
- ball tile preparation for one broad search of each kind: crop and cv2.resize INTER_CUBIC with
  the tile grids of BallTrackManagerV2._build_tiles_for_roi under the production config (global
  4x8 x2.0 over the base ROI, full-frame and static-spot survey 4x4 x1.7) and the local search's
  270x210 x2.6, plus a contiguous copy of each upscaled tile (a stand-in for the CPU side of an
  upload from pageable memory);
- whole-frame colour conversions: BGR2RGB (the player detector, every frame) and BGR2GRAY (the ball
  tracker, every frame and again for every candidate it scores for motion);
- ways to bring a 12-MP frame down to 1080p, for a tracker that would run at 1080p;
- the app's footage (gpu/app_replay.encode_piece's ffmpeg command), with and without the encode.

    .vision/bin/python scripts/experiments/2026-10-live-12mp-costing/bench_cpu.py \\
        <12mp.mp4> <start> <1080p.mp4> <start> <out.json>
"""

import json
import resource
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np


def cpu_s():
    u = resource.getrusage(resource.RUSAGE_SELF)
    return u.ru_utime + u.ru_stime


def children_cpu_s():
    u = resource.getrusage(resource.RUSAGE_CHILDREN)
    return u.ru_utime + u.ru_stime


def decode(path, start, frames, threads=None):
    params = [] if threads is None else [cv2.CAP_PROP_N_THREADS, int(threads)]
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, params)
    assert cap.isOpened(), path
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, frame = cap.read()  # the first frame after the seek is not timed
    assert ok
    w0, c0 = time.perf_counter(), cpu_s()
    n = 0
    for _ in range(frames):
        ok, _f = cap.read()
        if not ok:
            break
        n += 1
    wall, cpu = time.perf_counter() - w0, cpu_s() - c0
    cap.release()
    return frame, {
        "frames": n,
        "wall_ms_per_frame": round(1000 * wall / n, 2),
        "cpu_ms_per_frame": round(1000 * cpu / n, 2),
    }


def read_with_gaps(path, start, frames, gap_ms):
    """Main-thread time of read() when the tracker's own work (a busy wait here) separates reads."""
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    cap.read()
    spent = 0.0
    for _ in range(frames):
        until = time.perf_counter() + gap_ms / 1000
        while time.perf_counter() < until:
            pass
        t0 = time.perf_counter()
        ok, _f = cap.read()
        spent += time.perf_counter() - t0
        assert ok
    cap.release()
    return round(1000 * spent / frames, 2)


def grid(roi, rows, cols, ox=0.24, oy=0.22):
    x0, y0, x1, y1 = roi
    tw = (x1 - x0) / (cols - (cols - 1) * ox)
    th = (y1 - y0) / (rows - (rows - 1) * oy)
    out = []
    for r in range(rows):
        for c in range(cols):
            tx1, ty1 = x0 + c * tw * (1 - ox), y0 + r * th * (1 - oy)
            tx2, ty2 = min(x1, tx1 + tw), min(y1, ty1 + th)
            out.append((int(max(x0, tx2 - tw)), int(max(y0, ty2 - th)), int(tx2), int(ty2)))
    return out


def timed(fn, reps):
    fn()
    w0, c0 = time.perf_counter(), cpu_s()
    for _ in range(reps):
        fn()
    return round(1000 * (time.perf_counter() - w0) / reps, 2), round(1000 * (cpu_s() - c0) / reps, 2)


def frame_costs(frame, reps):
    h, w = frame.shape[:2]
    out = {"size": [w, h]}
    searches = {
        "global_4x8_x2.0": (grid((0.10 * w, 0.0, 0.98 * w, 0.72 * h), 4, 8), 2.0),
        "full_frame_4x4_x1.7": (grid((0.0, 0.0, float(w), float(h)), 4, 4), 1.7),
        "local_270x210_x2.6": ([(w // 2 - 135, h // 2 - 105, w // 2 + 135, h // 2 + 105)], 2.6),
    }
    for name, (tiles, upscale) in searches.items():

        def prep(tiles=tiles, upscale=upscale):
            for x1, y1, x2, y2 in tiles:
                up = cv2.resize(frame[y1:y2, x1:x2], None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
                np.ascontiguousarray(up).copy()

        x1, y1, x2, y2 = tiles[0]
        shape = cv2.resize(frame[y1:y2, x1:x2], None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC).shape
        row = {"tiles": len(tiles), "upscaled_tile_wh": [shape[1], shape[0]]}
        for threads in (1, -1):
            cv2.setNumThreads(threads)
            wall, cpu = timed(prep, reps)
            row[f"{'1_thread' if threads == 1 else 'default_threads'}_wall_ms"] = wall
            row[f"{'1_thread' if threads == 1 else 'default_threads'}_cpu_ms"] = cpu
        out[name] = row
    ops = {
        "bgr2rgb": lambda: cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        "bgr2gray": lambda: cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
    }
    if w > 1920:
        ops.update(
            {
                "to_1080p_inter_area": lambda: cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA),
                "to_2304x1296_inter_area_half": lambda: cv2.resize(
                    frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA
                ),
                "to_1080p_half_area_then_linear": lambda: cv2.resize(
                    cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA),
                    (1920, 1080),
                    interpolation=cv2.INTER_LINEAR,
                ),
            }
        )
    cv2.setNumThreads(1)
    for name, fn in ops.items():
        out[f"{name}_1_thread_cpu_ms"] = timed(fn, reps * 2)[1]
    cv2.setNumThreads(-1)
    return out


def footage(path, frames):
    """encode_piece's ffmpeg command over the first `frames` frames, and the same without the encode."""
    vf = f"trim=start_frame=0:end_frame={frames},setpts=PTS-STARTPTS,scale=1280:-2"
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        encode = ["-c:v", "libx264", "-preset", "medium", "-crf", "26", "-g", "15", "-keyint_min", "15"]
        encode += ["-sc_threshold", "0", "-pix_fmt", "yuv420p", "-an", "-fps_mode", "passthrough", f"{tmp}/piece.mp4"]
        for name, tail in (("decode_scale_encode", encode), ("decode_scale_only", ["-f", "null", "-"])):
            c0, w0 = children_cpu_s(), time.perf_counter()
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(path), "-vf", vf] + tail
            subprocess.run(cmd, check=True)
            out[f"{name}_cpu_ms_per_frame"] = round(1000 * (children_cpu_s() - c0) / frames, 2)
            out[f"{name}_wall_ms_per_frame"] = round(1000 * (time.perf_counter() - w0) / frames, 2)
    return out


def main():
    v12, s12, v1080, s1080, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
    result = {"opencv": cv2.__version__, "default_threads": cv2.getNumThreads()}
    for label, path, start, frames, gap_ms in (("12mp", v12, s12, 150, 150), ("1080p", v1080, s1080, 450, 100)):
        frame, d_default = decode(path, start, frames)
        _, d_single = decode(path, start, frames, threads=1)
        result[label] = {
            "video": path,
            "decode_default_threads": d_default,
            "decode_1_thread": d_single,
            "read_main_thread_ms_with_gaps": read_with_gaps(path, start, frames // 2, gap_ms),
            **frame_costs(frame, reps=6 if label == "12mp" else 20),
            "app_footage": footage(path, 300 if label == "12mp" else 900),
        }
        print(label, json.dumps(result[label]), flush=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
