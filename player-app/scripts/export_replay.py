"""Export the footage layer for the player app's Living Replay.

Reads the run's global tracks timeline (per-camera boxes carrying global ids) and the
two input clips, and writes next to the match bundle:

* ``replay/left.mp4``, ``replay/right.mp4`` -- the clips re-encoded for the web:
  1280 px wide, H.264, a keyframe every half second so scrubbing stays quick, no audio.
* ``replay.json`` -- where each claimable player is in each camera, at the bundle's
  10 Hz, in source pixels (1920 x 1080). ``-1`` marks a sample with no box.

Video time equals match time: the run's aligned frames are the clips' own frames (both
cameras start at frame 0, 30 fps), which the script checks before writing anything.

The footage shows real (youth) players, so like the rest of ``public/data`` it stays out
of git. Run from the repository root (or ``npm run export:replay`` in player-app):

    .vision/bin/python player-app/scripts/export_replay.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "skillytics_player_app_replay/0.1.0"
SOURCE_FPS = 30
SAMPLE_STEP = 3  # 30 fps -> 10 Hz, matching the match bundle
FRAME = (1920, 1080)
CAMERAS = ("left", "right")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def player_boxes(timeline: dict[str, Any], keys: dict[int, str], n_samples: int) -> dict[str, dict[str, list[int]]]:
    """key -> camera -> flat [x0, y0, x1, y1] per sample, -1 where the camera has no box."""
    out = {key: {camera: [-1] * (4 * n_samples) for camera in CAMERAS} for key in keys.values()}
    best: dict[tuple[str, str, int], float] = {}
    for frame in timeline["frames"]:
        aligned = int(frame["aligned_frame_index"])
        if aligned % SAMPLE_STEP:
            continue
        sample = aligned // SAMPLE_STEP
        if sample >= n_samples:
            continue
        for track in frame["tracks"]:
            gid = track.get("global_player_id")
            camera = track.get("camera_id")
            if gid is None or int(gid) not in keys or camera not in CAMERAS:
                continue
            if int(track["frame_index"]) != aligned:
                raise SystemExit(f"{camera} frame {track['frame_index']} is not aligned frame {aligned}: video time would drift")
            key = keys[int(gid)]
            score = float(track.get("score") or 0.0)
            slot = (key, camera, sample)
            if best.get(slot, -1.0) >= score:
                continue  # a duplicate box for the same player: keep the more confident one
            best[slot] = score
            x0, y0, x1, y1 = (int(round(v)) for v in track["bbox_xyxy"])
            out[key][camera][4 * sample : 4 * sample + 4] = [x0, y0, x1, y1]
    return out


def encode(source: Path, target: Path, width: int, crf: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
        "-vf", f"scale={width}:-2", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-g", str(SOURCE_FPS // 2), "-keyint_min", str(SOURCE_FPS // 2), "-sc_threshold", "0",
        "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", str(target),
    ]
    subprocess.run(command, check=True)


def duration_s(path: Path) -> float:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        check=True, capture_output=True, text=True,
    )
    return float(probe.stdout.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", type=Path, default=REPO_ROOT / "output/game4_prokick_90s_production_v3")
    parser.add_argument("--left-video", type=Path, default=REPO_ROOT / "data/test_clips/game4_cam0_53s_to_223s.mp4")
    parser.add_argument("--right-video", type=Path, default=REPO_ROOT / "data/test_clips/game4_cam1_53s_to_223s.mp4")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "player-app/public/data/game4")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--crf", type=int, default=26)
    parser.add_argument("--skip-video", action="store_true", help="only rewrite replay.json")
    args = parser.parse_args(argv)
    for name in ("run_dir", "left_video", "right_video", "out"):
        setattr(args, name, getattr(args, name).resolve())

    if not args.skip_video and shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is needed to encode the replay clips")
    bundle = read_json(args.out / "match.json")
    hz = float(bundle["match"]["sample_hz"])
    if round(SOURCE_FPS / SAMPLE_STEP) != round(hz):
        raise SystemExit(f"bundle is sampled at {hz} Hz, expected {SOURCE_FPS / SAMPLE_STEP}")
    n_samples = int(round(float(bundle["match"]["duration_s"]) * hz))
    keys = {int(p["key"][1:]): p["key"] for p in bundle["players"]}

    print("reading the tracks timeline ...", flush=True)
    timeline = read_json(args.run_dir / "global_tracks_timeline.json")
    boxes = player_boxes(timeline, keys, n_samples)

    videos = {"left": args.left_video, "right": args.right_video}
    if not args.skip_video:
        for camera, source in videos.items():
            target = args.out / "replay" / f"{camera}.mp4"
            print(f"encoding {source.name} -> {target.relative_to(REPO_ROOT)} ...", flush=True)
            encode(source, target, args.width, args.crf)
            seconds = duration_s(target)
            if abs(seconds - n_samples / hz) > 0.5:
                raise SystemExit(f"{target.name} is {seconds:.1f} s, the match sample is {n_samples / hz:.1f} s")

    replay = {
        "schema": SCHEMA,
        "hz": hz,
        "frame": list(FRAME),
        "cameras": {camera: {"src": f"replay/{camera}.mp4", "label": f"{camera.capitalize()} camera"} for camera in CAMERAS},
        "players": boxes,
    }
    (args.out / "replay.json").write_text(json.dumps(replay, separators=(",", ":")), encoding="utf-8")
    seen = {key: {camera: sum(1 for i in range(n_samples) if boxes[key][camera][4 * i] >= 0) for camera in CAMERAS} for key in boxes}
    print("samples with a box per camera:", seen)
    print(f"wrote {(args.out / 'replay.json').relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
