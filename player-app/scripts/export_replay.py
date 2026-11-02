"""Export the footage layer for the player app's Living Replay, on this machine.

Reads the run's global tracks timeline (per-camera boxes carrying global ids) and the
two input clips, and writes next to the match bundle:

* ``replay/left.mp4``, ``replay/right.mp4`` -- the clips re-encoded for the web:
  1280 px wide, H.264, a keyframe every half second so scrubbing stays quick, no audio.
* ``replay.json`` -- where each claimable player is in each camera, at the bundle's
  10 Hz, in source pixels. ``-1`` marks a sample with no box
  (``product_pipeline.app_bundle.replay_doc``, which the cloud finish uses too; there the
  live slices encode the footage while the match is played).

Video time equals match time: the run's aligned frames are the clips' own frames (both
cameras start at frame 0, 30 fps), which ``replay_doc`` checks before anything is written.

The footage shows real (youth) players, so like the rest of ``public/data`` it stays out
of git. Run from the repository root (or ``npm run export:replay`` in player-app):

    .vision/bin/python player-app/scripts/export_replay.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "product_pipeline" / "src"))

from product_pipeline.app_bundle import replay_doc, video_size, write_replay_doc  # noqa: E402

SOURCE_FPS = 30


def encode(source: Path, target: Path, width: int, crf: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
        "-vf", f"scale={width}:-2", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-g", str(SOURCE_FPS // 2), "-keyint_min", str(SOURCE_FPS // 2), "-sc_threshold", "0",
        "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", str(target),
    ]  # fmt: skip
    subprocess.run(command, check=True)


def duration_s(path: Path) -> float:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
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
    bundle = json.loads((args.out / "match.json").read_text(encoding="utf-8"))
    hz = float(bundle["match"]["sample_hz"])
    n_samples = int(round(float(bundle["match"]["duration_s"]) * hz))

    print("reading the tracks timeline ...", flush=True)
    replay = replay_doc(args.run_dir, bundle, video_size(args.left_video), fps=SOURCE_FPS)

    videos = {"left": args.left_video, "right": args.right_video}
    if not args.skip_video:
        for camera, source in videos.items():
            target = args.out / "replay" / f"{camera}.mp4"
            print(f"encoding {source.name} -> {target} ...", flush=True)
            encode(source, target, args.width, args.crf)
            seconds = duration_s(target)
            if abs(seconds - n_samples / hz) > 0.5:
                raise SystemExit(f"{target.name} is {seconds:.1f} s, the match sample is {n_samples / hz:.1f} s")

    path = write_replay_doc(args.out, replay)
    boxes = replay["players"]
    seen = {key: {camera: sum(1 for i in range(n_samples) if boxes[key][camera][4 * i] >= 0) for camera in boxes[key]} for key in boxes}
    print("samples with a box per camera:", seen)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
