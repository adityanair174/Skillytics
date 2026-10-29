"""Cut two recorded MP4s into a Pi-style match spool (60-s segments + sidecars), as if the rig had
recorded them, so the real uplink can send them to S3 and the cloud can process them live.

The H.264 stream is taken out of the MP4 unchanged (no re-encode) and split into access units; each
frame gets a 30-fps timestamp on one shared clock, with the right camera starting `--right-delay-frames`
later (QF-1 measured -1 frame: CAMERA_DRIFT_2026_10.md).

    python deploy/aws/pilot/make_spool.py LEFT.mp4 RIGHT.mp4 --spool DIR --ground prokick-qf --match-id ID
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

GROUND_DIR = Path(__file__).resolve().parents[2] / "ground"
sys.path.insert(0, str(GROUND_DIR))
from skillytics_ground import spool  # noqa: E402
from skillytics_ground.segments import SegmentWriter  # noqa: E402


def access_units(stream: bytes):
    """(bytes, keyframe) per frame of an Annex-B stream, as tests/test_live_slices.py splits it."""
    starts = [m.start() for m in re.finditer(b"\x00\x00\x01", stream)]
    begins = [s - 1 if s and stream[s - 1] == 0 else s for s in starts]
    pending, key = b"", False
    for i, start in enumerate(starts):
        nal = stream[begins[i] : begins[i + 1] if i + 1 < len(begins) else len(stream)]
        nal_type = stream[start + 3] & 0x1F
        pending += nal
        key = key or nal_type == 5
        if nal_type in (1, 5):
            yield pending, key
            pending, key = b"", False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--spool", type=Path, required=True)
    parser.add_argument("--ground", required=True)
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--right-delay-frames", type=int, default=1)
    args = parser.parse_args()

    cameras = {"cam0": {"target_fps": args.fps}, "cam1": {"target_fps": args.fps}}
    match = spool.start_match(args.spool, args.ground, cameras, session_type="match", match_id=args.match_id)
    origin = 5_000_000
    for camera, video, delay in (("cam0", args.left, 0), ("cam1", args.right, args.right_delay_frames)):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "stream.h264"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(video),
                    "-c",
                    "copy",
                    "-bsf:v",
                    "h264_mp4toannexb",
                    "-f",
                    "h264",
                    str(raw),
                ],
                check=True,
            )
            stream = raw.read_bytes()
        writer = SegmentWriter(match.camera_dir(camera), camera, 60.0, origin_us=origin + round(delay * 1e6 / args.fps))
        frames = 0
        for frames, (data, key) in enumerate(access_units(stream), start=1):
            writer.write(data, key, round((frames - 1) * 1e6 / args.fps))
        writer.close()
        print(f"{camera}: {frames} frames -> {len(spool.ready_segments(match, camera))} segments")
    spool.finish_match(match)
    print(f"spool match {match.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
