"""Record the dusk bridge that ties a floodlit reference frame to the ground's daylight calibration.

A daylight reference frame cannot check a floodlit game, and the two cannot be matched to each
other directly (product_pipeline/calibration_night_reference.py has the evidence). The bridge is a
short clip every few minutes from daylight until the floodlights are fully on, with nobody touching
the cameras. Each clip is a fresh recording, so exposure re-sets each time: one long recording would
keep its daylight exposure and go dark. Every clip uses the floodlights shutter cap (10 ms): in
daylight the cameras pick a shorter exposure on their own, and under the lights it is flicker-safe.

Clips go to a TEST spool that the uplink does not watch, so nothing is uploaded, processed or
published. Copy the folder to the Mac afterwards and run calibration_night_reference on it.

On the Pi, with the phone page's service stopped so nobody starts a match meanwhile:
    sudo systemctl stop skillytics-recorder
    cd ~/skillytics-ground && venv/bin/python -m skillytics_ground.bridge --ground prokick \\
        --spool ~/skillytics/bridge-spool
    sudo systemctl start skillytics-recorder

Start ~30 minutes before sunset. The default is 18 clips, one every 5 minutes (90 minutes); stop
early with Ctrl-C once the floodlights have been fully on, with the sky dark, for two clips.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

UPLOAD_SPOOLS = ("~/skillytics/spool", "/home/pi/skillytics/spool")


def refuse_upload_spool(spool: Path, env: Mapping[str, str]) -> None:
    """The bridge must never land where the uplink looks: it would go to the cloud as a match."""
    watched = [env["SKILLYTICS_SPOOL"]] if env.get("SKILLYTICS_SPOOL") else []
    for candidate in [*watched, *UPLOAD_SPOOLS]:
        if Path(candidate).expanduser().resolve() == Path(spool).expanduser().resolve():
            raise SystemExit(
                f"{spool} is the spool the uplink sends to the cloud. Use a test spool, e.g. ~/skillytics/bridge-spool."
            )


def record_bridge(
    recorder: Any,
    *,
    clips: int,
    every_s: float,
    clip_s: float,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    out: Callable[[str], None] = print,
) -> List[Dict[str, Any]]:
    """Start a clip every ``every_s`` seconds, ``clip_s`` long. Ctrl-C stops cleanly between or during clips."""
    done: List[Dict[str, Any]] = []
    start = clock()
    try:
        for index in range(clips):
            wait = start + index * every_s - clock()
            if wait > 0:
                sleep(wait)
            info = recorder.start(floodlights=True)
            sleep(clip_s)
            recorder.stop()
            dark = " -- gain at its ceiling (dark)" if info.get("dark") else ""
            out(
                f"clip {index + 1}/{clips}: {info.get('match_id')} exposure {info.get('exposure_us')} us, "
                f"gain {info.get('gain')}{dark}"
            )
            done.append(info)
    except KeyboardInterrupt:
        if getattr(recorder, "recording", False):
            recorder.stop()
        out(f"stopped after {len(done)} clip(s)")
    return done


def main(argv: Optional[Sequence[str]] = None, env: Optional[Mapping[str, str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ground", required=True, help="ground id, e.g. prokick")
    parser.add_argument("--spool", type=Path, required=True, help="a TEST spool, never the uplink's")
    parser.add_argument("--clips", type=int, default=18)
    parser.add_argument("--every-min", type=float, default=5.0)
    parser.add_argument("--clip-s", type=float, default=25.0)
    args = parser.parse_args(argv)
    spool = args.spool.expanduser()
    refuse_upload_spool(spool, os.environ if env is None else env)
    spool.mkdir(parents=True, exist_ok=True)

    from .control import LogTail, PiRecorder  # imports record_match: the Pi only

    log = LogTail(sys.stdout)
    sys.stdout = log
    recorder = PiRecorder(args.ground, spool, log, session_type="practice")
    done = record_bridge(recorder, clips=args.clips, every_s=args.every_min * 60.0, clip_s=args.clip_s)
    print(f"{len(done)} clip(s) in {spool}. Copy the folder to the Mac for calibration_night_reference.")
    return 0 if done else 1


if __name__ == "__main__":
    raise SystemExit(main())
