"""Two ball_sweep_budget track runs of the same stretch, one camera, frame by frame (the confirm-guard checks).

Usage: compare_slices.py <run_a> <run_b> <camera> [--from F] [--junk X,Y ...] [--radius 10]

From --from (default: the stretch start in run_a's manifest) to the end, it counts the frames showing the ball in
each run, those showing it in the same place (within 2 px) or elsewhere, those showing it in one run only, and for
each --junk pixel the frames each run showed the ball on it and the frames it dropped there after the run. It also
prints what each run's warm-up learned (spots, provisional spots and the confirm guard's outcomes).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _load(run: Path, camera: str):
    ball = json.loads((run / f"ball_{camera}.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / f"manifest_{camera}.json").read_text(encoding="utf-8"))
    return ball, manifest


def _near(xy, spot, radius: float) -> bool:
    return xy is not None and math.hypot(float(xy[0]) - spot[0], float(xy[1]) - spot[1]) <= radius


def compare(run_a: Path, run_b: Path, camera: str, start: int | None, junk, radius: float) -> dict:
    (a, ma), (b, mb) = _load(run_a, camera), _load(run_b, camera)
    start = int(ma["start_frame"]) if start is None else int(start)
    fa = {int(f["frame_index"]): f for f in a["frames"] if int(f["frame_index"]) >= start}
    fb = {int(f["frame_index"]): f for f in b["frames"] if int(f["frame_index"]) >= start}
    frames = sorted(set(fa) & set(fb))
    shown_a = {i for i in frames if fa[i].get("ball_detected")}
    shown_b = {i for i in frames if fb[i].get("ball_detected")}
    both = shown_a & shown_b
    same = {i for i in both if _near(fa[i]["center_px"], fb[i]["center_px"], 2.0)}
    out = {
        "camera": camera,
        "frames": [frames[0], frames[-1]] if frames else None,
        "frame_count": len(frames),
        "shown_a": len(shown_a),
        "shown_b": len(shown_b),
        "same_place_within_2px": len(same),
        "different_place": len(both - same),
        "only_a": len(shown_a - shown_b),
        "only_b": len(shown_b - shown_a),
        "identical_entries": sum(1 for i in frames if fa[i] == fb[i]),
        "first_differences": [
            {"frame": i, "a": fa[i].get("center_px"), "b": fb[i].get("center_px")}
            for i in frames
            if (i in shown_a) != (i in shown_b) or (i in both and i not in same)
        ][:12],
        "junk": [],
    }
    for spot in junk:
        row = {"px": list(spot)}
        for name, f in (("a", fa), ("b", fb)):
            row[f"{name}_shown_on_it"] = sum(
                1 for i in frames if f[i].get("ball_detected") and _near(f[i].get("center_px"), spot, radius)
            )
            row[f"{name}_dropped_on_it_after_the_run"] = sum(
                1 for i in frames if _near(f[i].get("dropped_on_static_spot_px"), spot, radius)
            )
        out["junk"].append(row)
    for name, ball in (("a", a), ("b", b)):
        warm_up = ball.get("warm_up") or {}
        out[f"{name}_warm_up"] = {
            "static_spots_known_at_tracked_from": warm_up.get("static_spots_known_at_tracked_from"),
            "confirm_guard": warm_up.get("confirm_guard"),
            "static_spots": [
                {k: s[k] for k in ("x_px", "y_px", "first_frame", "last_frame", "confirmed_frame") if k in s}
                for s in ball.get("static_spots", [])
            ],
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    parser.add_argument("camera")
    parser.add_argument("--from", dest="start", type=int, default=None)
    parser.add_argument("--junk", action="append", default=[], metavar="X,Y")
    parser.add_argument("--radius", type=float, default=10.0)
    args = parser.parse_args()
    junk = [tuple(float(v) for v in j.split(",")) for j in args.junk]
    print(json.dumps(compare(args.run_a, args.run_b, args.camera, args.start, junk, args.radius), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
