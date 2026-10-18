"""The kick-off ball in a real slice starting at the anchor_jan19 clip (Jan-19 Game-1, frame 3150), per camera.

Usage: anchor_real_slice.py <runs_root> <out_json> <out_png>

Reads three ball_sweep_budget track runs of frames 3150-3299 under <runs_root>: today's warm-up
(anchor_jan19_tracked_warmup_960), survey-global (anchor_jan19_survey_global) and survey-global with the confirm
guard (anchor_jan19_survey_global_confirm). For each: when the resting ball became a static spot, the spread of its
dense positions over the 120 tracked frames before the slice, and in how many of the 67 frames before the kick
(3150-3216) the slice shows a ball, and the resting ball. The figure marks, frame by frame from 3030, where each run showed the ball.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

RUNS = {
    "today (960 tracked)": "anchor_jan19_tracked_warmup_960",
    "survey-global": "anchor_jan19_survey_global",
    "survey-global + confirm guard": "anchor_jan19_survey_global_confirm",
}
REST = {"left": (1221.0, 563.0), "right": (718.0, 560.0)}  # the ball waiting on the halfway line
SLICE, KICK, END = 3150, 3217, 3300  # the clip's frame 67 is the first frame of the kick


def _near(xy, spot, radius: float = 10.0) -> bool:
    return xy is not None and math.hypot(float(xy[0]) - spot[0], float(xy[1]) - spot[1]) <= radius


def summarise(root: Path) -> dict:
    out: dict = {}
    for camera, rest in REST.items():
        out[camera] = {}
        for name, run in RUNS.items():
            ball = json.loads((root / run / f"ball_{camera}.json").read_text(encoding="utf-8"))
            log = [json.loads(line) for line in (root / run / f"sweep_log_{camera}.jsonl").open(encoding="utf-8")]
            frames = {int(f["frame_index"]): f for f in ball["frames"]}
            learned = [
                {"frame": int(r["frame"]), "trigger": r["trigger"]}
                for r in log
                for xy in r.get("new_static_spot_xy", []) + r.get("new_provisional_spot_xy", [])
                if _near(xy, rest)
            ]
            tracked_from = min(frames)
            dense = [
                f.get("center_px") or f.get("dropped_on_static_spot_px")
                for i, f in frames.items()
                if SLICE - 120 <= i < SLICE and _near(f.get("center_px") or f.get("dropped_on_static_spot_px"), rest)
            ]
            spread = (
                round(
                    max(
                        max(p[0] for p in dense) - min(p[0] for p in dense),
                        max(p[1] for p in dense) - min(p[1] for p in dense),
                    ),
                    2,
                )
                if dense
                else None
            )
            out[camera][name] = {
                "run": run,
                "tracked_from": tracked_from,
                "resting_ball_learned": learned,
                "confirm_guard": (ball.get("warm_up") or {}).get("confirm_guard"),
                "frames_reporting_it_3030_3149": len(dense),
                "their_spread_px": spread,
                "slice_frames_before_kick": KICK - SLICE,
                "showing_the_ball_before_kick": sum(1 for i in range(SLICE, KICK) if frames[i].get("ball_detected")),
                "showing_the_resting_ball_before_kick": sum(
                    1
                    for i in range(SLICE, KICK)
                    if frames[i].get("ball_detected") and _near(frames[i]["center_px"], rest)
                ),
                "showing_the_ball_after_kick": sum(1 for i in range(KICK, END) if frames[i].get("ball_detected")),
            }
    return out


def figure(root: Path, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11, 4.2), sharex=True)
    for ax, (camera, rest) in zip(axes, REST.items()):
        for row, (name, run) in enumerate(RUNS.items()):
            ball = json.loads((root / run / f"ball_{camera}.json").read_text(encoding="utf-8"))
            for f in ball["frames"]:
                i = int(f["frame_index"])
                if i < SLICE - 120:
                    continue
                if f.get("ball_detected"):
                    colour = "tab:orange" if _near(f.get("center_px"), rest) else "tab:green"
                elif f.get("dropped_on_static_spot_px") is not None:
                    colour = "tab:red"
                else:
                    continue
                ax.plot([i, i + 1], [row, row], color=colour, lw=7, solid_capstyle="butt")
        ax.axvline(SLICE, color="k", lw=1)
        ax.axvline(KICK, color="k", lw=1, ls="--")
        ax.set_yticks(range(len(RUNS)), list(RUNS))
        ax.set_ylim(-0.6, len(RUNS) - 0.4)
        ax.set_title(f"{camera} camera", fontsize=9, loc="left")
    axes[-1].set_xlabel(
        "frame (solid line: slice start 3150; dashed: the kick, 3217)\n"
        "orange: the resting ball shown; green: a ball shown elsewhere; red: shown, then dropped after the run"
    )
    fig.suptitle("anchor_jan19 as a real slice: the 120 tracked warm-up frames, then the slice", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> int:
    root, out_json, out_png = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out_json.write_text(json.dumps(summarise(root), indent=1) + "\n", encoding="utf-8")
    figure(root, out_png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
