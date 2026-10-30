#!/usr/bin/env python3
"""Operator clean-up: drop raw ball detections on known markers and long-static objects.

NOT part of the validated product ball pipeline (ADR-0003 freezes it; changes to its static
filter must pass the paired ball benchmark). Use it when a session was played with calibration
markers still on the pitch, as on the 2026-10-10 Pro Kick practice, where the detector locked
onto marker discs (the right camera's longest false run was the yellow disc D20 for ~35 s) and a
spare ball lying still for ~98 s. The product static filter only removes objects present for at
least half the clip.

Rules (both applied to the RAW per-camera tracks, before the product post-filters run on reuse):
  * known_marker: within 12 px of a Marking-3 marker position for that camera;
  * static_dwell: stays within 8 px of one spot for >= 20 s (gaps <= 1 s). A ball in play does not.
Colour is deliberately NOT used: the match ball's red/yellow panels show near the cameras.

Usage (from the repo root):
  .vision/bin/python scripts/mask_session_ball_static_objects.py <run_dir_with_ball_tracks> <new_bundle_dir>
then: run_game ... --reuse-detections-from <new_bundle_dir>
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

SRC, DST = Path(sys.argv[1]), Path(sys.argv[2])
MARKER_PX, DWELL_FRAMES, DWELL_GAP, WANDER_PX, CELL = 12.0, 600, 30, 8.0, 12
obs = json.load(open("product_pipeline/calibration/prokick_marking3_observations.json"))["observations"]
cones = {
    "left": np.array([o["cams"]["cam0"] for o in obs if "cam0" in o["cams"]]),
    "right": np.array([o["cams"]["cam1"] for o in obs if "cam1" in o["cams"]]),
}
DST.mkdir(parents=True, exist_ok=True)
for name in ("detections_left_tracks.json", "detections_right_tracks.json"):
    shutil.copy2(SRC / name, DST / name)
report = {}
for side in ("left", "right"):
    raw = json.load(open(SRC / f"ball_tracks_{side}_raw.json"))
    det = [f for f in raw["frames"] if f.get("ball_detected") and f.get("center_px")]
    drop = {}
    for f in det:
        if float(np.min(np.linalg.norm(cones[side] - np.asarray(f["center_px"], float), axis=1))) < MARKER_PX:
            drop[int(f["frame_index"])] = "known_marker"
    cells = {}
    for f in det:
        c = np.asarray(f["center_px"], float)
        cells.setdefault((int(c[0] // CELL), int(c[1] // CELL)), []).append((int(f["frame_index"]), c))
    for members in cells.values():
        members.sort(key=lambda m: m[0])
        run = [members[0]]
        for m in members[1:] + [(10**9, None)]:
            if m[1] is not None and m[0] - run[-1][0] <= DWELL_GAP:
                run.append(m)
                continue
            pts = np.array([r[1] for r in run])
            if (
                run[-1][0] - run[0][0] >= DWELL_FRAMES
                and np.ptp(pts[:, 0]) <= WANDER_PX
                and np.ptp(pts[:, 1]) <= WANDER_PX
            ):
                for fi, _ in run:
                    drop.setdefault(fi, "static_dwell")
            run = [m] if m[1] is not None else []
    for f in raw["frames"]:
        reason = drop.get(int(f.get("frame_index", -1)))
        if reason and f.get("ball_detected"):
            f["ball_detected"] = False
            f["session_mask_reason"] = reason
    (DST / f"ball_tracks_{side}_raw.json").write_text(json.dumps(raw))
    shutil.copy2(DST / f"ball_tracks_{side}_raw.json", DST / f"ball_tracks_{side}.json")
    counts = {r: sum(1 for v in drop.values() if v == r) for r in ("known_marker", "static_dwell")}
    report[side] = {"raw_detections": len(det), "dropped": counts, "kept": len(det) - len(drop)}
(DST / "session_ball_mask_report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
