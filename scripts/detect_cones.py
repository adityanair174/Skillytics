"""Detect coloured cones (yellow/blue/orange/red) on the raw calibration frames.

A cone is a small, vivid, compact colour blob SURROUNDED BY GREEN TURF. The
green-surround test is what rejects the background false positives (fence
netting, dirt, spectators) that cluster at the frame edges via fisheye warp.

Marks the BASE (ground contact = bottom of each blob). Writes an annotated
review image + a JSON of candidates for user approval (no field mapping yet).

Usage: .vision/bin/python scripts/detect_cones.py
Output (per camera): pgrid_cones_<cam>_review.png , pgrid_cones_<cam>.json
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

CAL = Path(__file__).resolve().parents[1] / "product_pipeline" / "calibration"
FRAMES = {"left": CAL / "cam0_marking_frame.png", "right": CAL / "cam1_marking_frame.png"}

# HSV ranges (OpenCV H:0-179). High S/V => vivid cones, not dull dirt/shadow.
COLORS = {
    "yellow": [((20, 75, 145), (34, 255, 255))],
    "blue":   [((94, 70, 60), (128, 255, 255))],   # loosened: small flat discs, often dull
    "orange": [((9, 130, 140), (19, 255, 255))],
    "red":    [((0, 130, 110), (8, 255, 255)), ((171, 130, 110), (180, 255, 255))],
}
DRAW = {"yellow": (0, 255, 255), "blue": (255, 120, 0), "orange": (0, 165, 255), "red": (0, 0, 255)}
MIN_AREA, MAX_AREA = 7, 420   # small flat discs can be ~7-15 px
MIN_EXTENT = 0.42          # area / bbox_area : cones are compact, streaks are not
MIN_GREEN_SURROUND = 0.35  # fraction of the ring around a blob that is turf


def green_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    g = cv2.inRange(hsv, np.array((30, 30, 28)), np.array((92, 255, 215)))
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return g


def detect(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, w = img.shape[:2]
    gmask = green_mask(img)
    cands = []
    for color, ranges in COLORS.items():
        mask = np.zeros((h, w), np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if not (MIN_AREA <= area <= MAX_AREA):
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if bw > 60 or bh > 60 or max(bw, bh) > 3 * min(bw, bh):
                continue  # streaks / elongated = not a cone
            if area / float(bw * bh) < MIN_EXTENT:
                continue
            # green-surround test: ring around the blob must be mostly turf
            x0, y0 = max(0, x - 14), max(0, y - 14)
            x1, y1 = min(w, x + bw + 14), min(h, y + bh + 14)
            ring_area = (x1 - x0) * (y1 - y0) - bw * bh
            ring_green = int(gmask[y0:y1, x0:x1].sum() // 255) - int(gmask[y:y + bh, x:x + bw].sum() // 255)
            if ring_area <= 0 or ring_green / ring_area < MIN_GREEN_SURROUND:
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cands.append({"color": color, "u": round(M["m10"] / M["m00"], 1),
                          "v": round(float(y + bh), 1), "area": int(area)})
    # dedup blobs whose bases are within 12 px (same cone caught twice)
    dedup = []
    for d in sorted(cands, key=lambda z: -z["area"]):
        if all((d["u"] - e["u"]) ** 2 + (d["v"] - e["v"]) ** 2 > 12 ** 2 for e in dedup):
            dedup.append(d)
    dedup.sort(key=lambda d: (round(d["v"] / 40), d["u"]))
    for i, d in enumerate(dedup):
        d["id"] = i + 1
    return dedup


def main():
    for cam, fp in FRAMES.items():
        img = cv2.imread(str(fp))
        h, w = img.shape[:2]
        cands = detect(img)
        vis = img.copy()
        counts = {c: sum(1 for d in cands if d["color"] == c) for c in COLORS}
        cv2.rectangle(vis, (0, 0), (w, 38), (0, 0, 0), -1)
        cv2.putText(vis, f"{cam.upper()} cones: {len(cands)}  " +
                    "  ".join(f"{k}:{v}" for k, v in counts.items()),
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        for d in cands:
            u, v = int(d["u"]), int(d["v"])
            col = DRAW[d["color"]]
            cv2.circle(vis, (u, v), 13, col, 2)
            cv2.drawMarker(vis, (u, v), col, cv2.MARKER_CROSS, 12, 1)
            cv2.putText(vis, str(d["id"]), (u + 14, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        cv2.imwrite(str(CAL / f"pgrid_cones_{cam}_review.png"), vis)
        (CAL / f"pgrid_cones_{cam}.json").write_text(json.dumps(
            {"camera": cam, "frame": str(fp), "image_size_px": {"width_px": w, "height_px": h},
             "coordinate_space": "raw_image_space", "note": "v = cone base (ground contact)",
             "cones": cands}, indent=2))
        print(f"{cam}: {len(cands)} cones  {counts}")


if __name__ == "__main__":
    main()
