"""Overlay the user's codex game4 frame-236 clicks on the raw frames to sanity-check them."""
import cv2
import numpy as np
from pathlib import Path

FR = Path("/Users/adityanair/Dev/skillytics/output/game4_manual_calibration_frames")
OUT = Path("/Users/adityanair/Dev/skillytics/scripts/_game4_overlay")
OUT.mkdir(exist_ok=True)

# (L, W, u, v) ; L/W None -> line-only
CAM0 = [
    (0.0, 0.0, 702, 434), (37.25, 0.0, 1736, 365), (0.0, 27.75, 0, 919),
    (None, 0.0, 749, 429), (None, 0.0, 801, 423), (None, 0.0, 846, 421),
    (None, 0.0, 898, 416), (None, 0.0, 955, 410), (None, 0.0, 1015, 405),
    (None, 0.0, 1073, 400), (None, 0.0, 1133, 395), (None, 0.0, 1195, 388),
    (None, 0.0, 1258, 386), (None, 0.0, 1322, 381), (None, 0.0, 1382, 377),
    (None, 0.0, 1443, 374), (None, 0.0, 1498, 372), (None, 0.0, 1556, 369),
    (None, 27.75, 11, 961), (None, 27.75, 44, 1000), (None, 27.75, 83, 1051),
]
CAM1 = [
    (37.25, None, 1813, 1050), (37.25, None, 1869, 979), (37.25, None, 1919, 894),
    (37.25, 27.75, 1919, 765), (0.0, 0.0, 183, 419), (37.25, 0.0, 1229, 381),
    (None, 0.0, 232, 412), (None, 0.0, 283, 410), (None, 0.0, 331, 405),
    (None, 0.0, 391, 401), (None, 0.0, 448, 397), (None, 0.0, 510, 395),
    (None, 0.0, 569, 391), (None, 0.0, 634, 388), (None, 0.0, 696, 383),
    (None, 0.0, 761, 386), (None, 0.0, 824, 383), (None, 0.0, 884, 382),
    (None, 0.0, 938, 379), (None, 0.0, 994, 381), (None, 0.0, 1050, 381),
    (None, 0.0, 1100, 381),
]


def color(L, W):
    if L is not None and W is not None:
        return (0, 0, 255)          # full -> red
    if W == 0.0:
        return (255, 255, 0)        # far touchline -> cyan
    if W == 27.75:
        return (255, 0, 255)        # near touchline -> magenta
    if L == 37.25:
        return (0, 255, 255)        # right sideline -> yellow
    return (0, 255, 0)


def render(img_path, pts, out_path):
    img = cv2.imread(str(img_path))
    img = cv2.convertScaleAbs(img, alpha=1.25, beta=0)
    for L, W, u, v in pts:
        c = color(L, W)
        cv2.circle(img, (int(u), int(v)), 7, c, -1)
        cv2.circle(img, (int(u), int(v)), 8, (0, 0, 0), 1)
        if L is not None and W is not None:
            cv2.putText(img, f"({L:.0f},{W:.0f})", (int(u) + 10, int(v) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
            cv2.putText(img, f"({L:.0f},{W:.0f})", (int(u) + 10, int(v) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2)
    cv2.imwrite(str(out_path), img)
    print("wrote", out_path)


render(FR / "left_frame_0236_raw.png", CAM0, OUT / "cam0_clicks.png")
render(FR / "right_frame_0236_raw.png", CAM1, OUT / "cam1_clicks.png")
