"""Guided clicker for the 5 m cone grid on the RAW frame (no fisheye stretch).

Walks the 9x7 grid row-by-row (far->near, left->right). For each grid position it
shows the field coordinate (W, L); you click the cone base or skip if not visible.
The tool auto-assigns the world coordinate, so no typing. Click on the original
frame (cones stay in view); clicks are transformed to calibration space later.

Grid (user-measured):
  L (length, horizontal): 0,5,10,15,20,25,30,35,37.25     (9 columns)
  W (width,  vertical):   0,5,10,15,20,25,27.75            (7 rows)
  origin (0,0) = top-left = far-left corner; W down, L right.

Usage:  .vision/bin/python scripts/click_grid.py --camera left
        .vision/bin/python scripts/click_grid.py --camera right
Keys:   left-click=place cone base | ENTER=confirm | s=skip | n=skip rest of row
        b=back | g=toggle guide | q=save+quit       (autosaves every action)
Output: product_pipeline/calibration/grid_clicks_<camera>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
CAL = REPO / "product_pipeline" / "calibration"
sys.path.insert(0, str(REPO / "product_pipeline" / "src"))

L_COLS = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 37.25]
W_ROWS = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 27.75]
FRAME = {"left": CAL / "cam0_marking_frame.png", "right": CAL / "cam1_marking_frame.png"}

click_xy = []


def cb(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        click_xy.clear()
        click_xy.append((x, y))


def build_guides(cam):
    """Optional faint guides from current calibration B (reliable for W<=15 only)."""
    try:
        from product_pipeline.calibrate_field import solve_field_calibration
        from product_pipeline.metric_projection import make_image_point_transform
        intr = json.load(open(CAL / "camera_intrinsics_fisheye_runtime_b.json"))["cameras"][f"{cam}_camera"]
        calib = solve_field_calibration(CAL / "calibration_b_fisheye_10pt.yaml", CAL / "field_37_25x27_75.yaml")
        H = np.asarray(calib[f"{cam}_camera"]["homography_img_to_field"], float)
        Hinv = np.linalg.inv(H)
        t = make_image_point_transform("fisheye", intr, fisheye_balance=0.0)
        K, D, P = t.K, t.dist, t.P
        g = {}
        for w in W_ROWS:
            if w > 15.0:
                continue  # B unreliable in lower band -> no guide
            for l in L_COLS:
                u = cv2.perspectiveTransform(np.array([[[l, w]]], float), Hinv)[0, 0]
                nrm = np.array([[[(u[0] - P[0, 2]) / P[0, 0], (u[1] - P[1, 2]) / P[1, 1]]]], float)
                r = cv2.fisheye.distortPoints(nrm, K, D.reshape(-1, 1))[0, 0]
                g[(w, l)] = (int(r[0]), int(r[1]))
        return g
    except Exception as e:
        print("guides unavailable:", e)
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=["left", "right"], required=True)
    args = ap.parse_args()
    cam = args.camera
    base = cv2.imread(str(FRAME[cam]))   # original frame, unmodified
    h, w = base.shape[:2]
    brightness = 0  # display-only; adjust live with +/- . Click coords are unaffected.
    guides = build_guides(cam)
    show_guide = False

    seq = [(wi, li, W_ROWS[wi], L_COLS[li]) for wi in range(len(W_ROWS)) for li in range(len(L_COLS))]
    out_path = CAL / f"grid_clicks_{cam}.json"
    res = {}
    if out_path.exists():
        res = {(c["w_m"], c["l_m"]): c for c in json.loads(out_path.read_text()).get("clicks", [])}

    win = f"{cam} grid clicker"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, int(w * 0.8), int(h * 0.8))
    cv2.setMouseCallback(win, cb)

    def save():
        out_path.write_text(json.dumps(
            {"camera": cam, "frame": str(FRAME[cam]), "image_size_px": {"width_px": w, "height_px": h},
             "coordinate_space": "raw_image_space",
             "grid": {"L_cols": L_COLS, "W_rows": W_ROWS},
             "clicks": [res[k] for k in res]}, indent=2))

    i = 0
    while 0 <= i < len(seq):
        wi, li, wm, lm = seq[i]
        click_xy.clear()
        if (wm, lm) in res and res[(wm, lm)].get("u") is not None:
            click_xy.append((int(res[(wm, lm)]["u"]), int(res[(wm, lm)]["v"])))
        band = "FAR (top)" if wm == 0 else ("NEAR touchline (bottom)" if wm >= 25 else f"row W={wm:g}")
        while True:
            disp = base.copy() if brightness == 0 else cv2.convertScaleAbs(
                base, alpha=1.0 + 0.06 * brightness, beta=4 * brightness)
            cv2.rectangle(disp, (0, 0), (w, 72), (0, 0, 0), -1)
            cv2.putText(disp, f"[{i+1}/{len(seq)}] CLICK cone  (W={wm:g}, L={lm:g}) m   r{wi+1}/7 c{li+1}/9",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(disp, f"{band}   [ENTER ok | s skip | n skip-row | b back | g guide | +/- bright({brightness}) | q quit]",
                        (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
            if show_guide and (wm, lm) in guides:
                gx, gy = guides[(wm, lm)]
                if 0 <= gx < w and 0 <= gy < h:
                    cv2.circle(disp, (gx, gy), 22, (0, 200, 0), 1)
            if click_xy:
                cx, cy = click_xy[-1]
                cv2.drawMarker(disp, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 34, 2)
                cv2.circle(disp, (cx, cy), 13, (0, 0, 255), 2)
            cv2.imshow(win, disp)
            k = cv2.waitKey(20) & 0xFF
            if k == ord('q'):
                i = len(seq); break
            if k in (ord('+'), ord('=')):
                brightness = min(10, brightness + 1)
            if k in (ord('-'), ord('_')):
                brightness = max(0, brightness - 1)
            if k == ord('0'):
                brightness = 0
            if k == ord('g'):
                show_guide = not show_guide
            if k == ord('s'):
                res[(wm, lm)] = {"w_m": wm, "l_m": lm, "x_m": lm, "y_m": wm, "u": None, "v": None, "status": "skipped"}
                save(); i += 1; break
            if k == ord('n'):  # skip the rest of this row
                for lj in range(li, len(L_COLS)):
                    res.setdefault((wm, L_COLS[lj]), {"w_m": wm, "l_m": L_COLS[lj], "x_m": L_COLS[lj],
                                                      "y_m": wm, "u": None, "v": None, "status": "skipped"})
                save(); i = (wi + 1) * len(L_COLS); break
            if k == ord('b'):
                i = max(0, i - 1); break
            if k == 13 and click_xy:
                cx, cy = click_xy[-1]
                res[(wm, lm)] = {"w_m": wm, "l_m": lm, "x_m": lm, "y_m": wm,
                                 "u": float(cx), "v": float(cy), "status": "clicked",
                                 "coordinate_space": "raw_image_space"}
                save(); i += 1; break
    cv2.destroyAllWindows()
    clicked = [c for c in res.values() if c.get("status") == "clicked"]
    print(f"saved {len(clicked)} clicked / {len(seq)} grid points -> {out_path}")


if __name__ == "__main__":
    main()
