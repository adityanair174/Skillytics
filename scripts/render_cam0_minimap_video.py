"""Render the left-camera-only minimap video for game4 using the NEW cam0 calibration."""
import json
import numpy as np
import cv2
from pathlib import Path

ROOT = Path("/Users/adityanair/Dev/skillytics")
CAL = ROOT / "product_pipeline/calibration"
OUTV = ROOT / "output/game4_manual_calibration_frames/game4_left_minimap_NEWcalib_90s.mp4"
FIELD_L, FIELD_W = 37.25, 27.75

intr = json.loads((CAL / "camera_intrinsics_fisheye_checkerboard_runtime.json").read_text())["cameras"]["left_camera"]
K = np.array(intr["fisheye_K"]); D = np.array(intr["fisheye_D"]).reshape(-1, 1); P = np.array(intr["newK_P"])
Hi = np.array(json.loads((CAL / "calibration_game4_cam0.json").read_text())["homography_image_to_field"])
frames = json.loads((ROOT / "output/game4_prokick_90s/detections_left_tracks.json").read_text())["frames"]


def project(pts_px):
    if not pts_px:
        return np.empty((0, 2))
    und = cv2.fisheye.undistortPoints(np.asarray(pts_px, float).reshape(-1, 1, 2), K, D, P=P).reshape(-1, 2)
    ones = np.ones((len(und), 1))
    hp = (Hi @ np.hstack([und, ones]).T).T
    return hp[:, :2] / hp[:, 2:3]


s, pad = 22.0, 40
W = int(FIELD_L * s + 2 * pad); H = int(FIELD_W * s + 2 * pad)


def base():
    img = np.full((H, W, 3), 35, np.uint8)
    cv2.rectangle(img, (pad, pad), (int(FIELD_L*s)+pad, int(FIELD_W*s)+pad), (70, 170, 70), 2)
    cv2.line(img, (int(18.625*s)+pad, pad), (int(18.625*s)+pad, int(FIELD_W*s)+pad), (70, 170, 70), 1)
    cv2.circle(img, (int(18.625*s)+pad, int(13.875*s)+pad), int(3*s), (70, 170, 70), 1)
    cv2.putText(img, "far touchline (W=0)", (pad, pad-12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,150,220), 1)
    cv2.putText(img, "near touchline (W=27.75)", (pad, H-12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,150,220), 1)
    return img


vw = cv2.VideoWriter(str(OUTV), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
trail = []  # list of recent projected arrays
for fr in frames:
    pts = [t["bottom_center_px"] for t in fr["tracks"] if t.get("class_name") == "person"]
    xy = project(pts)
    trail.append(xy)
    trail = trail[-12:]
    img = base()
    for a, past in enumerate(trail[:-1]):
        for x, y in past:
            px, py = int(x*s)+pad, int(y*s)+pad
            if 0 <= px < W and 0 <= py < H:
                cv2.circle(img, (px, py), 2, (60, 110, 60), -1)
    for x, y in xy:
        px, py = int(x*s)+pad, int(y*s)+pad
        inside = -1 <= x <= FIELD_L+1 and -1 <= y <= FIELD_W+1
        col = (90, 255, 90) if inside else (70, 70, 240)
        if 0 <= px < W and 0 <= py < H:
            cv2.circle(img, (px, py), 5, col, -1)
            cv2.circle(img, (px, py), 5, (20, 20, 20), 1)
    cv2.putText(img, f"game4 LEFT cam - NEW calib  frame {fr['frame_index']}  t={fr['timestamp_s']:.1f}s",
                (pad, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
    vw.write(img)
vw.release()
print("wrote", OUTV)
