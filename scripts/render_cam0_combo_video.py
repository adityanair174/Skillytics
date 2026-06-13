"""Combined video: raw left footage + detection boxes  ||  new-calib minimap. One frame side-by-side."""
import json
import numpy as np
import cv2
from pathlib import Path

ROOT = Path("/Users/adityanair/Dev/skillytics")
CAL = ROOT / "product_pipeline/calibration"
VIDEO = ROOT / "data/test_clips/game4_cam0_53s_to_223s.mp4"
OUTV = ROOT / "output/game4_manual_calibration_frames/game4_left_footage_plus_minimap_NEWcalib_90s.mp4"
FIELD_L, FIELD_W = 37.25, 27.75

intr = json.loads((CAL / "camera_intrinsics_fisheye_checkerboard_runtime.json").read_text())["cameras"]["left_camera"]
K = np.array(intr["fisheye_K"]); D = np.array(intr["fisheye_D"]).reshape(-1, 1); P = np.array(intr["newK_P"])
Hi = np.array(json.loads((CAL / "calibration_game4_cam0.json").read_text())["homography_image_to_field"])
frames = json.loads((ROOT / "output/game4_prokick_90s/detections_left_tracks.json").read_text())["frames"]
by_idx = {f["frame_index"]: f for f in frames}

H_OUT = 600
# minimap geometry
pad = 28
s = (H_OUT - 2 * pad) / FIELD_W
MW = int(FIELD_L * s + 2 * pad)


def project(pts_px):
    if not pts_px:
        return np.empty((0, 2))
    und = cv2.fisheye.undistortPoints(np.asarray(pts_px, float).reshape(-1, 1, 2), K, D, P=P).reshape(-1, 2)
    ones = np.ones((len(und), 1))
    hp = (Hi @ np.hstack([und, ones]).T).T
    return hp[:, :2] / hp[:, 2:3]


def minimap(xy):
    img = np.full((H_OUT, MW, 3), 35, np.uint8)
    cv2.rectangle(img, (pad, pad), (int(FIELD_L*s)+pad, int(FIELD_W*s)+pad), (70, 170, 70), 2)
    cv2.line(img, (int(18.625*s)+pad, pad), (int(18.625*s)+pad, int(FIELD_W*s)+pad), (70, 170, 70), 1)
    cv2.circle(img, (int(18.625*s)+pad, int(13.875*s)+pad), int(3*s), (70, 170, 70), 1)
    cv2.putText(img, "far W=0", (pad, pad-8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,150,220), 1)
    cv2.putText(img, "near W=27.75", (pad, H_OUT-8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,150,220), 1)
    for x, y in xy:
        px, py = int(x*s)+pad, int(y*s)+pad
        inside = -1 <= x <= FIELD_L+1 and -1 <= y <= FIELD_W+1
        col = (90, 255, 90) if inside else (70, 70, 240)
        if 0 <= px < MW and 0 <= py < H_OUT:
            cv2.circle(img, (px, py), 6, col, -1); cv2.circle(img, (px, py), 6, (20, 20, 20), 1)
    return img


cap = cv2.VideoCapture(str(VIDEO))
vw_w = int(1920 * H_OUT / 1080) + MW
vw = cv2.VideoWriter(str(OUTV), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (vw_w, H_OUT))
i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    fr = by_idx.get(i)
    pts = []
    if fr:
        for t in fr["tracks"]:
            if t.get("class_name") != "person":
                continue
            x1, y1, x2, y2 = [int(v) for v in t["bbox_xyxy"]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 230, 90), 2)
            fx, fy = [int(v) for v in t["bottom_center_px"]]
            cv2.circle(frame, (fx, fy), 4, (40, 220, 255), -1)
            pts.append(t["bottom_center_px"])
    raw = cv2.resize(frame, (int(1920 * H_OUT / 1080), H_OUT))
    cv2.putText(raw, f"game4 LEFT raw + detections  f{i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    combo = np.hstack([raw, minimap(project(pts))])
    vw.write(combo)
    i += 1
cap.release(); vw.release()
print("wrote", OUTV, "frames:", i)
