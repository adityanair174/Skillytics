"""
Validate the new cam0 (left) calibration on real game4 tracking data.
Re-project detector foot points (bottom_center_px, raw image space) through the new
fisheye-undistort + cam0 homography, compare against the OLD field_xy_m baked into
detections_left_tracks.json, and render minimaps.
"""
import json
import numpy as np
import cv2
from pathlib import Path

ROOT = Path("/Users/adityanair/Dev/skillytics")
CAL = ROOT / "product_pipeline/calibration"
OUT = ROOT / "scripts/_game4_overlay"
OUT.mkdir(exist_ok=True)
FIELD_L, FIELD_W = 37.25, 27.75

intr = json.loads((CAL / "camera_intrinsics_fisheye_checkerboard_runtime.json").read_text())["cameras"]["left_camera"]
K = np.array(intr["fisheye_K"]); D = np.array(intr["fisheye_D"]).reshape(-1, 1); P = np.array(intr["newK_P"])
Hi = np.array(json.loads((CAL / "calibration_game4_cam0.json").read_text())["homography_image_to_field"])

tracks = json.loads((ROOT / "output/game4_prokick_90s/detections_left_tracks.json").read_text())
frames = tracks["frames"]


def project_new(pts_px):
    if len(pts_px) == 0:
        return np.empty((0, 2))
    und = cv2.fisheye.undistortPoints(np.asarray(pts_px, float).reshape(-1, 1, 2), K, D, P=P).reshape(-1, 2)
    ones = np.ones((len(und), 1))
    hp = (Hi @ np.hstack([und, ones]).T).T
    return hp[:, :2] / hp[:, 2:3]


def in_field(xy, m=1.0):
    return (-m <= xy[:, 0]) & (xy[:, 0] <= FIELD_L + m) & (-m <= xy[:, 1]) & (xy[:, 1] <= FIELD_W + m)


# ---- aggregate stats over all frames ----
new_all, old_all = [], []
for fr in frames:
    for t in fr["tracks"]:
        if t.get("class_name") != "person":
            continue
        new_all.append(t["bottom_center_px"])
        old_all.append(t.get("field_xy_m") or [np.nan, np.nan])
old_all = np.array(old_all, float)
new_xy = project_new(new_all)
old_ok = in_field(old_all)
new_ok = in_field(new_xy)
print(f"person detections: {len(new_xy)}")
print(f"  OLD in-field rate: {100*np.mean(old_ok):.1f}%   W mean={np.nanmean(old_all[:,1]):.1f}m (far touchline=0)")
print(f"  NEW in-field rate: {100*np.mean(new_ok):.1f}%   W mean={np.nanmean(new_xy[:,1]):.1f}m")
print(f"  OLD W<2m (far band) count: {np.sum(old_all[:,1]<2)}   NEW W<2m count: {np.sum(new_xy[:,1]<2)}")


def draw_minimap(title):
    s, pad = 18.0, 30
    W = int(FIELD_L * s + 2 * pad); H = int(FIELD_W * s + 2 * pad)
    img = np.full((H, W, 3), 40, np.uint8)
    cv2.rectangle(img, (pad, pad), (int(FIELD_L*s)+pad, int(FIELD_W*s)+pad), (80, 200, 80), 2)
    cv2.line(img, (int(18.625*s)+pad, pad), (int(18.625*s)+pad, int(FIELD_W*s)+pad), (80, 200, 80), 1)
    cv2.putText(img, title, (pad, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    cv2.putText(img, "far W=0", (pad, pad-4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160,160,255), 1)
    cv2.putText(img, "near W=27.75", (pad, int(FIELD_W*s)+pad+18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160,160,255), 1)
    return img, s, pad


def plot(img, s, pad, xy, color):
    for x, y in xy:
        px, py = int(x*s)+pad, int(y*s)+pad
        if 0 <= px < img.shape[1] and 0 <= py < img.shape[0]:
            cv2.circle(img, (px, py), 4, color, -1)


# ---- sample frames: side-by-side OLD vs NEW ----
sample_idx = [0, 450, 900, 1350, 1800, 2250]
for fi in sample_idx:
    fr = frames[fi]
    pts = [t["bottom_center_px"] for t in fr["tracks"] if t.get("class_name") == "person"]
    old = np.array([t.get("field_xy_m") or [np.nan, np.nan] for t in fr["tracks"] if t.get("class_name") == "person"], float)
    new = project_new(pts)
    imgN, s, pad = draw_minimap(f"NEW cam0  frame {fi}  ({len(new)} players)")
    for xy in new:
        c = (80, 255, 80) if in_field(xy.reshape(1, 2))[0] else (60, 60, 255)
        plot(imgN, s, pad, [xy], c)
    imgO, _, _ = draw_minimap(f"OLD 8pt   frame {fi}")
    plot(imgO, s, pad, old[in_field(old)], (255, 180, 80))
    plot(imgO, s, pad, old[~in_field(old)], (60, 60, 255))
    combo = np.hstack([imgO, np.full((imgO.shape[0], 8, 3), 90, np.uint8), imgN])
    cv2.imwrite(str(OUT / f"validate_minimap_f{fi:04d}.png"), combo)
print("wrote sample minimaps:", [f"validate_minimap_f{fi:04d}.png" for fi in sample_idx])
