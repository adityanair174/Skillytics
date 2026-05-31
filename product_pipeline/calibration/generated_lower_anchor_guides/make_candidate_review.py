"""Generate candidate review assets for lower-band cone audit.

Outputs (all under generated_lower_anchor_guides/):
  - cam0_lower_band_candidates_clean.png        (full frame, native 1920x1080)
  - cam1_lower_band_candidates_clean.png
  - zoom_crops/<camera>_<cone_id>.png           (zoom around each candidate)
  - candidate_review.csv                        (review table)
  - candidate_review.json                       (same data, machine-readable)

Truth source: detected_lower_anchor_candidates.json (auto-detected blob centers).
Predictions from broken homography are NOT used as truth, only the candidate
pixel coordinates from the nearest-blob detector.
"""
import csv
import json
from pathlib import Path

import cv2

HERE = Path(__file__).parent
CALIB = HERE.parent

CAMERAS = {
    "left_camera": {
        "src": CALIB / "cam0_marking_frame.png",
        "full": HERE / "cam0_lower_band_candidates_clean.png",
        "short": "cam0",
    },
    "right_camera": {
        "src": CALIB / "cam1_marking_frame.png",
        "full": HERE / "cam1_lower_band_candidates_clean.png",
        "short": "cam1",
    },
}

HIGHER_CONF = {("left_camera", "C10"), ("left_camera", "C11"),
               ("right_camera", "C13"), ("right_camera", "C14")}
NEEDS_MANUAL = {("left_camera", "C12"), ("left_camera", "C16"),
                ("right_camera", "C12"), ("right_camera", "C16")}

CROP_DIR = HERE / "zoom_crops"
CROP_HALF = 150  # 300x300 crop


def _draw_marker(img, u, v, label, color=(0, 255, 255), label_color=(255, 255, 255)):
    h, w = img.shape[:2]
    cv2.circle(img, (u, v), 18, color, 3)
    cv2.drawMarker(img, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 36, 2)
    cv2.circle(img, (u, v), 2, (0, 0, 255), -1)
    ty = v - 28 if v > 60 else v + 50
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    tx = max(5, min(u - tw // 2, w - tw - 5))
    cv2.rectangle(img, (tx - 5, ty - th - 6), (tx + tw + 5, ty + 6), (0, 0, 0), -1)
    cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                label_color, 2, cv2.LINE_AA)


def _confidence_tier(cam_key: str, cone_id: str) -> str:
    if (cam_key, cone_id) in HIGHER_CONF:
        return "higher_confidence"
    if (cam_key, cone_id) in NEEDS_MANUAL:
        return "needs_manual_approval"
    return "unclassified"


def _crop(img, u, v, half=CROP_HALF):
    h, w = img.shape[:2]
    x0 = max(0, u - half)
    y0 = max(0, v - half)
    x1 = min(w, u + half)
    y1 = min(h, v + half)
    crop = img[y0:y1, x0:x1].copy()
    return crop, (x0, y0)


def main() -> None:
    with open(HERE / "detected_lower_anchor_candidates.json") as f:
        data = json.load(f)

    CROP_DIR.mkdir(exist_ok=True)
    rows = []

    for cam_key, cfg in CAMERAS.items():
        base = cv2.imread(str(cfg["src"]))
        full = base.copy()
        h, w = base.shape[:2]

        for c in data[cam_key]:
            if c["status"] != "candidate_nearest_blob":
                continue
            cone_id = c["cone_id"]
            u = int(round(c["candidate_u"]))
            v = int(round(c["candidate_v"]))
            if not (0 <= u < w and 0 <= v < h):
                continue
            x_m, y_m = c["field_xy_m"]
            dist = c["distance_from_prediction_px"]
            tier = _confidence_tier(cam_key, cone_id)
            tier_short = "OK" if tier == "higher_confidence" else "REVIEW"
            label = f"{cone_id} ({x_m:.1f},{y_m:.1f})m u={u} v={v} [{tier_short}]"

            color = (0, 255, 0) if tier == "higher_confidence" else (0, 165, 255)
            _draw_marker(full, u, v, label, color=color)

            crop, (x0, y0) = _crop(base, u, v)
            cu, cv_ = u - x0, v - y0
            ch, cw = crop.shape[:2]
            cv2.drawMarker(crop, (cu, cv_), (0, 0, 255), cv2.MARKER_CROSS, 40, 2)
            cv2.circle(crop, (cu, cv_), 10, (0, 255, 255), 2)
            crop_label1 = f"{cone_id} [{tier}]"
            crop_label2 = f"u={u} v={v}  world=({x_m:.2f},{y_m:.2f})m"
            for i, text in enumerate((crop_label1, crop_label2)):
                ty = 22 + i * 22
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(crop, (4, ty - th - 4), (4 + tw + 6, ty + 4),
                              (0, 0, 0), -1)
                cv2.putText(crop, text, (7, ty), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (255, 255, 255), 1, cv2.LINE_AA)
            crop_path = CROP_DIR / f"{cfg['short']}_{cone_id}.png"
            cv2.imwrite(str(crop_path), crop)

            rows.append({
                "cone_id": cone_id,
                "camera": cam_key,
                "world_x_m": x_m,
                "world_y_m": y_m,
                "candidate_u": u,
                "candidate_v": v,
                "detection_confidence": None,  # not provided by upstream detector
                "offset_from_prediction_px": dist,
                "status": "candidate_review",
                "confidence_tier": tier,
                "zoom_crop": str(crop_path.relative_to(HERE)),
            })

        cv2.imwrite(str(cfg["full"]), full)
        print(f"wrote {cfg['full']}")

    csv_path = HERE / "candidate_review.csv"
    json_path = HERE / "candidate_review.json"
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    with open(json_path, "w") as f:
        json.dump({"rows": rows,
                   "legend": {
                       "higher_confidence": sorted(list(HIGHER_CONF)),
                       "needs_manual_approval": sorted(list(NEEDS_MANUAL)),
                   }}, f, indent=2)
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    print(f"wrote {len(rows)} zoom crops in {CROP_DIR}")


if __name__ == "__main__":
    main()
