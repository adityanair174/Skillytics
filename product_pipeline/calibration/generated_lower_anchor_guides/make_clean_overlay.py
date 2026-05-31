"""Render clean per-camera overlays of auto-detected lower-band cone candidates.

Reads detected_lower_anchor_candidates.json and draws ONLY the candidate
(no broken prediction marker) at native 1920x1080 with high-contrast labels.
Outputs cam0_lower_anchor_clean.png and cam1_lower_anchor_clean.png.
"""
import json
from pathlib import Path

import cv2

HERE = Path(__file__).parent
CALIB = HERE.parent

CAMERAS = {
    "left_camera": CALIB / "cam0_marking_frame.png",
    "right_camera": CALIB / "cam1_marking_frame.png",
}
OUTPUTS = {
    "left_camera": HERE / "cam0_lower_anchor_clean.png",
    "right_camera": HERE / "cam1_lower_anchor_clean.png",
}


def draw(camera_key: str, candidates: list[dict], src: Path, dst: Path) -> None:
    img = cv2.imread(str(src))
    h, w = img.shape[:2]
    for c in candidates:
        if c["status"] != "candidate_nearest_blob":
            continue
        u = int(round(c["candidate_u"]))
        v = int(round(c["candidate_v"]))
        if not (0 <= u < w and 0 <= v < h):
            continue
        cone_id = c["cone_id"]
        x_m, y_m = c["field_xy_m"]
        dist = c["distance_from_prediction_px"]
        label = f"{cone_id}  ({x_m:.1f},{y_m:.1f})m  d={dist:.0f}px"

        cv2.circle(img, (u, v), 18, (0, 255, 255), 3)
        cv2.circle(img, (u, v), 3, (0, 255, 255), -1)
        cv2.drawMarker(img, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)

        ty = v - 28 if v > 60 else v + 50
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        tx = max(5, min(u - tw // 2, w - tw - 5))
        cv2.rectangle(img, (tx - 5, ty - th - 6), (tx + tw + 5, ty + 6), (0, 0, 0), -1)
        cv2.putText(
            img, label, (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
        )

    cv2.imwrite(str(dst), img)
    print(f"wrote {dst}")


def main() -> None:
    with open(HERE / "detected_lower_anchor_candidates.json") as f:
        data = json.load(f)
    for cam_key, src in CAMERAS.items():
        draw(cam_key, data[cam_key], src, OUTPUTS[cam_key])


if __name__ == "__main__":
    main()
