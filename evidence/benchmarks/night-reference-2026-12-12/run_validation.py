"""Night-reference validation on real Pro Kick footage (2026-12-12). Writes summary.json here.

  A night_path      the gate with a floodlit extra reference on the 2 Jan 2026 night game and day practice
  B chain_accuracy  dusk-bridge chaining vs a direct match, on footage where both are possible
  (The daylight regression, old vs new gate on the 10 Oct 2026 practice, is run with the gate CLI;
   see README.md.)

Videos are local (not in git): ~/Desktop/Footy-videos-Adi/Game Data/{Practice/2nd-Jan-2026,Night Game}
and ~/Desktop/Latest-practice. The 2 Jan pair has no bridge, so its night reference is entered with
an identity rotation: part A checks the machinery and night matching, not the night pose in metres.

    PYTHONPATH=product_pipeline/src python evidence/benchmarks/night-reference-2026-12-12/run_validation.py
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from product_pipeline.calibration_night_reference import chain_bridge, chain_error_px
from product_pipeline.metric_projection import make_image_point_transform
from product_pipeline.research.calibration_pose_recovery import undistort_image

from product_pipeline import calibration_drift_gate as gate

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GD = Path.home() / "Desktop/Footy-videos-Adi/Game Data"
JAN2_DAY = {"cam0": GD / "Practice/2nd-Jan-2026/cam0-left.mp4", "cam1": GD / "Practice/2nd-Jan-2026/cam1-right.mp4"}
JAN2_NIGHT = {
    "cam0": GD / "Night Game/cam0_2026-01-02_20-15-25-001.mp4",
    "cam1": GD / "Night Game/cam1_2026-01-02_20-15-25-002.mp4",
}
OCT10 = {cam: Path.home() / f"Desktop/Latest-practice/{cam}_2026-06-27_20-39-12.mp4" for cam in ("cam0", "cam1")}
JAN_CAL = "product_pipeline/calibration/calibration_oldpose_rebuilt_fisheye_checkerboard.yaml"
INTRINSICS = "product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json"
WORK = HERE / "work"  # reference PNGs made here (git-ignored by the README's instruction: small, kept)


def background_at(video: Path, start_s: float) -> np.ndarray:
    """Median of 9 frames over 24 s from start_s (the gate's window recipe)."""
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    for t in np.linspace(start_s, start_s + 24.0, 9):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = capture.read()
        if ok:
            frames.append(frame)
    capture.release()
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def jan2_ground() -> Path:
    WORK.mkdir(exist_ok=True)
    frames = {"day": {}, "night": {}}
    for label, videos in (("day", JAN2_DAY), ("night", JAN2_NIGHT)):
        for cam, video in videos.items():
            path = WORK / f"jan2_{label}_{cam}.png"
            if not path.exists():
                cv2.imwrite(str(path), background_at(video, 60.0))
            frames[label][cam] = str(path)
    entry = {
        "ground": "jan2-2026-test",
        "reference_calibration": JAN_CAL,
        "reference_frames": frames["day"],
        "camera_intrinsics": INTRINSICS,
        "extra_references": [
            {
                "name": "floodlights",
                "lighting": "floodlights",
                "preprocess": "clahe",
                "frames": frames["night"],
                # No bridge exists for this pair: identity stands in, so night metres are relative to
                # the night frame. The test is whether night windows verify, not where they land.
                "primary_to_reference_rotation": {cam: np.eye(3).tolist() for cam in ("cam0", "cam1")},
            }
        ],
    }
    path = WORK / "jan2_ground.yaml"
    path.write_text(yaml.safe_dump(entry))
    return path


def summarise(result: dict) -> dict:
    out = {}
    for cam, info in result["cameras"].items():
        windows = info["windows"]
        verified = [w for w in windows if w["status"] != gate.NOT_VERIFIED]
        out[cam] = {
            "decision": info["decision"],
            "windows": len(windows),
            "verified": len(verified),
            "windows_by_reference": info["windows_by_reference"],
            "inliers_min_median": [
                min((w["inliers"] for w in windows), default=0),
                int(np.median([w["inliers"] for w in windows])) if windows else 0,
            ],
            "within_game_spread_p90_m": info.get("within_game_spread_p90_m"),
        }
    return out


def night_path() -> dict:
    ground = jan2_ground()
    return {
        "night_game": summarise(gate.run_gate(ground, JAN2_NIGHT)),
        "day_practice": summarise(gate.run_gate(ground, JAN2_DAY)),
    }


def save_overlay(path: Path, image_und: np.ndarray, camera: dict, field: dict, H_direct, H_chain) -> None:
    """Last window with the calibration carried by the direct match (red) and by the chain (green)."""
    out = image_und.copy()
    gate.draw_field_grid(out, camera["H_ref"] @ np.linalg.inv(H_direct), field, (0, 0, 255), 3)
    gate.draw_field_grid(out, camera["H_ref"] @ np.linalg.inv(H_chain), field, (0, 220, 0), 1)
    cv2.putText(out, "red = direct match, green = chained clip to clip", (20, 50), 0, 1.3, (255, 255, 255), 3)
    cv2.imwrite(str(path), cv2.resize(out, (960, 540)), [cv2.IMWRITE_JPEG_QUALITY, 85])


def chain_vs_direct(
    ground_path: Path, videos: dict, every_s: float, reference_png: dict | None = None, overlay: str | None = None
) -> dict:
    """Chain clip to clip (CLAHE links) and compare the last clip's pose with a direct plain match."""
    ground = gate.load_ground(ground_path)
    detector, _ = gate._make_detector("sift")
    limits = gate.DriftGateThresholds()
    out = {}
    for cam, camera in ground["cameras"].items():
        P = make_image_point_transform("fisheye", dict(camera["intrinsics"])).P
        frame = reference_png[cam] if reference_png else camera["reference_frame"]
        primary = undistort_image(cv2.imread(str(frame)), camera["intrinsics"])
        backgrounds = [
            undistort_image(b, camera["intrinsics"]) for _, b in gate.window_backgrounds(videos[cam], every_s)
        ]
        chain = chain_bridge(primary, backgrounds, camera, P, limits)
        last = len(backgrounds) - 1
        direct = gate.check_window(
            primary, gate._detect_features(primary, detector, None), backgrounds[last], camera, P, limits
        )
        row = {
            "clips": len(backgrounds),
            "linked": sum(1 for r in chain["links"] if r["linked"]),
            "chain_error_px_rss": None,
            "direct_status": direct["status"],
        }
        H_chain = chain["primary_to_clip"][last]
        if H_chain is not None and direct["status"] != gate.NOT_VERIFIED:
            H_direct = np.asarray(direct["reference_to_target"])
            support = camera["support_ref"]
            px = np.linalg.norm(gate._map(support, H_chain) - gate._map(support, H_direct), axis=1)
            fields = [gate._map(gate._map(support, H), camera["H_ref"]) for H in (H_chain, H_direct)]
            metres = np.linalg.norm(fields[0] - fields[1], axis=1)
            row.update(
                {
                    "chain_error_px_rss": chain_error_px(chain["links"], last),
                    "chain_vs_direct_px": {"mean": round(float(px.mean()), 3), "max": round(float(px.max()), 3)},
                    "chain_vs_direct_m": {
                        "p90": round(float(np.percentile(metres, 90)), 4),
                        "max": round(float(metres.max()), 4),
                    },
                    "rotation_deg_chain": round(gate.camera_rotation_deg(H_chain, P), 4),
                    "rotation_deg_direct": direct["camera_rotation_deg"],
                }
            )
            if overlay:
                field = ground["calibration"]["field"]
                save_overlay(HERE / f"{overlay}_{cam}.jpg", backgrounds[last], camera, field, H_direct, H_chain)
        out[cam] = row
    return out


def day_night_strip() -> None:
    """The problem in one picture: the same camera, same day, daylight and floodlit (cam0)."""
    day = cv2.resize(background_at(JAN2_DAY["cam0"], 60.0), (640, 360))
    night = cv2.resize(background_at(JAN2_NIGHT["cam0"], 60.0), (640, 360))
    cv2.imwrite(str(HERE / "jan2_cam0_day_vs_night.jpg"), np.hstack([day, night]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    day_night_strip()
    summary = {"A_night_path": night_path()}
    print(json.dumps(summary, indent=1), flush=True)
    summary["B_chain_accuracy"] = {
        "oct10_practice_marking3_calibration_every_2min": chain_vs_direct(
            REPO / "product_pipeline/calibration/grounds/prokick.yaml", OCT10, 120.0, overlay="chain_vs_direct_oct10"
        ),
        "jan2_night_game_night_reference_every_2min": chain_vs_direct(
            jan2_ground(), JAN2_NIGHT, 120.0, reference_png={c: WORK / f"jan2_night_{c}.png" for c in ("cam0", "cam1")}
        ),
    }
    print(json.dumps(summary["B_chain_accuracy"], indent=1), flush=True)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
