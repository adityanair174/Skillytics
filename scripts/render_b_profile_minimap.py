"""Render an end-to-end minimap for the calibration-B opt-in profile.

The detector (rfdetr) cannot install on this machine's Python, but game4 already
has saved detections. This replays those detections through the EXACT runtime
projection resolver used by `run_game --profile calibration-b`, then runs the
real association -> field-map -> overlay export path. It validates that the
promoted B assets load and project end-to-end and produces a minimap artifact.

Output:
  output/calibration_b_profile_minimap/field_map_b.mp4
  output/calibration_b_profile_minimap/field_map_b_frame.png
  output/calibration_b_profile_minimap/support_summary.json
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path("/Users/adityanair/Dev/skillytics")
sys.path.insert(0, str(REPO / "product_pipeline" / "src"))

from product_pipeline import run_game as rg
from product_pipeline.associate_global import associate_global_tracks, build_alignment_plan
from product_pipeline.calibrate_field import (
    load_calibration_points_payload,
    load_field_spec,
    solve_field_calibration,
)
from product_pipeline.field_map_export import (
    build_field_map_timeline,
    export_field_map_overlay,
    filter_field_map_timeline,
)
from product_pipeline.metric_projection import (
    build_projection_support_reference,
    make_image_point_transform,
    project_detections_to_field,
)
from product_pipeline.pipeline_constants import (
    FIELD_MAP_POLISHED_TRUST_STATES,
    PROJECTION_QUALITY_EXACT,
)

CAL = REPO / "product_pipeline" / "calibration" / "calibration_b_fisheye_10pt.yaml"
INTR = REPO / "product_pipeline" / "calibration" / "camera_intrinsics_fisheye_runtime_b.json"
FIELD = REPO / "product_pipeline" / "calibration" / "field_37_25x27_75.yaml"
RUN = REPO / "output" / "game4_prokick_90s"
OUT = REPO / "output" / "calibration_b_profile_minimap"
N_FRAMES = 300  # ~10s @ 30fps


def _slice(det: dict, n: int) -> dict:
    out = copy.deepcopy(det)
    out["frames"] = out.get("frames", [])[:n]
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    field_spec = load_field_spec(FIELD)

    # --- Faithful runtime projection resolution (same path as run_game) ---
    proj = rg._resolve_projection_config(
        CAL, undistort_mode="fisheye", intrinsics_json=INTR, fisheye_balance=0.0
    )
    mode = str(proj["mode"])
    camera_intrinsics = proj["camera_intrinsics"]
    print(f"[resolver] mode={mode}  cameras={list(camera_intrinsics.keys())}")

    calib = solve_field_calibration(CAL, FIELD)
    left_h = np.asarray(calib["left_camera"]["homography_img_to_field"], dtype=np.float64)
    right_h = np.asarray(calib["right_camera"]["homography_img_to_field"], dtype=np.float64)
    left_rmse = float(calib["left_camera"]["reprojection_rmse_m"])
    right_rmse = float(calib["right_camera"]["reprojection_rmse_m"])
    print(f"[solve] left RMSE={left_rmse:.3f}m  right RMSE={right_rmse:.3f}m")

    payload = load_calibration_points_payload(CAL)
    transforms = {
        k: make_image_point_transform(mode, camera_intrinsics.get(k), fisheye_balance=proj.get("fisheye_balance"))
        for k in ("left_camera", "right_camera")
    }
    support_ref = build_projection_support_reference(
        payload, image_point_transforms_by_camera=transforms, undistort_mode=mode
    )

    left = _slice(json.load(open(RUN / "detections_left_tracks.json")), N_FRAMES)
    right = _slice(json.load(open(RUN / "detections_right_tracks.json")), N_FRAMES)

    project_detections_to_field(
        left, left_h, field_spec, clamp=True,
        support_reference=support_ref.get("left_camera"),
        image_point_transform=transforms.get("left_camera"),
    )
    project_detections_to_field(
        right, right_h, field_spec, clamp=True,
        support_reference=support_ref.get("right_camera"),
        image_point_transform=transforms.get("right_camera"),
    )

    # Support summary for this window (B)
    def support_counts(det: dict) -> dict:
        c = {"exact": 0, "degraded": 0, "unsupported": 0, "total": 0}
        for fr in det["frames"]:
            for tr in fr.get("tracks", []):
                if tr.get("class_name") != "person":
                    continue
                c["total"] += 1
                c[str(tr.get("projection_quality", "unsupported"))] = c.get(str(tr.get("projection_quality", "unsupported")), 0) + 1
        return c

    sup = {"left": support_counts(left), "right": support_counts(right)}

    alignment = build_alignment_plan(
        left_frame_count=len(left["frames"]),
        right_frame_count=len(right["frames"]),
        right_offset_frames=0,
    )
    association = associate_global_tracks(
        left_detections=left, right_detections=right, alignment=alignment,
        distance_threshold_m=1.8, min_matches=3,
    )
    fps = float(left.get("video_meta", {}).get("fps", 30.0) or 30.0)
    timeline = build_field_map_timeline(
        global_timeline=association["timeline"],
        camera_rmse_m={"left": left_rmse, "right": right_rmse},
    )
    polished = filter_field_map_timeline(
        timeline, {PROJECTION_QUALITY_EXACT},
        allowed_trust_states=set(FIELD_MAP_POLISHED_TRUST_STATES),
    )

    mp4 = OUT / "field_map_b.mp4"
    export_field_map_overlay(
        polished, field_spec, mp4, fps=fps,
        trail_frames=30, pixels_per_meter=28.0,
        display_hold_frames=3, display_fade_frames=5,
        allowed_trust_states=set(FIELD_MAP_POLISHED_TRUST_STATES),
    )

    # Grab a representative frame -> PNG
    png = OUT / "field_map_b_frame.png"
    cap = cv2.VideoCapture(str(mp4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total // 2))
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if ok:
        cv2.imwrite(str(png), frame)

    (OUT / "support_summary.json").write_text(json.dumps({
        "window_frames": N_FRAMES,
        "left_rmse_m": left_rmse, "right_rmse_m": right_rmse,
        "support": sup,
        "outputs": {"mp4": str(mp4), "png": str(png) if ok else None},
    }, indent=2))

    def pct(c, k):
        return 100.0 * c[k] / c["total"] if c["total"] else 0.0
    print(f"\n[support] left  exact={pct(sup['left'],'exact'):.1f}%  unsupported={pct(sup['left'],'unsupported'):.1f}%  (n={sup['left']['total']})")
    print(f"[support] right exact={pct(sup['right'],'exact'):.1f}%  unsupported={pct(sup['right'],'unsupported'):.1f}%  (n={sup['right']['total']})")
    print(f"[minimap] mp4 -> {mp4}")
    print(f"[minimap] png -> {png if ok else 'FAILED to grab frame'}")


if __name__ == "__main__":
    main()
