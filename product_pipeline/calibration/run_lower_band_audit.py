"""Standalone lower-band projection audit runner.

Reads lower_band_truth_pack_filled.yaml, which has per-camera null uvs for
cones not visible in that camera. The upstream projection_audit.load_marker_payload
rejects null uvs, so this runner filters per-camera before calling audit internals.

Usage:
    python product_pipeline/calibration/run_lower_band_audit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent.parent
SRC = REPO_ROOT / "product_pipeline" / "src"
sys.path.insert(0, str(SRC))

from product_pipeline.calibrate_field import (
    load_calibration_points_payload,
    load_field_spec,
    solve_field_calibration,
)
from product_pipeline.io_models import now_utc_iso
from product_pipeline.metric_projection import (
    build_projection_support_reference,
    parse_camera_intrinsics,
)
from product_pipeline.projection_audit import (
    _audit_camera_markers,
    _draw_camera_overlay,
    _draw_field_projection_audit,
    _undistort_image,
    _write_image,
    _write_json,
)

CALIBRATION = HERE / "calibration_undistorted_8pt.yaml"
FIELD_SPEC = HERE / "field_37_25x27_75.yaml"
CAMERA_INTRINSICS = HERE / "camera_intrinsics.json"
TRUTH_PACK = HERE / "lower_band_truth_pack_filled.yaml"
LEFT_FRAME = HERE / "cam0_marking_frame.png"
RIGHT_FRAME = HERE / "cam1_marking_frame.png"
OUT_DIR = REPO_ROOT / "product_pipeline" / "output" / "lower_band_projection_audit_8pt"
PROJECTION_MODE = "undistorted_runtime_space"


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _parse_uv(value) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return [float(value[0]), float(value[1])]
    return None


def _percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    arr = sorted(vals)
    idx = (len(arr) - 1) * pct / 100.0
    lo, hi = int(idx), min(int(idx) + 1, len(arr) - 1)
    return arr[lo] + (arr[hi] - arr[lo]) * (idx - lo)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pack = _load_yaml(TRUTH_PACK)
    raw_markers = pack.get("markers", [])
    field_spec = load_field_spec(FIELD_SPEC)
    calibration_payload = load_calibration_points_payload(CALIBRATION)
    intrinsics_raw = _load_yaml(CAMERA_INTRINSICS)
    calibration = solve_field_calibration(CALIBRATION, FIELD_SPEC)
    support_reference = build_projection_support_reference(
        calibration_payload,
        camera_intrinsics_by_camera=intrinsics_raw,
        undistort=(PROJECTION_MODE == "undistorted_runtime_space"),
    )

    left_image_raw = cv2.imread(str(LEFT_FRAME))
    right_image_raw = cv2.imread(str(RIGHT_FRAME))
    left_intrinsics = intrinsics_raw.get("left_camera")
    right_intrinsics = intrinsics_raw.get("right_camera")
    left_image = _undistort_image(left_image_raw, left_intrinsics)
    right_image = _undistort_image(right_image_raw, right_intrinsics)

    # Filter per-camera: only include markers with a valid uv for that camera.
    # The audit function expects both left_uv and right_uv to be filled lists;
    # we supply the valid uv for both keys so the internals don't crash,
    # but only consume the relevant camera's audit result.
    left_markers: list[dict] = []
    right_markers: list[dict] = []
    for row in raw_markers:
        mid = str(row.get("marker_id") or row.get("cone_id") or "")
        fxy = row.get("field_xy_m")
        left_uv = _parse_uv(row.get("left_uv"))
        right_uv = _parse_uv(row.get("right_uv"))
        if left_uv is not None:
            left_markers.append({"marker_id": mid, "field_xy_m": fxy,
                                  "left_uv": left_uv, "right_uv": left_uv})
        if right_uv is not None:
            right_markers.append({"marker_id": mid, "field_xy_m": fxy,
                                   "left_uv": right_uv, "right_uv": right_uv})

    left_h = np.asarray(calibration["left_camera"]["homography_img_to_field"], dtype=np.float64)
    right_h = np.asarray(calibration["right_camera"]["homography_img_to_field"], dtype=np.float64)

    left_audit = _audit_camera_markers(
        camera_id="left",
        markers=left_markers,
        homography_img_to_field=left_h,
        field_spec=field_spec,
        support_reference=support_reference.get("left_camera"),
        camera_intrinsics=left_intrinsics,
        projection_mode=PROJECTION_MODE,
    )
    right_audit = _audit_camera_markers(
        camera_id="right",
        markers=right_markers,
        homography_img_to_field=right_h,
        field_spec=field_spec,
        support_reference=support_reference.get("right_camera"),
        camera_intrinsics=right_intrinsics,
        projection_mode=PROJECTION_MODE,
    )

    left_overlay = _draw_camera_overlay(
        left_image, left_audit["markers"], "Left Lower-Band Audit (8pt)", show_reprojection=True)
    right_overlay = _draw_camera_overlay(
        right_image, right_audit["markers"], "Right Lower-Band Audit (8pt)", show_reprojection=True)
    field_overlay = _draw_field_projection_audit(field_spec, left_audit["markers"], right_audit["markers"])

    _write_image(OUT_DIR / "left_lower_band_audit.png", left_overlay)
    _write_image(OUT_DIR / "right_lower_band_audit.png", right_overlay)
    _write_image(OUT_DIR / "field_lower_band_audit.png", field_overlay)

    def _band_errors(audit_result: dict, band: str = "far_lower_band") -> list[float]:
        return [r["field_error_m"] for r in audit_result["markers"] if r.get("depth_band") == band]

    def _signed(audit_result: dict, axis: str, band: str = "far_lower_band") -> list[float]:
        key = f"signed_{axis}_error_m"
        return [r[key] for r in audit_result["markers"] if r.get("depth_band") == band]

    left_errors = _band_errors(left_audit)
    right_errors = _band_errors(right_audit)
    all_errors = left_errors + right_errors

    report = {
        "created_at_utc": now_utc_iso(),
        "calibration": str(CALIBRATION),
        "truth_pack": str(TRUTH_PACK),
        "projection_mode": PROJECTION_MODE,
        "lower_band_summary": {
            "left_camera": {
                "markers_audited": len(left_markers),
                "lower_band_errors": left_errors,
                "median_error_m": _percentile(left_errors, 50),
                "p90_error_m": _percentile(left_errors, 90),
                "signed_x_bias_m": (lambda v: sum(v) / len(v) if v else None)(_signed(left_audit, "x")),
                "signed_y_bias_m": (lambda v: sum(v) / len(v) if v else None)(_signed(left_audit, "y")),
                "marker_rows": left_audit["markers"],
            },
            "right_camera": {
                "markers_audited": len(right_markers),
                "lower_band_errors": right_errors,
                "median_error_m": _percentile(right_errors, 50),
                "p90_error_m": _percentile(right_errors, 90),
                "signed_x_bias_m": (lambda v: sum(v) / len(v) if v else None)(_signed(right_audit, "x")),
                "signed_y_bias_m": (lambda v: sum(v) / len(v) if v else None)(_signed(right_audit, "y")),
                "marker_rows": right_audit["markers"],
            },
            "combined": {
                "total_lower_band_points": len(all_errors),
                "median_error_m": _percentile(all_errors, 50),
                "p90_error_m": _percentile(all_errors, 90),
            },
        },
        "outputs": {
            "left_overlay": str(OUT_DIR / "left_lower_band_audit.png"),
            "right_overlay": str(OUT_DIR / "right_lower_band_audit.png"),
            "field_overlay": str(OUT_DIR / "field_lower_band_audit.png"),
            "report_json": str(OUT_DIR / "lower_band_audit_report.json"),
        },
    }

    _write_json(OUT_DIR / "lower_band_audit_report.json", report)

    # Console summary
    lb = report["lower_band_summary"]
    print("\n=== Lower-Band Projection Audit — 8pt calibration ===")
    def _fmt(v) -> str:
        return f"{v:.3f}" if v is not None else "n/a"

    print(f"  Left camera  ({len(left_markers)} markers): "
          f"median={_fmt(lb['left_camera']['median_error_m'])}m  "
          f"p90={_fmt(lb['left_camera']['p90_error_m'])}m  "
          f"x_bias={_fmt(lb['left_camera']['signed_x_bias_m'])}m  "
          f"y_bias={_fmt(lb['left_camera']['signed_y_bias_m'])}m")
    print(f"  Right camera ({len(right_markers)} markers): "
          f"median={_fmt(lb['right_camera']['median_error_m'])}m  "
          f"p90={_fmt(lb['right_camera']['p90_error_m'])}m  "
          f"x_bias={_fmt(lb['right_camera']['signed_x_bias_m'])}m  "
          f"y_bias={_fmt(lb['right_camera']['signed_y_bias_m'])}m")
    print(f"  Combined     ({lb['combined']['total_lower_band_points']} pts): "
          f"median={_fmt(lb['combined']['median_error_m'])}m  "
          f"p90={_fmt(lb['combined']['p90_error_m'])}m")
    print(f"\n  Overlays → {OUT_DIR}")
    print(f"  Report   → {OUT_DIR / 'lower_band_audit_report.json'}")

    # Promotion verdict
    combined_median = lb["combined"]["median_error_m"]
    combined_p90 = lb["combined"]["p90_error_m"]
    print("\n--- Promotion verdict ---")
    if combined_median is not None and combined_median < 1.5 and combined_p90 is not None and combined_p90 < 3.0:
        print("  PASS  Lower-band errors within acceptable range. Worth running model-mode runtime comparison.")
    else:
        print("  NO-PROMOTE  Lower-band errors exceed threshold. Current 8pt calibration has weak lower-band support.")
    print()


if __name__ == "__main__":
    main()
