"""Lower-band projection audit for the NEW-POSE candidate calibration.

Why this exists (and why run_lower_band_audit.py cannot be reused as-is):
  * run_lower_band_audit.py audits the 8pt pinhole calibration against
    lower_band_truth_pack_filled.yaml. That truth pack was clicked on the
    OLD camera pose (2026-05-31). The newpose calibration was solved on the
    CURRENT pose (Markings-2 frame, 2026-06-04). The camera rotated between
    the two captures, so the same field point lands at very different pixels
    (e.g. field (0, 27.75): old truth-pack u,v=[577,688] vs newpose click
    u,v=[3,878]). Feeding old-pose truth uvs through the newpose homography
    would measure the pose shift, not calibration quality.
  * The newpose calibration is also a *pre-solved* fisheye-space homography,
    not an 8pt-style YAML that solve_field_calibration() can consume.

What this audit does instead:
  Reconstructs the newpose projection from first principles using the exact
  runtime transforms (metric_projection.make_image_point_transform +
  project_point_to_field), then reports lower-band error and the promotion
  gate. It auto-detects whether the clicked points are raw or already
  undistorted by checking which reproduces the calibration's reported error.

IMPORTANT CAVEAT: the only current-pose lower-band markers available are the
points the homography was FIT on (point_count == inlier_count == 7). These
errors are therefore IN-SAMPLE. Passing the gate here is necessary but not
sufficient; a held-out current-pose lower-band check does not yet exist.

Usage:
    python product_pipeline/calibration/run_newpose_lower_band_audit.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent.parent
SRC = REPO_ROOT / "product_pipeline" / "src"
sys.path.insert(0, str(SRC))

from product_pipeline.io_models import now_utc_iso
from product_pipeline.metric_projection import (
    make_image_point_transform,
    project_point_to_field,
    transform_point,
)

# cam0 -> left camera intrinsics, cam1 -> right camera intrinsics.
CAMERAS = {
    "cam0": {
        "calib": HERE / "calibration_newpose_cam0.json",
        "intrinsics_key": "left_camera",
    },
    "cam1": {
        "calib": HERE / "calibration_newpose_cam1.json",
        "intrinsics_key": "right_camera",
    },
}
INTRINSICS_PATH = HERE / "camera_intrinsics_fisheye_checkerboard_runtime.json"
OUT_DIR = REPO_ROOT / "product_pipeline" / "output" / "newpose_lower_band_audit"

LOWER_BAND_W_MIN_M = 20.0  # near-touchline band, matches newpose lower_band_definition
GATE_MEDIAN_M = 1.5
GATE_P90_M = 3.0


def _load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _load_points(path: Path) -> dict[str, tuple[float, float]]:
    """Return {id: (a, b)} from a 3-col csv (id, x, y) regardless of header names."""
    out: dict[str, tuple[float, float]] = {}
    with open(path) as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for row in reader:
            if len(row) < 3:
                continue
            out[row[0]] = (float(row[1]), float(row[2]))
    return out


def _percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    arr = sorted(vals)
    idx = (len(arr) - 1) * pct / 100.0
    lo, hi = int(idx), min(int(idx) + 1, len(arr) - 1)
    return arr[lo] + (arr[hi] - arr[lo]) * (idx - lo)


def _audit_camera(cam_id: str, cfg: dict, intrinsics_all: dict) -> dict:
    calib = _load_json(cfg["calib"])
    H = np.asarray(calib["homography_image_to_field"], dtype=np.float64)
    fisheye_balance = float(calib.get("fisheye_balance", 0.0))

    cam_intr = intrinsics_all["cameras"][cfg["intrinsics_key"]]
    transform = make_image_point_transform(
        "fisheye", cam_intr, fisheye_balance=fisheye_balance
    )

    clicked = _load_points(HERE / Path(calib["clicked_points_path"]).name)
    world = _load_points(HERE / Path(calib["world_points_path"]).name)
    ids = [k for k in clicked if k in world]

    # Two candidate interpretations of the clicked coordinates.
    rows_raw: list[dict] = []   # clicks are RAW -> undistort -> H
    rows_und: list[dict] = []  # clicks already undistorted -> H directly
    for pid in ids:
        u, v = clicked[pid]
        wx, wy = world[pid]

        ux, uy = transform_point((u, v), transform)
        px_raw, py_raw = project_point_to_field((ux, uy), H)
        px_und, py_und = project_point_to_field((u, v), H)

        err_raw = float(np.hypot(px_raw - wx, py_raw - wy))
        err_und = float(np.hypot(px_und - wx, py_und - wy))
        rows_raw.append({"id": pid, "world_m": [wx, wy], "proj_m": [px_raw, py_raw],
                         "error_m": err_raw, "W_m": wy})
        rows_und.append({"id": pid, "world_m": [wx, wy], "proj_m": [px_und, py_und],
                         "error_m": err_und, "W_m": wy})

    mean_raw = float(np.mean([r["error_m"] for r in rows_raw])) if rows_raw else float("inf")
    mean_und = float(np.mean([r["error_m"] for r in rows_und])) if rows_und else float("inf")

    # Pick the interpretation that reproduces the calibration's reported mean error.
    reported_mean = float(calib.get("mean_error_m", float("nan")))
    if abs(mean_raw - reported_mean) <= abs(mean_und - reported_mean):
        mode, rows, recomputed_mean = "raw_then_undistort", rows_raw, mean_raw
    else:
        mode, rows, recomputed_mean = "clicks_already_undistorted", rows_und, mean_und

    lower = [r for r in rows if r["W_m"] >= LOWER_BAND_W_MIN_M]
    lower_errs = [r["error_m"] for r in lower]
    return {
        "camera": cam_id,
        "clicked_points_interpretation": mode,
        "reported_mean_error_m": reported_mean,
        "recomputed_mean_error_m": recomputed_mean,
        "reproduces_reported": abs(recomputed_mean - reported_mean) < 0.05,
        "n_points": len(rows),
        "n_lower_band": len(lower),
        "lower_band_errors_m": lower_errs,
        "lower_band_median_m": _percentile(lower_errs, 50),
        "lower_band_p90_m": _percentile(lower_errs, 90),
        "lower_band_max_m": max(lower_errs) if lower_errs else None,
        "rows": rows,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    intrinsics_all = _load_json(INTRINSICS_PATH)

    cam_audits = {cid: _audit_camera(cid, cfg, intrinsics_all)
                  for cid, cfg in CAMERAS.items()}

    combined_lower = [e for a in cam_audits.values() for e in a["lower_band_errors_m"]]
    combined_median = _percentile(combined_lower, 50)
    combined_p90 = _percentile(combined_lower, 90)

    passes = (
        combined_median is not None and combined_median < GATE_MEDIAN_M
        and combined_p90 is not None and combined_p90 < GATE_P90_M
    )

    report = {
        "created_at_utc": now_utc_iso(),
        "calibration": "newpose candidate (cam0/cam1), fisheye-undistorted space",
        "intrinsics": str(INTRINSICS_PATH.relative_to(REPO_ROOT)),
        "gate": {"median_lt_m": GATE_MEDIAN_M, "p90_lt_m": GATE_P90_M},
        "validation_kind": "IN-SAMPLE (homography fit points; no held-out current-pose truth exists)",
        "lower_band_definition": f"W >= {LOWER_BAND_W_MIN_M} m (near touchline)",
        "per_camera": cam_audits,
        "combined": {
            "n_lower_band_points": len(combined_lower),
            "median_error_m": combined_median,
            "p90_error_m": combined_p90,
        },
        "promotion_gate_pass": passes,
    }
    out_json = OUT_DIR / "newpose_lower_band_audit_report.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    def _fmt(v) -> str:
        return f"{v:.3f}" if v is not None else "n/a"

    print("\n=== Lower-Band Projection Audit — NEWPOSE candidate (current pose) ===")
    for cid, a in cam_audits.items():
        ok = "OK" if a["reproduces_reported"] else "MISMATCH"
        print(f"  [{cid}] interp={a['clicked_points_interpretation']}  "
              f"reproduce_reported={ok} "
              f"(reported {a['reported_mean_error_m']:.3f} vs recomputed {a['recomputed_mean_error_m']:.3f})")
        print(f"        lower-band ({a['n_lower_band']} pts): "
              f"median={_fmt(a['lower_band_median_m'])}m  "
              f"p90={_fmt(a['lower_band_p90_m'])}m  "
              f"max={_fmt(a['lower_band_max_m'])}m")
    print(f"\n  Combined lower-band ({len(combined_lower)} pts): "
          f"median={_fmt(combined_median)}m  p90={_fmt(combined_p90)}m")
    print(f"  Report -> {out_json.relative_to(REPO_ROOT)}")

    print("\n--- Promotion verdict ---")
    if passes:
        print(f"  PASS (gate: median<{GATE_MEDIAN_M}m, p90<{GATE_P90_M}m)")
    else:
        print(f"  NO-PROMOTE (gate: median<{GATE_MEDIAN_M}m, p90<{GATE_P90_M}m)")
    print("  CAVEAT: errors are IN-SAMPLE (homography fit points). A held-out")
    print("  current-pose lower-band truth pack does not yet exist; the old")
    print("  truth pack is in a different camera pose and cannot validate this.")
    print()


if __name__ == "__main__":
    main()
