"""Rebuild and audit an old-pose calibration candidate for game4.

This script is intentionally additive: it does not promote or modify runtime
profiles. It reconstructs an old camera-pose homography from January marking
frames, transforms raw clicks through the checkerboard fisheye intrinsics, and
audits the resulting projection against saved game4 tracks.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "product_pipeline" / "src"))

from product_pipeline.metric_projection import (  # noqa: E402
    classify_projection_support,
    make_image_point_transform,
    project_point_to_field,
    transform_point,
)

CAL_DIR = REPO / "product_pipeline" / "calibration"
RUN_DIR = REPO / "output" / "game4_prokick_90s"
OUT_DIR = REPO / "output" / "oldpose_rebuilt_calibration"

FIELD_LENGTH_M = 37.25
FIELD_WIDTH_M = 27.75
RANSAC_THRESHOLD_M = 0.75
TRUSTED_GRID_ROWS_BY_CAMERA = {
    # The dense old raw grid contains visibly corrupt lower rows. Keep the rows
    # that are internally consistent, then force the near-band coverage through
    # the user touchline anchors below.
    "left_camera": {0.0, 5.0, 10.0},
    "right_camera": {0.0, 5.0},
}


# Clicks pasted from the old-pose January click session. The intermediate
# touchline clicks were along stripe/patch edges; assign L values in 2m steps
# moving away from the visible near corner.
OLD_TOUCHLINE_CLICKS: dict[str, list[dict[str, float | str]]] = {
    "left_camera": [
        {"id": "user_corner_L0_W0", "L": 0.0, "W": 0.0, "u": 688.0, "v": 332.0},
        {"id": "user_corner_L37_25_W0", "L": 37.25, "W": 0.0, "u": 1723.0, "v": 290.0},
        {"id": "user_touch_L0_W27_75", "L": 0.0, "W": 27.75, "u": 0.0, "v": 858.0},
        {"id": "user_touch_L2_W27_75", "L": 2.0, "W": 27.75, "u": 13.0, "v": 902.0},
        {"id": "user_touch_L4_W27_75", "L": 4.0, "W": 27.75, "u": 41.0, "v": 940.0},
        {"id": "user_touch_L6_W27_75", "L": 6.0, "W": 27.75, "u": 86.0, "v": 983.0},
        {"id": "user_touch_L8_W27_75", "L": 8.0, "W": 27.75, "u": 145.0, "v": 1042.0},
    ],
    "right_camera": [
        {"id": "user_touch_L28_W27_75", "L": 28.0, "W": 27.75, "u": 1747.0, "v": 1036.0},
        {"id": "user_touch_L30_W27_75", "L": 30.0, "W": 27.75, "u": 1812.0, "v": 966.0},
        {"id": "user_touch_L32_W27_75", "L": 32.0, "W": 27.75, "u": 1855.0, "v": 917.0},
        {"id": "user_touch_L34_W27_75", "L": 34.0, "W": 27.75, "u": 1893.0, "v": 872.0},
        {"id": "user_touch_L36_W27_75", "L": 36.0, "W": 27.75, "u": 1911.0, "v": 850.0},
        {"id": "user_corner_L37_25_W27_75", "L": 37.25, "W": 27.75, "u": 1919.0, "v": 799.0},
        {"id": "user_corner_L0_W0", "L": 0.0, "W": 0.0, "u": 173.0, "v": 300.0},
        {"id": "user_corner_L37_25_W0", "L": 37.25, "W": 0.0, "u": 1217.0, "v": 312.0},
    ],
}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def _camera_short(camera_key: str) -> str:
    return "cam0" if camera_key == "left_camera" else "cam1"


def _grid_file(camera_key: str) -> Path:
    return CAL_DIR / ("grid_clicks_left.json" if camera_key == "left_camera" else "grid_clicks_right.json")


def _det_file(camera_key: str) -> Path:
    return RUN_DIR / ("detections_left_tracks.json" if camera_key == "left_camera" else "detections_right_tracks.json")


def load_intrinsics() -> dict[str, Any]:
    return load_json(CAL_DIR / "camera_intrinsics_fisheye_checkerboard_runtime.json")["cameras"]


def raw_grid_anchors(camera_key: str) -> list[dict[str, Any]]:
    data = load_json(_grid_file(camera_key))
    anchors: list[dict[str, Any]] = []
    for row in data["clicks"]:
        if row.get("status") != "clicked":
            continue
        L = float(row["l_m"])
        W = float(row["w_m"])
        if W not in TRUSTED_GRID_ROWS_BY_CAMERA[camera_key]:
            continue
        anchors.append(
            {
                "id": f"grid_L{L:g}_W{W:g}",
                "source": "grid_clicks_raw",
                "L": L,
                "W": W,
                "u": float(row["u"]),
                "v": float(row["v"]),
            }
        )
    return anchors


def all_candidate_anchors(camera_key: str) -> list[dict[str, Any]]:
    anchors = raw_grid_anchors(camera_key)
    for row in OLD_TOUCHLINE_CLICKS[camera_key]:
        anchors.append({**row, "source": "user_oldpose_touchline"})
    return anchors


def transform_anchors(camera_key: str, anchors: list[dict[str, Any]], intrinsics: dict[str, Any]) -> list[dict[str, Any]]:
    transform = make_image_point_transform("fisheye", intrinsics[camera_key], fisheye_balance=0.0)
    out: list[dict[str, Any]] = []
    for row in anchors:
        und_u, und_v = transform_point((float(row["u"]), float(row["v"])), transform)
        out.append({**row, "undistorted_u": und_u, "undistorted_v": und_v})
    return out


def solve_camera(camera_key: str, anchors: list[dict[str, Any]]) -> dict[str, Any]:
    image_points = np.asarray([[row["undistorted_u"], row["undistorted_v"]] for row in anchors], dtype=np.float32)
    field_points = np.asarray([[row["L"], row["W"]] for row in anchors], dtype=np.float32)
    H, mask = cv2.findHomography(image_points, field_points, cv2.RANSAC, RANSAC_THRESHOLD_M)
    if H is None:
        raise RuntimeError(f"failed to solve homography for {camera_key}")
    projected = cv2.perspectiveTransform(image_points.reshape(-1, 1, 2), H).reshape(-1, 2)
    errors = np.linalg.norm(projected - field_points, axis=1)
    inlier_mask = mask.reshape(-1).astype(bool) if mask is not None else np.ones(len(anchors), dtype=bool)

    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(anchors):
        rows.append(
            {
                **row,
                "projected_L": float(projected[idx, 0]),
                "projected_W": float(projected[idx, 1]),
                "error_m": float(errors[idx]),
                "is_inlier": bool(inlier_mask[idx]),
            }
        )
    inlier_errors = errors[inlier_mask]
    lower_errors = np.asarray(
        [r["error_m"] for r in rows if r["is_inlier"] and float(r["W"]) >= 20.0],
        dtype=np.float64,
    )
    metrics = {
        "point_count": int(len(rows)),
        "inlier_count": int(np.sum(inlier_mask)),
        "outlier_count": int(len(rows) - np.sum(inlier_mask)),
        "mean_error_m": float(np.mean(inlier_errors)) if len(inlier_errors) else None,
        "rmse_m": float(np.sqrt(np.mean(np.square(inlier_errors)))) if len(inlier_errors) else None,
        "median_error_m": float(np.median(inlier_errors)) if len(inlier_errors) else None,
        "max_error_m": float(np.max(inlier_errors)) if len(inlier_errors) else None,
        "lower_band_mean_error_m": float(np.mean(lower_errors)) if len(lower_errors) else None,
        "lower_band_max_error_m": float(np.max(lower_errors)) if len(lower_errors) else None,
        "ransac_threshold_m": RANSAC_THRESHOLD_M,
    }
    return {
        "camera_key": camera_key,
        "homography_img_to_field": H.tolist(),
        "metrics": metrics,
        "anchors": rows,
    }


def point_in_field(xy: tuple[float, float]) -> bool:
    x, y = xy
    return 0.0 <= x <= FIELD_LENGTH_M and 0.0 <= y <= FIELD_WIDTH_M


def clamp_xy(xy: tuple[float, float]) -> tuple[float, float]:
    x, y = xy
    return min(max(x, 0.0), FIELD_LENGTH_M), min(max(y, 0.0), FIELD_WIDTH_M)


def support_reference(solution: dict[str, Any]) -> dict[str, Any]:
    inlier_points = np.asarray(
        [
            [row["undistorted_u"], row["undistorted_v"]]
            for row in solution["anchors"]
            if row["is_inlier"]
        ],
        dtype=np.float32,
    )
    return {
        "hull_px": cv2.convexHull(inlier_points.reshape(-1, 1, 2)),
        "max_anchor_y_px": float(np.max(inlier_points[:, 1])),
        "min_anchor_y_px": float(np.min(inlier_points[:, 1])),
        "coordinate_space": "fisheye_undistorted_balance_0.000",
    }


def audit_projection(camera_key: str, solution: dict[str, Any], intrinsics: dict[str, Any]) -> dict[str, Any]:
    detections = load_json(_det_file(camera_key))
    transform = make_image_point_transform("fisheye", intrinsics[camera_key], fisheye_balance=0.0)
    H = np.asarray(solution["homography_img_to_field"], dtype=np.float64)
    support_ref = support_reference(solution)
    by_track: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    total = 0
    out_of_field = 0
    clamped = 0
    support_counts: Counter[str] = Counter()
    old_support_counts: Counter[str] = Counter()
    old_clamped = 0
    old_total = 0

    for frame in detections["frames"]:
        idx = int(frame["frame_index"])
        for track in frame.get("tracks", []):
            if track.get("class_name") != "person" or int(track.get("local_track_id", -1)) < 0:
                continue
            bc = track.get("bottom_center_px")
            if not bc:
                continue
            total += 1
            px, py = transform_point((float(bc[0]), float(bc[1])), transform)
            field_unclamped = project_point_to_field((px, py), H)
            field_clamped = clamp_xy(field_unclamped)
            support = classify_projection_support((px, py), support_ref)
            support_counts[str(support["projection_quality"])] += 1
            if not point_in_field(field_unclamped):
                out_of_field += 1
            if math.hypot(field_unclamped[0] - field_clamped[0], field_unclamped[1] - field_clamped[1]) > 0.05:
                clamped += 1

            old_xy = track.get("field_xy_m")
            old_un = track.get("field_xy_m_unclamped") or old_xy
            if old_xy and old_un:
                old_total += 1
                old_support_counts[str(track.get("projection_quality") or "unknown")] += 1
                if math.hypot(float(old_xy[0]) - float(old_un[0]), float(old_xy[1]) - float(old_un[1])) > 0.05:
                    old_clamped += 1

            by_track[int(track["local_track_id"])].append(
                (
                    idx,
                    {
                        "bottom_center_px": [float(bc[0]), float(bc[1])],
                        "new_xy_unclamped": [float(field_unclamped[0]), float(field_unclamped[1])],
                        "new_xy": [float(field_clamped[0]), float(field_clamped[1])],
                        "new_quality": str(support["projection_quality"]),
                        "old_xy": [float(old_xy[0]), float(old_xy[1])] if old_xy else None,
                    },
                )
            )

    def jump_stats(key: str) -> dict[str, Any]:
        jumps: list[dict[str, Any]] = []
        all_steps: list[float] = []
        for tid, seq in by_track.items():
            seq.sort(key=lambda x: x[0])
            for (i0, p0), (i1, p1) in zip(seq, seq[1:]):
                if i1 - i0 != 1:
                    continue
                xy0 = p0.get(key)
                xy1 = p1.get(key)
                if not xy0 or not xy1:
                    continue
                dist_m = math.hypot(float(xy1[0]) - float(xy0[0]), float(xy1[1]) - float(xy0[1]))
                all_steps.append(dist_m)
                if dist_m >= 0.6:
                    bc0 = p0["bottom_center_px"]
                    bc1 = p1["bottom_center_px"]
                    pixel_step = math.hypot(float(bc1[0]) - float(bc0[0]), float(bc1[1]) - float(bc0[1]))
                    jumps.append(
                        {
                            "local_track_id": int(tid),
                            "frame": int(i1),
                            "field_step_m": float(dist_m),
                            "pixel_step_px": float(pixel_step),
                            "xy0": xy0,
                            "xy1": xy1,
                            "quality1": p1.get("new_quality"),
                        }
                    )
        arr = np.asarray(all_steps, dtype=np.float64)
        return {
            "step_count": int(len(all_steps)),
            "median_step_m": float(np.median(arr)) if len(arr) else None,
            "p90_step_m": float(np.percentile(arr, 90)) if len(arr) else None,
            "p99_step_m": float(np.percentile(arr, 99)) if len(arr) else None,
            "jump_ge_0_6m": int(len(jumps)),
            "jump_ge_5m": int(sum(1 for row in jumps if float(row["field_step_m"]) >= 5.0)),
            "small_pixel_big_field_jumps": int(
                sum(
                    1
                    for row in jumps
                    if float(row["field_step_m"]) >= 5.0 and float(row["pixel_step_px"]) <= 5.0
                )
            ),
            "largest_jumps": sorted(jumps, key=lambda row: float(row["field_step_m"]), reverse=True)[:20],
        }

    return {
        "camera_key": camera_key,
        "tracked_person_observations": int(total),
        "new_projection": {
            "out_of_field_count": int(out_of_field),
            "out_of_field_pct": 100.0 * out_of_field / total if total else None,
            "clamped_count": int(clamped),
            "clamped_pct": 100.0 * clamped / total if total else None,
            "support_counts": dict(support_counts),
            "jump_stats_unclamped": jump_stats("new_xy_unclamped"),
            "jump_stats_clamped": jump_stats("new_xy"),
        },
        "old_projection_from_saved_tracks": {
            "tracked_observations_with_old_xy": int(old_total),
            "clamped_count": int(old_clamped),
            "clamped_pct": 100.0 * old_clamped / old_total if old_total else None,
            "support_counts": dict(old_support_counts),
            "jump_stats_clamped": jump_stats("old_xy"),
        },
    }


def write_solution_artifacts(solutions: dict[str, dict[str, Any]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    yaml_payload: dict[str, Any] = {
        "field": {"length_m": FIELD_LENGTH_M, "width_m": FIELD_WIDTH_M},
        "coordinate_space": "fisheye_undistorted_balance_0.000",
        "image_points_space": "fisheye_undistorted_balance_0.000",
        "runtime_input_space": "raw_image_space",
        "detection_transform_before_homography": "fisheye",
        "intrinsics_reference": "product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json",
        "undistort_mode": "fisheye",
        "fisheye_balance": 0.0,
        "source_note": "CANDIDATE old-pose rebuild from January grid clicks plus user near-touchline clicks; not promoted.",
    }

    for camera_key, solution in solutions.items():
        inliers = [row for row in solution["anchors"] if row["is_inlier"]]
        yaml_payload[camera_key] = {
            "image_size_px": {"width_px": 1920, "height_px": 1080},
            "coordinate_space": "fisheye_undistorted_balance_0.000",
            "undistort_mode": "fisheye",
            "fisheye_balance": 0.0,
            "intrinsics_reference": "product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json",
            "cone_ids": [str(row["id"]) for row in inliers],
            "image_points": [[float(row["undistorted_u"]), float(row["undistorted_v"])] for row in inliers],
            "field_points_m": [[float(row["L"]), float(row["W"])] for row in inliers],
            "audit_metrics": solution["metrics"],
            "homography_img_to_field": solution["homography_img_to_field"],
        }

        cam_short = _camera_short(camera_key)
        write_json(OUT_DIR / f"calibration_oldpose_rebuilt_{cam_short}.json", solution)
        with (OUT_DIR / f"oldpose_rebuilt_{cam_short}_clicked_points.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "L", "W", "u", "v", "undistorted_u", "undistorted_v", "source", "is_inlier", "error_m"])
            writer.writeheader()
            for row in solution["anchors"]:
                writer.writerow({key: row.get(key) for key in writer.fieldnames})

    with (OUT_DIR / "calibration_oldpose_rebuilt_fisheye_checkerboard.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_payload, f, sort_keys=False)


def write_report(report: dict[str, Any]) -> None:
    write_json(OUT_DIR / "oldpose_rebuilt_projection_audit.json", report)
    lines = ["# Old-pose rebuilt calibration audit", ""]
    for camera_key in ("left_camera", "right_camera"):
        sol = report["solutions"][camera_key]
        audit = report["projection_audit"][camera_key]
        new = audit["new_projection"]
        old = audit["old_projection_from_saved_tracks"]
        def fmt(value: Any) -> str:
            return "n/a" if value is None else f"{float(value):.3f}"

        lines.extend(
            [
                f"## {camera_key}",
                "",
                f"- solve inliers: {sol['metrics']['inlier_count']} / {sol['metrics']['point_count']}",
                f"- solve mean error: {fmt(sol['metrics']['mean_error_m'])} m",
                f"- solve lower-band mean: {fmt(sol['metrics']['lower_band_mean_error_m'])} m",
                f"- new unclamped out-of-field: {new['out_of_field_pct']:.2f}%",
                f"- new clamped rate: {new['clamped_pct']:.2f}%",
                f"- new jumps >=0.6m / >=5m: {new['jump_stats_clamped']['jump_ge_0_6m']} / {new['jump_stats_clamped']['jump_ge_5m']}",
                f"- old jumps >=0.6m / >=5m: {old['jump_stats_clamped']['jump_ge_0_6m']} / {old['jump_stats_clamped']['jump_ge_5m']}",
                "",
            ]
        )
    (OUT_DIR / "oldpose_rebuilt_projection_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    intrinsics = load_intrinsics()
    solutions: dict[str, dict[str, Any]] = {}
    projection_audit: dict[str, Any] = {}

    for camera_key in ("left_camera", "right_camera"):
        anchors = transform_anchors(camera_key, all_candidate_anchors(camera_key), intrinsics)
        solution = solve_camera(camera_key, anchors)
        solutions[camera_key] = solution
        projection_audit[camera_key] = audit_projection(camera_key, solution, intrinsics)

    write_solution_artifacts(solutions)
    report = {
        "created_by": "scripts/rebuild_oldpose_calibration.py",
        "status": "candidate_not_promoted",
        "field_m": {"length": FIELD_LENGTH_M, "width": FIELD_WIDTH_M},
        "intrinsics_reference": "product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json",
        "candidate_yaml": str((OUT_DIR / "calibration_oldpose_rebuilt_fisheye_checkerboard.yaml").relative_to(REPO)),
        "solutions": {
            camera_key: {"metrics": solution["metrics"]}
            for camera_key, solution in solutions.items()
        },
        "projection_audit": projection_audit,
    }
    write_report(report)
    print(json.dumps(report["solutions"], indent=2))
    print(f"wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
