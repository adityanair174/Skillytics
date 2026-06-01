#!/usr/bin/env python3
"""Candidate-only runtime support coverage diagnostics.

Generates visual and JSON diagnostics for comparing baseline and fisheye candidate
runtime support coverage. This script is additive/debug-only; it does not modify
calibration YAMLs or runtime defaults.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from product_pipeline.metric_projection import (
    build_projection_support_reference,
    classify_projection_support,
    make_image_point_transform,
    transform_points,
)

QUALITY_COLORS = {
    "exact": (40, 180, 40),
    "degraded": (0, 190, 255),
    "unsupported": (30, 30, 230),
    None: (180, 180, 180),
}
CAMERA_KEYS = ("left_camera", "right_camera")
CAMERA_SHORT = {"left_camera": "left", "right_camera": "right"}


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _camera_intrinsics(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    payload = _load_json(path)
    if "cameras" in payload:
        return payload["cameras"]
    if "left_camera" in payload and "right_camera" in payload:
        return {"left_camera": payload["left_camera"], "right_camera": payload["right_camera"]}
    return {"left_camera": payload, "right_camera": payload}


def _tracks(run_dir: Path, camera_short: str) -> list[dict[str, Any]]:
    payload = _load_json(run_dir / f"detections_{camera_short}_tracks.json")
    out: list[dict[str, Any]] = []
    for frame in payload.get("frames", []):
        for track in frame.get("tracks", []):
            if track.get("class_name") == "person" and track.get("bottom_center_px"):
                row = dict(track)
                row["frame_index"] = frame.get("frame_index")
                out.append(row)
    return out


def _calibration_points(calibration: dict[str, Any], camera_key: str) -> list[dict[str, Any]]:
    cam = calibration[camera_key]
    ids = cam.get("cone_ids") or [f"pt_{idx}" for idx, _ in enumerate(cam.get("image_points", []))]
    image_points = cam.get("image_points") or []
    field_points = cam.get("field_points_m") or []
    return [
        {
            "point_id": ids[idx],
            "image_xy": [float(image_points[idx][0]), float(image_points[idx][1])],
            "field_xy": [float(field_points[idx][0]), float(field_points[idx][1])],
        }
        for idx in range(min(len(ids), len(image_points), len(field_points)))
    ]


def _raw_pgrid_points(csv_path: Path, camera_key: str) -> list[dict[str, Any]]:
    if not csv_path.exists():
        return []
    out = []
    with csv_path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("camera") != camera_key:
                continue
            if row.get("status") != "manually_clicked":
                continue
            if not row.get("pixel_u") or not row.get("pixel_v"):
                continue
            out.append(
                {
                    "point_id": row["point_id"],
                    "point_group": row.get("point_group"),
                    "row_name": row.get("row_name"),
                    "raw_xy": [float(row["pixel_u"]), float(row["pixel_v"])],
                    "field_xy": [float(row["world_x_m"]), float(row["world_y_m"])],
                }
            )
    return out


def _make_transform(mode: str, intrinsics: dict[str, dict[str, Any]], camera_key: str, balance: float | None = None):
    return make_image_point_transform(mode, intrinsics.get(camera_key), fisheye_balance=balance)


def _quality_counts(tracks: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(t.get("projection_quality") or "none") for t in tracks)
    total = len(tracks)
    return {k: {"count": int(v), "pct": (100.0 * v / total if total else None)} for k, v in counts.items()}


def _bounds(points: list[list[float]]) -> dict[str, float] | None:
    if not points:
        return None
    arr = np.asarray(points, dtype=np.float64)
    return {
        "min_x": float(np.min(arr[:, 0])),
        "max_x": float(np.max(arr[:, 0])),
        "min_y": float(np.min(arr[:, 1])),
        "max_y": float(np.max(arr[:, 1])),
    }


def _region_summary(tracks: list[dict[str, Any]], field_width: float, field_length: float) -> dict[str, Any]:
    image_regions = Counter()
    field_regions = Counter()
    unsupported_image_regions = Counter()
    unsupported_field_regions = Counter()
    unsupported_points = []
    for t in tracks:
        xy = t.get("projection_input_px") or t.get("bottom_center_px")
        if not xy:
            continue
        ix = "left" if float(xy[0]) < 640 else "center" if float(xy[0]) < 1280 else "right"
        iy = "top" if float(xy[1]) < 360 else "middle" if float(xy[1]) < 720 else "bottom"
        image_region = f"{iy}_{ix}"
        image_regions[image_region] += 1
        fxy = t.get("field_xy_m")
        if fxy:
            fx = "left" if float(fxy[0]) < field_length / 3 else "center" if float(fxy[0]) < 2 * field_length / 3 else "right"
            fy = "near" if float(fxy[1]) < field_width / 3 else "mid" if float(fxy[1]) < 2 * field_width / 3 else "far_lower"
            field_region = f"{fy}_{fx}"
            field_regions[field_region] += 1
        else:
            field_region = "none"
        if t.get("projection_quality") == "unsupported":
            unsupported_image_regions[image_region] += 1
            unsupported_field_regions[field_region] += 1
            unsupported_points.append([float(xy[0]), float(xy[1])])
    return {
        "all_image_regions": dict(image_regions.most_common()),
        "unsupported_image_regions": dict(unsupported_image_regions.most_common()),
        "all_field_regions": dict(field_regions.most_common()),
        "unsupported_field_regions": dict(unsupported_field_regions.most_common()),
        "unsupported_projection_input_bounds": _bounds(unsupported_points),
    }


def _world_to_canvas(x: float, y: float, scale: float, margin: int, field_width: float) -> tuple[int, int]:
    return int(round(margin + x * scale)), int(round(margin + (field_width - y) * scale))


def _draw_label(img: np.ndarray, text: str, org: tuple[int, int], color=(20, 20, 20)) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


def _fit_image_points(points: list[list[float]], width: int = 1300, height: int = 850, margin: int = 70):
    arr = np.asarray(points or [[0.0, 0.0], [1920.0, 1080.0]], dtype=np.float64)
    min_x, min_y = np.min(arr[:, 0]), np.min(arr[:, 1])
    max_x, max_y = np.max(arr[:, 0]), np.max(arr[:, 1])
    if max_x - min_x < 1:
        max_x += 1
    if max_y - min_y < 1:
        max_y += 1
    sx = (width - 2 * margin) / (max_x - min_x)
    sy = (height - 2 * margin) / (max_y - min_y)
    scale = min(sx, sy)
    def map_pt(pt):
        return (int(round(margin + (pt[0] - min_x) * scale)), int(round(margin + (pt[1] - min_y) * scale)))
    return map_pt, {"min_x": float(min_x), "max_x": float(max_x), "min_y": float(min_y), "max_y": float(max_y), "scale": float(scale)}


def _draw_image_overlay(path: Path, title: str, support_hull: np.ndarray, calibration_points: list[dict[str, Any]], raw_pgrid: list[dict[str, Any]], tracks: list[dict[str, Any]], extra_hulls: dict[str, np.ndarray] | None = None) -> None:
    track_points = [list(t["projection_input_px"]) for t in tracks if t.get("projection_input_px")]
    cal_points = [p["image_xy"] for p in calibration_points]
    pgrid_points = [p.get("transformed_xy", p.get("raw_xy")) for p in raw_pgrid]
    hull_points = support_hull.reshape(-1, 2).tolist() if support_hull is not None else []
    extra_points = []
    for hull in (extra_hulls or {}).values():
        extra_points.extend(hull.reshape(-1, 2).tolist())
    mapper, extent = _fit_image_points(track_points + cal_points + pgrid_points + hull_points + extra_points)
    img = np.full((850, 1300, 3), 255, dtype=np.uint8)
    _draw_label(img, title, (20, 28), (0, 0, 0))
    _draw_label(img, f"plot extent x=[{extent['min_x']:.1f},{extent['max_x']:.1f}] y=[{extent['min_y']:.1f},{extent['max_y']:.1f}]", (20, 50), (80, 80, 80))
    if support_hull is not None:
        pts = np.asarray([mapper(p) for p in support_hull.reshape(-1, 2)], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], True, (0, 120, 255), 3, cv2.LINE_AA)
        _draw_label(img, "runtime support hull", tuple(pts.reshape(-1, 2)[0]), (0, 120, 255))
    for name, hull in (extra_hulls or {}).items():
        pts = np.asarray([mapper(p) for p in hull.reshape(-1, 2)], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], True, (160, 80, 160), 2, cv2.LINE_AA)
        _draw_label(img, name, tuple(pts.reshape(-1, 2)[0]), (160, 80, 160))
    for t in tracks[:: max(1, len(tracks)//600)]:
        xy = t.get("projection_input_px")
        if not xy:
            continue
        cv2.circle(img, mapper(xy), 2, QUALITY_COLORS.get(t.get("projection_quality"), (180, 180, 180)), -1, cv2.LINE_AA)
    for p in calibration_points:
        xy = p["image_xy"]
        cv2.circle(img, mapper(xy), 6, (30, 30, 30), 2, cv2.LINE_AA)
        _draw_label(img, str(p["point_id"]), (mapper(xy)[0] + 5, mapper(xy)[1] - 5), (30, 30, 30))
    for p in raw_pgrid:
        xy = p.get("transformed_xy", p.get("raw_xy"))
        cv2.drawMarker(img, mapper(xy), (180, 0, 180), cv2.MARKER_CROSS, 13, 1, cv2.LINE_AA)
        if p["point_id"] in {"P02", "P04", "P06", "P09", "P10"}:
            _draw_label(img, p["point_id"], (mapper(xy)[0] + 5, mapper(xy)[1] + 14), (180, 0, 180))
    legend_y = 790
    for idx, (q, color) in enumerate(QUALITY_COLORS.items()):
        if q is None:
            continue
        x = 20 + idx * 145
        cv2.circle(img, (x, legend_y), 5, color, -1)
        _draw_label(img, str(q), (x + 12, legend_y + 4), color)
    cv2.imwrite(str(path), img)


def _draw_field_overlay(path: Path, title: str, field: dict[str, float], calibration_points: list[dict[str, Any]], tracks: list[dict[str, Any]]) -> None:
    length = float(field["length_m"])
    width = float(field["width_m"])
    scale = 24.0
    margin = 45
    img = np.full((int(width * scale) + margin * 2, int(length * scale) + margin * 2, 3), 245, dtype=np.uint8)
    h, w = img.shape[:2]
    cv2.rectangle(img, (margin, margin), (w - margin, h - margin), (20, 120, 20), 2)
    for frac in (1/3, 2/3):
        y = _world_to_canvas(0, width * frac, scale, margin, width)[1]
        cv2.line(img, (margin, y), (w - margin, y), (210, 210, 210), 1)
        x = _world_to_canvas(length * frac, 0, scale, margin, width)[0]
        cv2.line(img, (x, margin), (x, h - margin), (210, 210, 210), 1)
    _draw_label(img, title, (20, 24), (0, 0, 0))
    for t in tracks[:: max(1, len(tracks)//800)]:
        fxy = t.get("field_xy_m")
        if not fxy:
            continue
        pt = _world_to_canvas(float(fxy[0]), float(fxy[1]), scale, margin, width)
        cv2.circle(img, pt, 2, QUALITY_COLORS.get(t.get("projection_quality"), (180, 180, 180)), -1, cv2.LINE_AA)
    for p in calibration_points:
        x, y = p["field_xy"]
        pt = _world_to_canvas(float(x), float(y), scale, margin, width)
        cv2.circle(img, pt, 5, (0, 0, 0), 2, cv2.LINE_AA)
        _draw_label(img, str(p["point_id"]), (pt[0] + 5, pt[1] - 5), (0, 0, 0))
    cv2.imwrite(str(path), img)


def _hull_for_points(points: list[list[float]]) -> np.ndarray | None:
    if len(points) < 3:
        return None
    arr = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.convexHull(arr)


def _classify_with_hull(tracks: list[dict[str, Any]], hull_points: list[list[float]]) -> dict[str, Any]:
    hull = _hull_for_points(hull_points)
    if hull is None:
        return {}
    ref = {"hull_px": hull, "max_anchor_y_px": float(np.max(np.asarray(hull_points)[:, 1])), "min_anchor_y_px": float(np.min(np.asarray(hull_points)[:, 1]))}
    counts = Counter()
    for t in tracks:
        xy = t.get("projection_input_px")
        if not xy:
            continue
        counts[classify_projection_support((float(xy[0]), float(xy[1])), ref)["projection_quality"]] += 1
    total = sum(counts.values())
    return {k: {"count": int(v), "pct": 100.0 * v / total if total else None} for k, v in counts.items()}


def _fit_rmse(points_img: list[list[float]], points_field: list[list[float]]) -> dict[str, Any]:
    if len(points_img) < 4:
        return {"point_count": len(points_img), "rmse_m": None}
    H, _ = cv2.findHomography(np.asarray(points_img, dtype=np.float32), np.asarray(points_field, dtype=np.float32), 0)
    projected = cv2.perspectiveTransform(np.asarray(points_img, dtype=np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(projected - np.asarray(points_field, dtype=np.float32), axis=1)
    return {"point_count": len(points_img), "rmse_m": float(np.sqrt(np.mean(err**2))), "max_error_m": float(np.max(err))}


def _diagnose_run(name: str, run_dir: Path, calibration_path: Path, intrinsics_path: Path | None, mode: str, raw_pgrid_csv: Path | None, out_dir: Path) -> dict[str, Any]:
    calibration = _load_yaml(calibration_path)
    intrinsics = _camera_intrinsics(intrinsics_path)
    support_refs = build_projection_support_reference(
        calibration,
        image_point_transforms_by_camera={
            ck: _make_transform(mode, intrinsics, ck) for ck in CAMERA_KEYS
        },
        undistort_mode=mode,
    )
    field = calibration.get("field") or {"length_m": 37.25, "width_m": 27.75}
    manifest = _load_json(run_dir / "run_manifest.json")
    summary: dict[str, Any] = {"run_dir": str(run_dir), "calibration": str(calibration_path), "manifest_projection_support": manifest.get("projection_support"), "cameras": {}}
    for ck in CAMERA_KEYS:
        cs = CAMERA_SHORT[ck]
        tracks = _tracks(run_dir, cs)
        cal_pts = _calibration_points(calibration, ck)
        pgrid = _raw_pgrid_points(raw_pgrid_csv, ck) if raw_pgrid_csv else []
        if pgrid and mode != "none":
            transform = _make_transform(mode, intrinsics, ck)
            transformed = transform_points(np.asarray([p["raw_xy"] for p in pgrid], dtype=np.float32), transform)
            for p, xy in zip(pgrid, transformed):
                p["transformed_xy"] = [float(xy[0]), float(xy[1])]
        support_hull = support_refs[ck]["hull_px"]
        extra_hulls = {}
        if pgrid:
            by_id = {p["point_id"]: p for p in pgrid}
            base_ids = [p["point_id"] for p in cal_pts]
            extra_sets = {
                "shared9+P02/P04 hull": base_ids + (["P02"] if ck == "left_camera" else ["P04"]),
                "independent visible hull": base_ids + (["P06", "P02"] if ck == "left_camera" else ["P09", "P04"]),
            }
            for label, ids in extra_sets.items():
                pts = []
                for pid in ids:
                    if pid in by_id:
                        pts.append(by_id[pid].get("transformed_xy", by_id[pid]["raw_xy"]))
                    else:
                        match = next((p for p in cal_pts if p["point_id"] == pid), None)
                        if match:
                            pts.append(match["image_xy"])
                hull = _hull_for_points(pts)
                if hull is not None:
                    extra_hulls[label] = hull
        _draw_image_overlay(out_dir / f"{name}_{cs}_image_support_overlay.png", f"{name} {cs}: transformed footpoints vs runtime support hull", support_hull, cal_pts, pgrid, tracks, extra_hulls)
        _draw_field_overlay(out_dir / f"{name}_{cs}_field_scatter.png", f"{name} {cs}: field-space footpoints", field, cal_pts, tracks)
        camera_summary: dict[str, Any] = {
            "track_count": len(tracks),
            "quality_counts": _quality_counts(tracks),
            "region_summary": _region_summary(tracks, float(field["width_m"]), float(field["length_m"])),
            "runtime_support_hull_bounds": _bounds(support_hull.reshape(-1, 2).tolist()),
            "calibration_point_bounds": _bounds([p["image_xy"] for p in cal_pts]),
            "projection_input_bounds": _bounds([t["projection_input_px"] for t in tracks if t.get("projection_input_px")]),
            "unsupported_projection_input_bounds": _bounds([t["projection_input_px"] for t in tracks if t.get("projection_quality") == "unsupported" and t.get("projection_input_px")]),
            "what_if_hull_support": {},
        }
        for label, hull in extra_hulls.items():
            camera_summary["what_if_hull_support"][label] = _classify_with_hull(tracks, hull.reshape(-1, 2).tolist())
        if pgrid:
            ids_independent = ["P13", "P14", "P12", "P15", "P16", "P11", "P07", "P08", "P10"] + (["P06", "P02"] if ck == "left_camera" else ["P09", "P04"])
            by_id = {p["point_id"]: p for p in pgrid}
            img_pts = [by_id[pid].get("transformed_xy", by_id[pid]["raw_xy"]) for pid in ids_independent if pid in by_id]
            fld_pts = [by_id[pid]["field_xy"] for pid in ids_independent if pid in by_id]
            camera_summary["independent_visible_fit"] = _fit_rmse(img_pts, fld_pts)
        summary["cameras"][cs] = camera_summary
    return summary


def _combine_side_by_side(paths: list[Path], out_path: Path, title: str) -> None:
    imgs = [cv2.imread(str(p)) for p in paths]
    imgs = [im for im in imgs if im is not None]
    if not imgs:
        return
    h = max(im.shape[0] for im in imgs)
    resized = []
    for im in imgs:
        scale = h / im.shape[0]
        resized.append(cv2.resize(im, (int(im.shape[1] * scale), h)))
    combined = cv2.hconcat(resized)
    banner = np.full((40, combined.shape[1], 3), 255, dtype=np.uint8)
    _draw_label(banner, title, (20, 26), (0, 0, 0))
    cv2.imwrite(str(out_path), cv2.vconcat([banner, combined]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--candidate-run", type=Path, required=True)
    parser.add_argument("--baseline-calibration", type=Path, required=True)
    parser.add_argument("--candidate-calibration", type=Path, required=True)
    parser.add_argument("--baseline-intrinsics", type=Path, required=True)
    parser.add_argument("--candidate-intrinsics", type=Path, required=True)
    parser.add_argument("--raw-pgrid-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "baseline": _diagnose_run("baseline_8pt", args.baseline_run, args.baseline_calibration, args.baseline_intrinsics, "pinhole", None, args.output_dir),
        "candidate": _diagnose_run("shared9_fisheye", args.candidate_run, args.candidate_calibration, args.candidate_intrinsics, "fisheye", args.raw_pgrid_csv, args.output_dir),
        "balance_runtime_verdict": {
            "manifest_fisheye_balance": _load_json(args.candidate_run / "run_manifest.json").get("inputs", {}).get("fisheye_balance"),
            "intrinsics_selected_balance": _load_json(args.candidate_intrinsics).get("selected_balance"),
            "left_camera_balance": _load_json(args.candidate_intrinsics).get("cameras", {}).get("left_camera", {}).get("balance"),
            "right_camera_balance": _load_json(args.candidate_intrinsics).get("cameras", {}).get("right_camera", {}).get("balance"),
            "newK_P_present": {
                "left_camera": "newK_P" in _load_json(args.candidate_intrinsics).get("cameras", {}).get("left_camera", {}),
                "right_camera": "newK_P" in _load_json(args.candidate_intrinsics).get("cameras", {}).get("right_camera", {}),
            },
            "interpretation": "Runtime used candidate newK_P from intrinsics; those matrices were generated at balance=0.0. CLI fisheye_balance was None and was not used because newK_P is present.",
        },
    }
    # Candidate balance sweep for image-space hull coverage using raw clicks and raw bottom centers.
    candidate_intrinsics = _camera_intrinsics(args.candidate_intrinsics)
    raw_csv = args.raw_pgrid_csv
    report["candidate_balance_sweep_hull_only"] = {}
    for balance in [0.0, 0.3, 0.6, 1.0]:
        # Force cv2.fisheye.estimateNewCameraMatrixForUndistortRectify for this
        # what-if sweep. The runtime path uses stored newK_P when present.
        sweep_intrinsics = json.loads(json.dumps(candidate_intrinsics))
        for camera_payload in sweep_intrinsics.values():
            camera_payload.pop("newK_P", None)
            camera_payload["balance"] = balance
        bal_summary = {}
        for ck in CAMERA_KEYS:
            cs = CAMERA_SHORT[ck]
            pgrid = _raw_pgrid_points(raw_csv, ck)
            ids = {"P13", "P14", "P12", "P15", "P16", "P11", "P07", "P08", "P10"}
            transform = _make_transform("fisheye", sweep_intrinsics, ck, balance)
            raw_anchor = [p["raw_xy"] for p in pgrid if p["point_id"] in ids]
            transformed_anchor = transform_points(np.asarray(raw_anchor, dtype=np.float32), transform).tolist()
            tracks = _tracks(args.candidate_run, cs)
            raw_bottom = [t["bottom_center_px"] for t in tracks]
            transformed_det = transform_points(np.asarray(raw_bottom, dtype=np.float32), transform).tolist()
            tmp_tracks = [dict(t, projection_input_px=xy) for t, xy in zip(tracks, transformed_det)]
            bal_summary[cs] = _classify_with_hull(tmp_tracks, transformed_anchor)
        report["candidate_balance_sweep_hull_only"][str(balance)] = bal_summary
    (args.output_dir / "runtime_support_coverage_diagnostic.json").write_text(json.dumps(report, indent=2))
    _combine_side_by_side(
        [args.output_dir / "baseline_8pt_left_image_support_overlay.png", args.output_dir / "shared9_fisheye_left_image_support_overlay.png"],
        args.output_dir / "side_by_side_left_image_support_overlay.png",
        "Left image-space support: baseline vs shared9 fisheye",
    )
    _combine_side_by_side(
        [args.output_dir / "baseline_8pt_right_image_support_overlay.png", args.output_dir / "shared9_fisheye_right_image_support_overlay.png"],
        args.output_dir / "side_by_side_right_image_support_overlay.png",
        "Right image-space support: baseline vs shared9 fisheye",
    )
    _combine_side_by_side(
        [args.output_dir / "baseline_8pt_left_field_scatter.png", args.output_dir / "shared9_fisheye_left_field_scatter.png"],
        args.output_dir / "side_by_side_left_field_scatter.png",
        "Left field-space scatter: baseline vs shared9 fisheye",
    )
    _combine_side_by_side(
        [args.output_dir / "baseline_8pt_right_field_scatter.png", args.output_dir / "shared9_fisheye_right_field_scatter.png"],
        args.output_dir / "side_by_side_right_field_scatter.png",
        "Right field-space scatter: baseline vs shared9 fisheye",
    )
    print(json.dumps({"output_dir": str(args.output_dir), "report": str(args.output_dir / "runtime_support_coverage_diagnostic.json")}, indent=2))


if __name__ == "__main__":
    main()
