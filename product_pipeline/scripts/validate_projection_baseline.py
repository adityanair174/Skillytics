#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from product_pipeline.calibrate_field import load_calibration_points_payload, load_field_spec


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _camera_summary(camera_key: str, payload: dict[str, Any]) -> dict[str, Any]:
    camera = payload.get(camera_key)
    if not isinstance(camera, dict):
        raise ValueError(f"Missing camera section: {camera_key}")

    image_points_raw = camera.get("image_points")
    field_points_raw = camera.get("field_points_m")
    cone_ids_raw = camera.get("cone_ids")

    if not isinstance(image_points_raw, list) or not isinstance(field_points_raw, list):
        raise ValueError(f"{camera_key} must contain list image_points and field_points_m")
    if len(image_points_raw) != len(field_points_raw):
        raise ValueError(f"{camera_key} image_points and field_points_m length mismatch")
    if len(image_points_raw) < 4:
        raise ValueError(f"{camera_key} has fewer than 4 point pairs")

    image_points = np.asarray(image_points_raw, dtype=np.float64)
    field_points = np.asarray(field_points_raw, dtype=np.float64)

    if image_points.ndim != 2 or image_points.shape[1] != 2:
        raise ValueError(f"{camera_key} image_points must be Nx2")
    if field_points.ndim != 2 or field_points.shape[1] != 2:
        raise ValueError(f"{camera_key} field_points_m must be Nx2")

    point_labels_present = isinstance(cone_ids_raw, list) and len(cone_ids_raw) == len(image_points_raw)
    cone_ids: list[str] | None = None
    if point_labels_present and isinstance(cone_ids_raw, list):
        cone_ids = [str(v) for v in cone_ids_raw]

    src_unique = np.unique(image_points, axis=0)
    dst_unique = np.unique(field_points, axis=0)
    duplicate_source_points = int(len(image_points) - len(src_unique))
    duplicate_destination_points = int(len(field_points) - len(dst_unique))

    homography, _ = cv2.findHomography(image_points.astype(np.float32), field_points.astype(np.float32), cv2.RANSAC, 3.0)
    if homography is None:
        homography, _ = cv2.findHomography(image_points.astype(np.float32), field_points.astype(np.float32), 0)
    if homography is None:
        raise RuntimeError(f"Homography estimation failed for {camera_key}")

    projected = cv2.perspectiveTransform(image_points.reshape(-1, 1, 2).astype(np.float32), homography.astype(np.float32)).reshape(-1, 2)
    reprojection_errors = np.linalg.norm(projected - field_points, axis=1)

    per_point = []
    for idx, err in enumerate(reprojection_errors.tolist()):
        label = None
        if cone_ids is not None:
            label = cone_ids[idx]
        per_point.append(
            {
                "index": idx,
                "label": label,
                "source_image_xy": [float(image_points[idx, 0]), float(image_points[idx, 1])],
                "destination_field_xy_m": [float(field_points[idx, 0]), float(field_points[idx, 1])],
                "reprojection_error_m": float(err),
            }
        )

    return {
        "camera_key": camera_key,
        "point_count": int(len(image_points)),
        "point_labels_present": bool(point_labels_present),
        "source_coordinate_bounds": {
            "min_x": float(np.min(image_points[:, 0])),
            "max_x": float(np.max(image_points[:, 0])),
            "min_y": float(np.min(image_points[:, 1])),
            "max_y": float(np.max(image_points[:, 1])),
        },
        "destination_coordinate_bounds_m": {
            "min_x": float(np.min(field_points[:, 0])),
            "max_x": float(np.max(field_points[:, 0])),
            "min_y": float(np.min(field_points[:, 1])),
            "max_y": float(np.max(field_points[:, 1])),
        },
        "homography_estimated": True,
        "reprojection_error_per_point_m": per_point,
        "mean_reprojection_error_m": float(np.mean(reprojection_errors)),
        "max_reprojection_error_m": float(np.max(reprojection_errors)),
        "duplicate_source_points": duplicate_source_points,
        "duplicate_destination_points": duplicate_destination_points,
    }


def _build_report_md(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Projection Baseline Validation Report")
    lines.append("")
    lines.append(f"Generated: {summary['generated_at_utc']}")
    lines.append(f"Label: {summary.get('label') or 'n/a'}")
    lines.append("")
    lines.append("## Inputs")
    lines.append(f"- Calibration points: `{summary['calibration_points']}`")
    lines.append(f"- Field spec: `{summary['field_spec']}`")
    lines.append("")
    lines.append("## Field")
    lines.append(f"- Length (m): {summary['field']['length_m']}")
    lines.append(f"- Width (m): {summary['field']['width_m']}")
    lines.append("")

    for cam in summary["cameras"]:
        lines.append(f"## {cam['camera_key']}")
        lines.append(f"- Point count: {cam['point_count']}")
        lines.append(f"- Point labels present: {cam['point_labels_present']}")
        lines.append(f"- Homography estimated: {cam['homography_estimated']}")
        sb = cam["source_coordinate_bounds"]
        db = cam["destination_coordinate_bounds_m"]
        lines.append(f"- Source bounds (px): x[{sb['min_x']:.2f}, {sb['max_x']:.2f}], y[{sb['min_y']:.2f}, {sb['max_y']:.2f}]")
        lines.append(f"- Destination bounds (m): x[{db['min_x']:.2f}, {db['max_x']:.2f}], y[{db['min_y']:.2f}, {db['max_y']:.2f}]")
        lines.append(f"- Mean reprojection error (m): {cam['mean_reprojection_error_m']:.6f}")
        lines.append(f"- Max reprojection error (m): {cam['max_reprojection_error_m']:.6f}")
        lines.append(f"- Duplicate source points: {cam['duplicate_source_points']}")
        lines.append(f"- Duplicate destination points: {cam['duplicate_destination_points']}")
        lines.append("")

    lines.append("## Exit Criteria")
    lines.append("- This script exits non-zero when input loading fails, a camera has <4 points, or homography estimation fails.")
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read-only projection baseline validator for calibration YAMLs")
    parser.add_argument("--calibration-points", type=Path, required=True)
    parser.add_argument("--field-spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", type=str, default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    try:
        calibration_payload = load_calibration_points_payload(args.calibration_points)
        field_spec = load_field_spec(args.field_spec)

        left = _camera_summary("left_camera", calibration_payload)
        right = _camera_summary("right_camera", calibration_payload)
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 2

    summary = {
        "generated_at_utc": _iso_now(),
        "label": args.label or None,
        "calibration_points": str(args.calibration_points.resolve()),
        "field_spec": str(args.field_spec.resolve()),
        "field": {"length_m": float(field_spec.length_m), "width_m": float(field_spec.width_m)},
        "cameras": [left, right],
    }

    print("Projection baseline validation summary")
    print(f"- calibration file path: {summary['calibration_points']}")
    print(f"- field spec path: {summary['field_spec']}")
    for cam in summary["cameras"]:
        sb = cam["source_coordinate_bounds"]
        db = cam["destination_coordinate_bounds_m"]
        print(f"\n[{cam['camera_key']}]")
        print(f"- number of points: {cam['point_count']}")
        print(f"- point labels present: {cam['point_labels_present']}")
        print(f"- source coordinate bounds (px): x[{sb['min_x']:.2f}, {sb['max_x']:.2f}], y[{sb['min_y']:.2f}, {sb['max_y']:.2f}]")
        print(f"- destination coordinate bounds (m): x[{db['min_x']:.2f}, {db['max_x']:.2f}], y[{db['min_y']:.2f}, {db['max_y']:.2f}]")
        print(f"- can homography be estimated: {cam['homography_estimated']}")
        print(f"- mean reprojection error (m): {cam['mean_reprojection_error_m']:.6f}")
        print(f"- max reprojection error (m): {cam['max_reprojection_error_m']:.6f}")
        print(f"- duplicate source points: {cam['duplicate_source_points']}")
        print(f"- duplicate destination points: {cam['duplicate_destination_points']}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "projection_baseline_summary.json"
    report_path = args.output_dir / "projection_baseline_report.md"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_path.write_text(_build_report_md(summary), encoding="utf-8")

    print("\nArtifacts")
    print(f"- {summary_path.resolve()}")
    print(f"- {report_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
