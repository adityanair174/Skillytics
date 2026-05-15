#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from product_pipeline.metric_projection import parse_camera_intrinsics, undistort_point


CAMERA_KEYS = ("left_camera", "right_camera")


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _bounds(points: list[tuple[float, float]]) -> dict[str, float] | None:
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return {
        "min_u": float(min(xs)),
        "max_u": float(max(xs)),
        "min_v": float(min(ys)),
        "max_v": float(max(ys)),
    }


def _transform_camera_points(
    camera_key: str,
    click_rows: list[dict[str, Any]],
    intrinsics_payload: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    camera_intr = intrinsics_payload.get(camera_key)
    if not isinstance(camera_intr, dict):
        raise ValueError(f"Missing intrinsics for {camera_key}")
    K, dist = parse_camera_intrinsics(camera_intr)
    if K is None or dist is None:
        raise ValueError(f"Invalid intrinsics for {camera_key}")

    out_rows: list[dict[str, Any]] = []
    raw_pts: list[tuple[float, float]] = []
    undist_pts: list[tuple[float, float]] = []
    labels_in: list[str] = []
    labels_out: list[str] = []

    for idx, row in enumerate(click_rows):
        if not isinstance(row, dict):
            raise ValueError(f"{camera_key}[{idx}] must be an object")
        cone_id = str(row.get("cone_id") or "").strip()
        if not cone_id:
            raise ValueError(f"{camera_key}[{idx}].cone_id is required")
        if "u" not in row or "v" not in row:
            raise ValueError(f"{camera_key}[{idx}] must contain u and v")

        u_raw = float(row["u"])
        v_raw = float(row["v"])
        u_und, v_und = undistort_point((u_raw, v_raw), K, dist)

        out_row = dict(row)
        out_row["u"] = float(u_und)
        out_row["v"] = float(v_und)
        out_row["raw_u"] = float(u_raw)
        out_row["raw_v"] = float(v_raw)
        out_rows.append(out_row)

        raw_pts.append((u_raw, v_raw))
        undist_pts.append((float(u_und), float(v_und)))
        labels_in.append(cone_id)
        labels_out.append(str(out_row.get("cone_id") or ""))

    summary = {
        "camera": camera_key,
        "points_transformed": int(len(out_rows)),
        "input_bounds_px": _bounds(raw_pts),
        "output_bounds_px": _bounds(undist_pts),
        "labels_preserved": labels_in == labels_out,
    }
    return out_rows, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transform raw marker click payload into undistorted runtime-space clicks")
    parser.add_argument("--clicks-json", type=Path, required=True)
    parser.add_argument("--camera-intrinsics", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        clicks_payload = _load_json(args.clicks_json)
        intrinsics_payload = _load_json(args.camera_intrinsics)

        out_payload = dict(clicks_payload)
        camera_summaries: dict[str, Any] = {}
        total_points = 0

        for camera_key in CAMERA_KEYS:
            rows = clicks_payload.get(camera_key)
            if not isinstance(rows, list):
                raise ValueError(f"{camera_key} must be a list in clicks JSON")
            transformed_rows, summary = _transform_camera_points(camera_key, rows, intrinsics_payload)
            out_payload[camera_key] = transformed_rows
            camera_summaries[camera_key] = summary
            total_points += int(summary["points_transformed"])

        if total_points <= 0:
            raise ValueError("No points transformed")

        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

        print("Undistorted marker clicks transform")
        print(f"- input clicks: {args.clicks_json.resolve()}")
        print(f"- intrinsics: {args.camera_intrinsics.resolve()}")
        print(f"- output clicks: {args.output_json.resolve()}")

        labels_ok = True
        for camera_key in CAMERA_KEYS:
            summary = camera_summaries[camera_key]
            labels_ok = labels_ok and bool(summary["labels_preserved"])
            ib = summary["input_bounds_px"]
            ob = summary["output_bounds_px"]
            print(f"\n[{camera_key}]")
            print(f"- points transformed: {summary['points_transformed']}")
            if ib is not None:
                print(f"- input bounds (px): u[{ib['min_u']:.2f}, {ib['max_u']:.2f}], v[{ib['min_v']:.2f}, {ib['max_v']:.2f}]")
            if ob is not None:
                print(f"- output bounds (px): u[{ob['min_u']:.2f}, {ob['max_u']:.2f}], v[{ob['min_v']:.2f}, {ob['max_v']:.2f}]")
            print(f"- labels preserved: {summary['labels_preserved']}")

        print(f"\nLabels preserved across cameras: {labels_ok}")

        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            summary_payload = {
                "created_at_utc": _iso_now(),
                "inputs": {
                    "clicks_json": str(args.clicks_json.resolve()),
                    "camera_intrinsics": str(args.camera_intrinsics.resolve()),
                },
                "outputs": {
                    "output_json": str(args.output_json.resolve()),
                },
                "total_points_transformed": total_points,
                "labels_preserved_all_cameras": bool(labels_ok),
                "by_camera": camera_summaries,
            }
            summary_path = args.output_dir / "undistort_marker_clicks_summary.json"
            summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
            print(f"- summary json: {summary_path.resolve()}")

        return 0
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
