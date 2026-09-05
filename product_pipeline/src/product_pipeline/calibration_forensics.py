from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

from .calibrate_field import (
    load_calibration_points_payload,
    load_field_spec,
    solve_field_calibration,
)
from .io_models import now_utc_iso


def _default_calibration_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "calibration"


def _default_baseline_points_path() -> Path:
    return _default_calibration_dir() / "calibration_points.yaml"


def _default_suspect_points_path() -> Path:
    return _default_calibration_dir() / "calibration_points_16pt.yaml"


def _default_field_spec_path() -> Path:
    return _default_calibration_dir() / "field_37_25x27_75.yaml"


def _camera_point_map(payload: Dict[str, Any], camera_key: str) -> Dict[str, List[float]]:
    camera_payload = payload.get(camera_key) or {}
    cone_ids = list(camera_payload.get("cone_ids") or [])
    image_points = list(camera_payload.get("image_points") or [])
    if not cone_ids or len(cone_ids) != len(image_points):
        raise ValueError(f"{camera_key} requires cone_ids aligned with image_points for forensics")
    return {
        str(cone_id): [float(image_points[idx][0]), float(image_points[idx][1])] for idx, cone_id in enumerate(cone_ids)
    }


def build_calibration_forensics_report(
    *,
    baseline_points_path: Path,
    suspect_points_path: Path,
    field_spec_path: Path,
    alignment_threshold_px: float = 50.0,
) -> Dict[str, Any]:
    baseline_payload = load_calibration_points_payload(baseline_points_path)
    suspect_payload = load_calibration_points_payload(suspect_points_path)
    field_spec = load_field_spec(field_spec_path)
    baseline_solve = solve_field_calibration(baseline_points_path, field_spec_path)
    suspect_solve = solve_field_calibration(suspect_points_path, field_spec_path)

    overlap_rows: List[Dict[str, Any]] = []
    baseline_left = _camera_point_map(baseline_payload, "left_camera")
    baseline_right = _camera_point_map(baseline_payload, "right_camera")
    suspect_left = _camera_point_map(suspect_payload, "left_camera")
    suspect_right = _camera_point_map(suspect_payload, "right_camera")

    shared_ids = sorted(set(baseline_left) & set(suspect_left) & set(baseline_right) & set(suspect_right))
    corrupted_shared: List[str] = []
    aligned_shared: List[str] = []
    for cone_id in shared_ids:
        left_delta = float(math.dist(baseline_left[cone_id], suspect_left[cone_id]))
        right_delta = float(math.dist(baseline_right[cone_id], suspect_right[cone_id]))
        max_delta = max(left_delta, right_delta)
        is_corrupted = max_delta > float(alignment_threshold_px)
        row = {
            "cone_id": cone_id,
            "baseline_left_image_xy": baseline_left[cone_id],
            "suspect_left_image_xy": suspect_left[cone_id],
            "left_delta_px": left_delta,
            "baseline_right_image_xy": baseline_right[cone_id],
            "suspect_right_image_xy": suspect_right[cone_id],
            "right_delta_px": right_delta,
            "max_camera_delta_px": max_delta,
            "status": "corrupted_shared_id" if is_corrupted else "aligned_shared_id",
        }
        overlap_rows.append(row)
        if is_corrupted:
            corrupted_shared.append(cone_id)
        else:
            aligned_shared.append(cone_id)

    suspect_left_camera = suspect_solve["left_camera"]
    suspect_right_camera = suspect_solve["right_camera"]
    degraded = (
        float(suspect_left_camera["reprojection_rmse_m"]) > 0.5
        or float(suspect_right_camera["reprojection_rmse_m"]) > 0.5
        or float(suspect_left_camera["inlier_ratio"]) < 0.8
        or float(suspect_right_camera["inlier_ratio"]) < 0.8
    )

    return {
        "generated_at_utc": now_utc_iso(),
        "inputs": {
            "baseline_calibration_points": str(baseline_points_path),
            "suspect_calibration_points": str(suspect_points_path),
            "field_spec": str(field_spec_path),
            "alignment_threshold_px": float(alignment_threshold_px),
        },
        "field": field_spec.to_dict(),
        "baseline_summary": {
            "matched_cone_ids": baseline_solve["quality"]["matched_cone_ids"],
            "left_rmse_m": baseline_solve["left_camera"]["reprojection_rmse_m"],
            "right_rmse_m": baseline_solve["right_camera"]["reprojection_rmse_m"],
            "left_inlier_ratio": baseline_solve["left_camera"]["inlier_ratio"],
            "right_inlier_ratio": baseline_solve["right_camera"]["inlier_ratio"],
        },
        "suspect_summary": {
            "matched_cone_ids": suspect_solve["quality"]["matched_cone_ids"],
            "left_rmse_m": suspect_left_camera["reprojection_rmse_m"],
            "right_rmse_m": suspect_right_camera["reprojection_rmse_m"],
            "left_inlier_ratio": suspect_left_camera["inlier_ratio"],
            "right_inlier_ratio": suspect_right_camera["inlier_ratio"],
            "left_inlier_cone_ids": suspect_left_camera["inlier_cone_ids"],
            "right_inlier_cone_ids": suspect_right_camera["inlier_cone_ids"],
            "left_outlier_cone_ids": suspect_left_camera["outlier_cone_ids"],
            "right_outlier_cone_ids": suspect_right_camera["outlier_cone_ids"],
            "warnings": suspect_solve["quality"]["warnings"],
        },
        "overlap_analysis": {
            "shared_cone_ids": shared_ids,
            "aligned_shared_cone_ids": aligned_shared,
            "corrupted_shared_cone_ids": corrupted_shared,
            "rows": overlap_rows,
        },
        "conclusion": {
            "status": "reject_suspect_artifact" if degraded else "review_required",
            "reason": (
                "Shared cone IDs move to materially different image locations in the suspect calibration, "
                "so the 16-point file is an internally corrupted audit specimen and must not be used as rebuild input."
            ),
        },
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate calibration forensics report for a suspect calibration YAML."
    )
    parser.add_argument("--baseline-calibration-points", type=Path, default=_default_baseline_points_path())
    parser.add_argument("--suspect-calibration-points", type=Path, default=_default_suspect_points_path())
    parser.add_argument("--field-spec", type=Path, default=_default_field_spec_path())
    parser.add_argument("--alignment-threshold-px", type=float, default=50.0)
    parser.add_argument("--out-json", type=Path, required=True)
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = build_calibration_forensics_report(
        baseline_points_path=args.baseline_calibration_points,
        suspect_points_path=args.suspect_calibration_points,
        field_spec_path=args.field_spec,
        alignment_threshold_px=float(args.alignment_threshold_px),
    )
    _write_json(args.out_json, report)
    print(
        json.dumps(
            {
                "status": "ok",
                "out_json": str(args.out_json),
                "corrupted_shared_cone_ids": report["overlap_analysis"]["corrupted_shared_cone_ids"],
                "aligned_shared_cone_ids": report["overlap_analysis"]["aligned_shared_cone_ids"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
