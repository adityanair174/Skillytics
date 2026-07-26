from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from statistics import median
from typing import Any, Dict, List

import cv2
import numpy as np
import yaml

from .calibrate_field import (
    _project_image_points,
    load_calibration_points_payload,
    load_field_spec,
    solve_field_calibration,
    solve_field_calibration_payload,
)
from .calibration_builder import load_cone_layout, save_calibration_points
from .calibration_evidence import residual_is_measurable
from .io_models import now_utc_iso


def residual_evidence_gates(candidate_solve: Dict[str, Any], rmse_threshold_m: float) -> Dict[str, bool]:
    """Split "the residual means nothing" from "the residual is too large".

    A bridged candidate scores its homography against points generated from
    that same homography, so its RMSE is near zero and clears any bound
    unconditionally. Folding that into the numeric gate would report the
    candidate as failing on magnitude, which is the opposite of what happened.
    """
    semantics = str((candidate_solve.get("quality") or {}).get("residual_semantics") or "")
    return {
        "residual_is_measurable": residual_is_measurable(semantics),
        "rmse_under_threshold": bool(
            float(candidate_solve["left_camera"]["reprojection_rmse_m"]) < float(rmse_threshold_m)
            and float(candidate_solve["right_camera"]["reprojection_rmse_m"]) < float(rmse_threshold_m)
        ),
    }


def _default_calibration_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "calibration"


def _default_baseline_points_path() -> Path:
    return _default_calibration_dir() / "calibration_points.yaml"


def _default_cone_layout_path() -> Path:
    return _default_calibration_dir() / "cone_layout.template.yaml"


def _default_field_spec_path() -> Path:
    return _default_calibration_dir() / "field_37_25x27_75.yaml"


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return payload


def _parse_repeat_rows(value: Any, camera_key: str) -> List[List[float]]:
    rows = value.get("repeats") if isinstance(value, dict) else value
    if not isinstance(rows, list) or len(rows) < 3:
        raise ValueError(f"{camera_key} must contain at least 3 repeat clicks")

    parsed: List[List[float]] = []
    for idx, row in enumerate(rows):
        if isinstance(row, dict):
            u = float(row.get("u"))
            v = float(row.get("v"))
        elif isinstance(row, (list, tuple)) and len(row) == 2:
            u = float(row[0])
            v = float(row[1])
        else:
            raise ValueError(f"{camera_key}.repeats[{idx}] must be [u, v] or {{u, v}}")
        parsed.append([u, v])
    return parsed


def load_repeatability_payload(path: Path) -> Dict[str, Any]:
    payload = _load_yaml(path)
    candidate_cone_id = str(payload.get("candidate_cone_id", "")).strip()
    if not candidate_cone_id:
        raise ValueError("candidate_cone_id is required")
    return {
        "candidate_cone_id": candidate_cone_id,
        "left_camera": _parse_repeat_rows(payload.get("left_camera"), "left_camera"),
        "right_camera": _parse_repeat_rows(payload.get("right_camera"), "right_camera"),
    }


def summarize_repeatability(
    repeats: List[List[float]],
    *,
    threshold_px: float,
) -> Dict[str, Any]:
    median_uv = [float(median(row[0] for row in repeats)), float(median(row[1] for row in repeats))]
    deviations = [
        float(np.linalg.norm(np.asarray(row, dtype=np.float32) - np.asarray(median_uv, dtype=np.float32)))
        for row in repeats
    ]
    return {
        "repeat_count": len(repeats),
        "median_uv": median_uv,
        "deviations_px": deviations,
        "max_deviation_px": float(max(deviations)),
        "accepted": bool(max(deviations) <= float(threshold_px)),
    }


def _merge_candidate_into_baseline(
    *,
    baseline_payload: Dict[str, Any],
    cone_layout: Dict[str, Any],
    candidate_cone_id: str,
    left_uv: List[float],
    right_uv: List[float],
) -> Dict[str, Any]:
    merged = copy.deepcopy(baseline_payload)
    existing_ids = list((merged.get("left_camera") or {}).get("cone_ids") or [])
    if candidate_cone_id in existing_ids:
        raise ValueError(f"{candidate_cone_id} is already present in the baseline calibration")

    cone_to_xy = cone_layout["cone_to_xy"]
    if candidate_cone_id not in cone_to_xy:
        raise ValueError(f"{candidate_cone_id} is missing from the cone layout")
    field_xy = [float(cone_to_xy[candidate_cone_id][0]), float(cone_to_xy[candidate_cone_id][1])]

    for camera_key, uv in (("left_camera", left_uv), ("right_camera", right_uv)):
        camera_payload = merged[camera_key]
        camera_payload["cone_ids"] = list(camera_payload.get("cone_ids") or []) + [candidate_cone_id]
        camera_payload["image_points"] = list(camera_payload.get("image_points") or []) + [[float(uv[0]), float(uv[1])]]
        camera_payload["field_points_m"] = list(camera_payload.get("field_points_m") or []) + [field_xy]
    return merged


def _fit_map(camera_solve: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {row["cone_id"]: row for row in camera_solve.get("per_point_fit", [])}


def _warning_gate_ok(candidate_warnings: List[str], baseline_warnings: List[str]) -> bool:
    candidate_set = {str(value) for value in candidate_warnings}
    baseline_set = {str(value) for value in baseline_warnings}
    allowed_set = set(baseline_set)
    allowed_set.add("limited_width_coverage")
    return candidate_set.issubset(allowed_set)


def _payload_without_cone(payload: Dict[str, Any], cone_id: str) -> Dict[str, Any]:
    reduced = copy.deepcopy(payload)
    for camera_key in ("left_camera", "right_camera"):
        camera_payload = reduced[camera_key]
        cone_ids = list(camera_payload.get("cone_ids") or [])
        idx = cone_ids.index(cone_id)
        for key in ("cone_ids", "image_points", "field_points_m"):
            camera_payload[key] = [row for j, row in enumerate(camera_payload[key]) if j != idx]
    return reduced


def _leave_one_out_stability(
    *,
    candidate_payload: Dict[str, Any],
    candidate_solve: Dict[str, Any],
    field_spec_path: Path,
) -> Dict[str, Any]:
    field_spec = load_field_spec(field_spec_path)
    candidate_ids = list(candidate_solve["quality"]["matched_cone_ids"])
    omitted_rows: List[Dict[str, Any]] = []
    all_shifts: List[float] = []

    for omitted_cone_id in candidate_ids:
        reduced_payload = _payload_without_cone(candidate_payload, omitted_cone_id)
        reduced_solve = solve_field_calibration_payload(reduced_payload, field_spec)
        per_camera: Dict[str, Any] = {}
        for camera_key in ("left_camera", "right_camera"):
            full_h = np.asarray(candidate_solve[camera_key]["homography_img_to_field"], dtype=np.float64)
            reduced_h = np.asarray(reduced_solve[camera_key]["homography_img_to_field"], dtype=np.float64)
            reduced_camera = reduced_payload[camera_key]
            image_points = np.asarray(reduced_camera["image_points"], dtype=np.float32)
            cone_ids = list(reduced_camera["cone_ids"])
            full_projected = _project_image_points(image_points, full_h)
            reduced_projected = _project_image_points(image_points, reduced_h)
            shifts = np.linalg.norm(full_projected - reduced_projected, axis=1).tolist()
            shift_by_cone = {cone_ids[idx]: float(shifts[idx]) for idx in range(len(cone_ids))}
            all_shifts.extend(float(value) for value in shifts)
            per_camera[camera_key] = {
                "median_shift_m": float(np.median(shifts)) if shifts else 0.0,
                "max_shift_m": float(max(shifts)) if shifts else 0.0,
                "shift_by_cone_id": shift_by_cone,
            }
        omitted_rows.append(
            {
                "omitted_cone_id": omitted_cone_id,
                **per_camera,
            }
        )

    return {
        "rows": omitted_rows,
        "overall": {
            "median_shift_m": float(np.median(all_shifts)) if all_shifts else 0.0,
            "max_shift_m": float(max(all_shifts)) if all_shifts else 0.0,
        },
    }


def _read_video_size(path: Path) -> Dict[str, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"width_px": width, "height_px": height}


def _runtime_coordinate_checks(
    *,
    candidate_payload: Dict[str, Any],
    left_video: Path | None,
    right_video: Path | None,
) -> Dict[str, Any]:
    checks: Dict[str, Any] = {
        "player_projection_point_px": "bottom_center_px",
        "left_video_checked": False,
        "right_video_checked": False,
        "left_image_size_matches_runtime": None,
        "right_image_size_matches_runtime": None,
    }
    left_size = (candidate_payload.get("left_camera") or {}).get("image_size_px")
    right_size = (candidate_payload.get("right_camera") or {}).get("image_size_px")
    if left_video is not None:
        runtime_left = _read_video_size(left_video)
        checks["left_video_checked"] = True
        checks["left_runtime_video_size_px"] = runtime_left
        checks["left_calibration_image_size_px"] = left_size
        checks["left_image_size_matches_runtime"] = bool(left_size == runtime_left) if left_size else None
    if right_video is not None:
        runtime_right = _read_video_size(right_video)
        checks["right_video_checked"] = True
        checks["right_runtime_video_size_px"] = runtime_right
        checks["right_calibration_image_size_px"] = right_size
        checks["right_image_size_matches_runtime"] = bool(right_size == runtime_right) if right_size else None
    return checks


def evaluate_rebuild_candidate(
    *,
    baseline_calibration_points_path: Path,
    cone_layout_path: Path,
    field_spec_path: Path,
    repeatability_payload_path: Path,
    repeatability_threshold_px: float = 6.0,
    rmse_threshold_m: float = 0.5,
    rmse_delta_threshold_m: float = 0.05,
    new_cone_max_error_m: float = 0.75,
    prior_cone_max_error_drift_m: float = 0.25,
    leave_one_out_median_threshold_m: float = 0.5,
    leave_one_out_max_threshold_m: float = 1.0,
    left_video: Path | None = None,
    right_video: Path | None = None,
) -> Dict[str, Any]:
    baseline_payload = load_calibration_points_payload(baseline_calibration_points_path)
    cone_layout = load_cone_layout(cone_layout_path)
    field_spec = load_field_spec(field_spec_path)
    baseline_solve = solve_field_calibration(baseline_calibration_points_path, field_spec_path)
    repeatability_payload = load_repeatability_payload(repeatability_payload_path)
    candidate_cone_id = repeatability_payload["candidate_cone_id"]

    left_repeatability = summarize_repeatability(
        repeatability_payload["left_camera"],
        threshold_px=repeatability_threshold_px,
    )
    right_repeatability = summarize_repeatability(
        repeatability_payload["right_camera"],
        threshold_px=repeatability_threshold_px,
    )
    repeatability_ok = bool(left_repeatability["accepted"] and right_repeatability["accepted"])

    candidate_payload = _merge_candidate_into_baseline(
        baseline_payload=baseline_payload,
        cone_layout=cone_layout,
        candidate_cone_id=candidate_cone_id,
        left_uv=left_repeatability["median_uv"],
        right_uv=right_repeatability["median_uv"],
    )
    candidate_solve = solve_field_calibration_payload(candidate_payload, field_spec)
    leave_one_out = _leave_one_out_stability(
        candidate_payload=candidate_payload,
        candidate_solve=candidate_solve,
        field_spec_path=field_spec_path,
    )
    runtime_checks = _runtime_coordinate_checks(
        candidate_payload=candidate_payload,
        left_video=left_video,
        right_video=right_video,
    )

    baseline_ids = list(baseline_solve["quality"]["matched_cone_ids"])
    candidate_ids = list(candidate_solve["quality"]["matched_cone_ids"])
    baseline_left_fit = _fit_map(baseline_solve["left_camera"])
    baseline_right_fit = _fit_map(baseline_solve["right_camera"])
    candidate_left_fit = _fit_map(candidate_solve["left_camera"])
    candidate_right_fit = _fit_map(candidate_solve["right_camera"])

    per_cone_error_delta: Dict[str, Any] = {}
    prior_cone_drift_ok = True
    prior_cone_drift_violations: List[str] = []
    for cone_id in baseline_ids:
        left_delta = float(
            candidate_left_fit[cone_id]["reprojection_error_m"] - baseline_left_fit[cone_id]["reprojection_error_m"]
        )
        right_delta = float(
            candidate_right_fit[cone_id]["reprojection_error_m"] - baseline_right_fit[cone_id]["reprojection_error_m"]
        )
        per_cone_error_delta[cone_id] = {
            "left_error_delta_m": left_delta,
            "right_error_delta_m": right_delta,
        }
        if max(left_delta, right_delta) > float(prior_cone_max_error_drift_m):
            prior_cone_drift_ok = False
            prior_cone_drift_violations.append(cone_id)

    new_cone_left_error = float(candidate_left_fit[candidate_cone_id]["reprojection_error_m"])
    new_cone_right_error = float(candidate_right_fit[candidate_cone_id]["reprojection_error_m"])
    new_cone_error_ok = bool(
        new_cone_left_error <= float(new_cone_max_error_m) and new_cone_right_error <= float(new_cone_max_error_m)
    )

    gate_results = {
        "click_repeatability_ok": repeatability_ok,
        "matched_count_plus_one": bool(len(candidate_ids) == len(baseline_ids) + 1),
        "no_previously_accepted_cone_lost_or_remapped": bool(candidate_ids[: len(baseline_ids)] == baseline_ids),
        **residual_evidence_gates(candidate_solve, rmse_threshold_m),
        "rmse_delta_within_threshold": bool(
            float(
                candidate_solve["left_camera"]["reprojection_rmse_m"]
                - baseline_solve["left_camera"]["reprojection_rmse_m"]
            )
            <= float(rmse_delta_threshold_m)
            and float(
                candidate_solve["right_camera"]["reprojection_rmse_m"]
                - baseline_solve["right_camera"]["reprojection_rmse_m"]
            )
            <= float(rmse_delta_threshold_m)
        ),
        "full_inlier_support": bool(
            int(candidate_solve["left_camera"]["inliers"]) == int(candidate_solve["quality"]["matched_point_count"])
            and int(candidate_solve["right_camera"]["inliers"])
            == int(candidate_solve["quality"]["matched_point_count"])
        ),
        "y_span_ratio_improved": bool(
            float(candidate_solve["quality"]["field_point_spread"]["y_span_ratio"])
            > float(baseline_solve["quality"]["field_point_spread"]["y_span_ratio"])
        ),
        "warning_set_ok": bool(
            _warning_gate_ok(
                candidate_solve["quality"]["warnings"],
                baseline_solve["quality"]["warnings"],
            )
        ),
        "new_cone_error_ok": new_cone_error_ok,
        "prior_cone_error_drift_ok": prior_cone_drift_ok,
        "leave_one_out_ok": bool(
            float(leave_one_out["overall"]["median_shift_m"]) <= float(leave_one_out_median_threshold_m)
            and float(leave_one_out["overall"]["max_shift_m"]) <= float(leave_one_out_max_threshold_m)
        ),
        "runtime_coordinate_path_ok": bool(
            (runtime_checks["left_image_size_matches_runtime"] is not False)
            and (runtime_checks["right_image_size_matches_runtime"] is not False)
        ),
    }
    accepted = bool(all(gate_results.values()))

    failure_reasons: List[str] = []
    if not gate_results["click_repeatability_ok"]:
        failure_reasons.append("click_repeatability_failed")
    if not gate_results["matched_count_plus_one"]:
        failure_reasons.append("matched_count_plus_one_failed")
    if not gate_results["no_previously_accepted_cone_lost_or_remapped"]:
        failure_reasons.append("baseline_cone_mapping_changed")
    if not gate_results["rmse_under_threshold"]:
        failure_reasons.append("rmse_threshold_failed")
    if not gate_results.get("residual_is_measurable", True):
        # Distinct from a numeric failure: the residual is not a measurement at
        # all, so no bound could have been meaningfully applied to it.
        failure_reasons.append("residual_not_measurable")
    if not gate_results["rmse_delta_within_threshold"]:
        failure_reasons.append("rmse_delta_failed")
    if not gate_results["full_inlier_support"]:
        failure_reasons.append("full_inlier_support_failed")
    if not gate_results["y_span_ratio_improved"]:
        failure_reasons.append("width_coverage_not_improved")
    if not gate_results["warning_set_ok"]:
        failure_reasons.append("unexpected_warning_set")
    if not gate_results["new_cone_error_ok"]:
        failure_reasons.append("new_cone_reprojection_error_failed")
    if not gate_results["prior_cone_error_drift_ok"]:
        failure_reasons.append("prior_cone_error_drift_failed")
    if not gate_results["leave_one_out_ok"]:
        failure_reasons.append("leave_one_out_stability_failed")
    if not gate_results["runtime_coordinate_path_ok"]:
        failure_reasons.append("runtime_coordinate_path_failed")

    return {
        "generated_at_utc": now_utc_iso(),
        "inputs": {
            "baseline_calibration_points": str(baseline_calibration_points_path),
            "cone_layout": str(cone_layout_path),
            "field_spec": str(field_spec_path),
            "repeatability_payload": str(repeatability_payload_path),
            "left_video": None if left_video is None else str(left_video),
            "right_video": None if right_video is None else str(right_video),
        },
        "candidate_cone_id": candidate_cone_id,
        "click_repeatability": {
            "threshold_px": float(repeatability_threshold_px),
            "left_camera": left_repeatability,
            "right_camera": right_repeatability,
        },
        "baseline_summary": {
            "matched_cone_ids": baseline_ids,
            "left_rmse_m": baseline_solve["left_camera"]["reprojection_rmse_m"],
            "right_rmse_m": baseline_solve["right_camera"]["reprojection_rmse_m"],
            "left_inlier_ratio": baseline_solve["left_camera"]["inlier_ratio"],
            "right_inlier_ratio": baseline_solve["right_camera"]["inlier_ratio"],
            "warnings": baseline_solve["quality"]["warnings"],
            "field_point_spread": baseline_solve["quality"]["field_point_spread"],
        },
        "candidate_summary": {
            "matched_cone_ids": candidate_ids,
            "left_rmse_m": candidate_solve["left_camera"]["reprojection_rmse_m"],
            "right_rmse_m": candidate_solve["right_camera"]["reprojection_rmse_m"],
            "left_inlier_ratio": candidate_solve["left_camera"]["inlier_ratio"],
            "right_inlier_ratio": candidate_solve["right_camera"]["inlier_ratio"],
            "warnings": candidate_solve["quality"]["warnings"],
            "field_point_spread": candidate_solve["quality"]["field_point_spread"],
            "new_cone_reprojection_error_m": {
                "left_camera": new_cone_left_error,
                "right_camera": new_cone_right_error,
            },
        },
        "per_cone_error_delta_m": per_cone_error_delta,
        "prior_cone_error_drift_violations": prior_cone_drift_violations,
        "leave_one_out_stability": leave_one_out,
        "runtime_coordinate_checks": runtime_checks,
        "gate_results": gate_results,
        "accepted": accepted,
        "failure_reasons": failure_reasons,
        "candidate_calibration_payload": candidate_payload,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate one repeated-click calibration rebuild candidate.")
    parser.add_argument("--baseline-calibration-points", type=Path, default=_default_baseline_points_path())
    parser.add_argument("--cone-layout", type=Path, default=_default_cone_layout_path())
    parser.add_argument("--field-spec", type=Path, default=_default_field_spec_path())
    parser.add_argument("--repeatability-payload", type=Path, required=True)
    parser.add_argument("--repeatability-threshold-px", type=float, default=6.0)
    parser.add_argument("--rmse-threshold-m", type=float, default=0.5)
    parser.add_argument("--rmse-delta-threshold-m", type=float, default=0.05)
    parser.add_argument("--new-cone-max-error-m", type=float, default=0.75)
    parser.add_argument("--prior-cone-max-error-drift-m", type=float, default=0.25)
    parser.add_argument("--leave-one-out-median-threshold-m", type=float, default=0.5)
    parser.add_argument("--leave-one-out-max-threshold-m", type=float, default=1.0)
    parser.add_argument("--left-video", type=Path, default=None)
    parser.add_argument("--right-video", type=Path, default=None)
    parser.add_argument("--out-report-json", type=Path, required=True)
    parser.add_argument("--out-calibration-points", type=Path, default=None)
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = evaluate_rebuild_candidate(
        baseline_calibration_points_path=args.baseline_calibration_points,
        cone_layout_path=args.cone_layout,
        field_spec_path=args.field_spec,
        repeatability_payload_path=args.repeatability_payload,
        repeatability_threshold_px=float(args.repeatability_threshold_px),
        rmse_threshold_m=float(args.rmse_threshold_m),
        rmse_delta_threshold_m=float(args.rmse_delta_threshold_m),
        new_cone_max_error_m=float(args.new_cone_max_error_m),
        prior_cone_max_error_drift_m=float(args.prior_cone_max_error_drift_m),
        leave_one_out_median_threshold_m=float(args.leave_one_out_median_threshold_m),
        leave_one_out_max_threshold_m=float(args.leave_one_out_max_threshold_m),
        left_video=args.left_video,
        right_video=args.right_video,
    )
    _write_json(args.out_report_json, report)
    if bool(report["accepted"]) and args.out_calibration_points is not None:
        save_calibration_points(report["candidate_calibration_payload"], args.out_calibration_points)
    print(
        json.dumps(
            {
                "status": "ok",
                "accepted": report["accepted"],
                "candidate_cone_id": report["candidate_cone_id"],
                "failure_reasons": report["failure_reasons"],
                "out_report_json": str(args.out_report_json),
                "out_calibration_points": None
                if (not bool(report["accepted"]) or args.out_calibration_points is None)
                else str(args.out_calibration_points),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
