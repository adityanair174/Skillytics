from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import yaml

from .calibrate_field import (
    build_calibration_quality_warnings,
    load_field_spec,
    summarize_field_point_spread,
)
from .calibration_builder import (
    build_calibration_points_payload,
    load_click_points,
    load_cone_layout,
)
from .io_models import FieldSpec, now_utc_iso


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_calibration_dir() -> Path:
    return _repo_root() / "calibration"


def _default_cone_layout_path() -> Path:
    return _default_calibration_dir() / "cone_layout.template.yaml"


def _default_field_spec_path() -> Path:
    return _default_calibration_dir() / "field_37_25x27_75.yaml"


def _default_seed_click_points_path() -> Path:
    return _default_calibration_dir() / "existing_clicks.json"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return payload


def _read_image_size(path: Path) -> Tuple[int, int]:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Failed to load image: {path}")
    height, width = image.shape[:2]
    return int(width), int(height)


def _solve_homography(image_points: np.ndarray, field_points: np.ndarray) -> Tuple[np.ndarray, float, int]:
    H, inliers = cv2.findHomography(image_points, field_points, cv2.RANSAC, 3.0)
    if H is None:
        H, inliers = cv2.findHomography(image_points, field_points, 0)
    if H is None:
        raise RuntimeError("Failed to solve homography")

    projected = cv2.perspectiveTransform(image_points.reshape(-1, 1, 2), H).reshape(-1, 2)
    errors = np.linalg.norm(projected - field_points, axis=1)
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    inlier_count = int(inliers.sum()) if inliers is not None else len(image_points)
    return H, rmse, inlier_count


def _solve_seed_homographies(
    cone_layout_path: Path,
    seed_click_points_path: Path,
    field_spec_path: Path,
) -> Dict[str, Any]:
    cone_layout = load_cone_layout(cone_layout_path)
    click_points = load_click_points(seed_click_points_path)
    field_spec = load_field_spec(field_spec_path)

    layout_field = cone_layout["field"]
    if (
        abs(float(layout_field["length_m"]) - float(field_spec.length_m)) > 1e-6
        or abs(float(layout_field["width_m"]) - float(field_spec.width_m)) > 1e-6
    ):
        raise ValueError("Cone layout field dimensions must match the selected field spec")

    payload = build_calibration_points_payload(
        cone_layout=cone_layout,
        click_points=click_points,
        min_points=4,
        require_matching_ids=True,
    )

    left_image = np.asarray(payload["left_camera"]["image_points"], dtype=np.float32)
    right_image = np.asarray(payload["right_camera"]["image_points"], dtype=np.float32)
    field_points = np.asarray(payload["left_camera"]["field_points_m"], dtype=np.float32)

    left_h, left_rmse, left_inliers = _solve_homography(left_image, field_points)
    right_h, right_rmse, right_inliers = _solve_homography(right_image, field_points)

    return {
        "cone_layout": cone_layout,
        "seed_click_points": click_points,
        "seed_payload": payload,
        "left_h": left_h,
        "right_h": right_h,
        "seed_summary": {
            "matched_count": int(len(payload["left_camera"]["image_points"])),
            "cone_ids": list(payload["left_camera"]["cone_ids"]),
            "left_rmse_m": float(left_rmse),
            "right_rmse_m": float(right_rmse),
            "left_inliers": int(left_inliers),
            "right_inliers": int(right_inliers),
            "left_inlier_ratio": float(left_inliers / len(payload["left_camera"]["image_points"])),
            "right_inlier_ratio": float(right_inliers / len(payload["left_camera"]["image_points"])),
        },
    }


def _project_field_xy_to_image(field_xy_m: List[float], homography_img_to_field: np.ndarray) -> List[float] | None:
    try:
        inv_h = np.linalg.inv(homography_img_to_field)
    except np.linalg.LinAlgError:
        return None

    field_np = np.asarray(field_xy_m, dtype=np.float32).reshape(1, 1, 2)
    projected = cv2.perspectiveTransform(field_np, inv_h).reshape(-1)
    if projected.size != 2:
        return None
    u = float(projected[0])
    v = float(projected[1])
    if not np.isfinite(u) or not np.isfinite(v):
        return None
    return [u, v]


def _distance_to_edge_px(predicted_uv: List[float], image_size: Dict[str, int]) -> float:
    width = float(image_size["width_px"])
    height = float(image_size["height_px"])
    u = float(predicted_uv[0])
    v = float(predicted_uv[1])
    return min(u, v, width - 1.0 - u, height - 1.0 - v)


def _camera_visibility(
    predicted_uv: List[float] | None,
    image_size: Dict[str, int],
    edge_margin_px: float,
) -> Tuple[str, float | None]:
    if predicted_uv is None:
        return "unusable", None

    width = float(image_size["width_px"])
    height = float(image_size["height_px"])
    u = float(predicted_uv[0])
    v = float(predicted_uv[1])
    if u < 0.0 or v < 0.0 or u >= width or v >= height:
        return "unusable", None

    distance_to_edge = _distance_to_edge_px(predicted_uv, image_size)
    if distance_to_edge < float(edge_margin_px):
        return "near_edge", float(distance_to_edge)
    return "visible", float(distance_to_edge)


def prepare_guidance_payload(
    cone_layout_path: Path,
    seed_click_points_path: Path,
    field_spec_path: Path,
    left_image_path: Path,
    right_image_path: Path,
    edge_margin_px: float = 35.0,
    warning_radius_px: float = 28.0,
    bad_radius_px: float = 56.0,
) -> Dict[str, Any]:
    solved = _solve_seed_homographies(
        cone_layout_path=cone_layout_path,
        seed_click_points_path=seed_click_points_path,
        field_spec_path=field_spec_path,
    )

    cone_layout = solved["cone_layout"]
    seed_summary = solved["seed_summary"]
    seed_ids = set(seed_summary["cone_ids"])

    left_image_size = {
        "width_px": _read_image_size(left_image_path)[0],
        "height_px": _read_image_size(left_image_path)[1],
    }
    right_image_size = {
        "width_px": _read_image_size(right_image_path)[0],
        "height_px": _read_image_size(right_image_path)[1],
    }

    cone_rows: List[Dict[str, Any]] = []
    recommended_click_order: List[str] = []
    for cone_id in cone_layout["cone_order"]:
        field_xy = cone_layout["cone_to_xy"][cone_id]
        left_pred = _project_field_xy_to_image(field_xy, solved["left_h"])
        right_pred = _project_field_xy_to_image(field_xy, solved["right_h"])
        left_visibility, left_edge_dist = _camera_visibility(left_pred, left_image_size, edge_margin_px)
        right_visibility, right_edge_dist = _camera_visibility(right_pred, right_image_size, edge_margin_px)

        if cone_id in seed_ids:
            overall_status = "seed"
        elif left_visibility == "visible" and right_visibility == "visible":
            overall_status = "recommended"
            recommended_click_order.append(cone_id)
        elif left_visibility == "unusable" or right_visibility == "unusable":
            overall_status = "unusable"
        else:
            overall_status = "optional"

        cone_rows.append(
            {
                "cone_id": cone_id,
                "field_xy_m": [float(field_xy[0]), float(field_xy[1])],
                "overall_status": overall_status,
                "left_camera": {
                    "predicted_uv": left_pred,
                    "visibility": left_visibility,
                    "distance_to_edge_px": left_edge_dist,
                    "warning_radius_px": float(warning_radius_px),
                    "bad_radius_px": float(bad_radius_px),
                },
                "right_camera": {
                    "predicted_uv": right_pred,
                    "visibility": right_visibility,
                    "distance_to_edge_px": right_edge_dist,
                    "warning_radius_px": float(warning_radius_px),
                    "bad_radius_px": float(bad_radius_px),
                },
            }
        )

    return {
        "version": 1,
        "generated_at_utc": now_utc_iso(),
        "field": dict(cone_layout["field"]),
        "inputs": {
            "cone_layout": str(cone_layout_path),
            "seed_click_points": str(seed_click_points_path),
            "field_spec": str(field_spec_path),
            "left_image": str(left_image_path),
            "right_image": str(right_image_path),
        },
        "seed": seed_summary,
        "validation": {
            "edge_margin_px": float(edge_margin_px),
            "warning_radius_px": float(warning_radius_px),
            "bad_radius_px": float(bad_radius_px),
        },
        "image_sizes": {
            "left_camera": left_image_size,
            "right_camera": right_image_size,
        },
        "recommended_click_order": recommended_click_order,
        "cones": cone_rows,
    }


def _draw_guide_image(
    image_path: Path,
    guidance_payload: Dict[str, Any],
    camera_key: str,
    out_path: Path,
) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to load image for guide overlay: {image_path}")

    for cone in guidance_payload["cones"]:
        camera_row = cone[camera_key]
        predicted_uv = camera_row.get("predicted_uv")
        if predicted_uv is None or camera_row.get("visibility") == "unusable":
            continue

        u = int(round(float(predicted_uv[0])))
        v = int(round(float(predicted_uv[1])))
        status = cone["overall_status"]
        if status == "seed":
            color = (80, 220, 80)
            label = f"{cone['cone_id']} seed"
        elif status == "recommended":
            color = (50, 50, 255)
            label = f"{cone['cone_id']} click"
        else:
            color = (0, 215, 255)
            label = f"{cone['cone_id']} edge"

        cv2.circle(image, (u, v), 11, color, 2)
        cv2.line(image, (u - 8, v), (u + 8, v), color, 2)
        cv2.line(image, (u, v - 8), (u, v + 8), color, 2)
        cv2.putText(
            image,
            label,
            (u + 14, max(v - 12, 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), image)


def _guidance_cone_map(guidance_payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {row["cone_id"]: row for row in guidance_payload["cones"]}


def _candidate_payload_from_click_points(
    guidance_payload: Dict[str, Any],
    click_points: Dict[str, Dict[str, List[float]]],
    min_points: int = 4,
) -> Tuple[Dict[str, Any] | None, List[str]]:
    cone_map = _guidance_cone_map(guidance_payload)
    left_points = dict(click_points["left_camera"])
    right_points = dict(click_points["right_camera"])
    matched_ids = [
        row["cone_id"]
        for row in guidance_payload["cones"]
        if row["cone_id"] in left_points and row["cone_id"] in right_points
    ]
    if len(matched_ids) < min_points:
        return None, matched_ids

    field_points = [cone_map[cone_id]["field_xy_m"] for cone_id in matched_ids]
    payload = {
        "left_camera": {
            "image_points": [left_points[cone_id] for cone_id in matched_ids],
            "field_points_m": field_points,
        },
        "right_camera": {
            "image_points": [right_points[cone_id] for cone_id in matched_ids],
            "field_points_m": field_points,
        },
        "cone_ids": matched_ids,
    }
    return payload, matched_ids


def _load_candidate_calibration_points(path: Path) -> Dict[str, Any]:
    payload = _load_yaml(path)
    left = payload.get("left_camera") or {}
    right = payload.get("right_camera") or {}
    left_image = left.get("image_points")
    left_field = left.get("field_points_m")
    right_image = right.get("image_points")
    right_field = right.get("field_points_m")
    if not all(isinstance(value, list) for value in (left_image, left_field, right_image, right_field)):
        raise ValueError("Candidate calibration YAML must include image_points and field_points_m for both cameras")
    if len(left_image) != len(left_field) or len(right_image) != len(right_field):
        raise ValueError("Candidate calibration YAML image_points and field_points_m must have matching lengths")
    if len(left_image) < 4 or len(right_image) < 4:
        raise ValueError("Candidate calibration YAML requires at least 4 point pairs per camera")
    return payload


def _candidate_click_points_from_calibration_payload(
    payload: Dict[str, Any],
) -> Dict[str, Dict[str, List[float]]] | None:
    left = payload.get("left_camera") or {}
    right = payload.get("right_camera") or {}
    left_image = left.get("image_points")
    right_image = right.get("image_points")
    left_ids = left.get("cone_ids")
    right_ids = right.get("cone_ids")
    if not all(isinstance(value, list) for value in (left_image, right_image, left_ids, right_ids)):
        return None
    if len(left_image) != len(left_ids) or len(right_image) != len(right_ids):
        return None
    if [str(value) for value in left_ids] != [str(value) for value in right_ids]:
        return None
    return {
        "left_camera": {
            str(cone_id): [float(left_image[idx][0]), float(left_image[idx][1])] for idx, cone_id in enumerate(left_ids)
        },
        "right_camera": {
            str(cone_id): [float(right_image[idx][0]), float(right_image[idx][1])]
            for idx, cone_id in enumerate(right_ids)
        },
    }


def _summarize_candidate_solve(
    left_image_points: List[List[float]],
    right_image_points: List[List[float]],
    field_points: List[List[float]],
    field_spec: FieldSpec,
) -> Dict[str, Any]:
    left_image = np.asarray(left_image_points, dtype=np.float32)
    right_image = np.asarray(right_image_points, dtype=np.float32)
    field_np = np.asarray(field_points, dtype=np.float32)
    left_h, left_rmse, left_inliers = _solve_homography(left_image, field_np)
    right_h, right_rmse, right_inliers = _solve_homography(right_image, field_np)
    matched_count = int(len(field_points))
    left_inlier_ratio = float(left_inliers / matched_count)
    right_inlier_ratio = float(right_inliers / matched_count)
    field_point_spread = summarize_field_point_spread(field_np, field_spec)
    return {
        "matched_count": matched_count,
        "left_rmse_m": float(left_rmse),
        "right_rmse_m": float(right_rmse),
        "left_inliers": int(left_inliers),
        "right_inliers": int(right_inliers),
        "left_inlier_ratio": left_inlier_ratio,
        "right_inlier_ratio": right_inlier_ratio,
        "left_homography_img_to_field": left_h.tolist(),
        "right_homography_img_to_field": right_h.tolist(),
        "field_point_spread": field_point_spread,
        "quality_warnings": build_calibration_quality_warnings(
            matched_point_count=matched_count,
            left_rmse_m=float(left_rmse),
            right_rmse_m=float(right_rmse),
            left_inlier_ratio=left_inlier_ratio,
            right_inlier_ratio=right_inlier_ratio,
            field_point_spread=field_point_spread,
        ),
    }


def _compare_candidate_to_seed(
    seed_summary: Dict[str, Any],
    candidate_summary: Dict[str, Any] | None,
    suspicious_count: int,
) -> str:
    if candidate_summary is None:
        return "insufficient_data"
    if suspicious_count > 0:
        return "degraded"

    seed_max_rmse = max(float(seed_summary["left_rmse_m"]), float(seed_summary["right_rmse_m"]))
    candidate_max_rmse = max(float(candidate_summary["left_rmse_m"]), float(candidate_summary["right_rmse_m"]))
    seed_inlier_floor = min(float(seed_summary["left_inlier_ratio"]), float(seed_summary["right_inlier_ratio"]))
    candidate_inlier_floor = min(
        float(candidate_summary["left_inlier_ratio"]),
        float(candidate_summary["right_inlier_ratio"]),
    )

    if (
        int(candidate_summary["matched_count"]) > int(seed_summary["matched_count"])
        and candidate_max_rmse <= seed_max_rmse + 0.05
        and candidate_inlier_floor >= max(0.8, seed_inlier_floor - 0.05)
    ):
        return "improved"

    if candidate_max_rmse <= seed_max_rmse + 0.15 and candidate_inlier_floor >= max(0.7, seed_inlier_floor - 0.1):
        return "equivalent"

    return "degraded"


def validate_candidate_clicks(
    guidance_payload: Dict[str, Any],
    candidate_click_points: Dict[str, Dict[str, List[float]]],
    min_points: int = 4,
) -> Dict[str, Any]:
    field = guidance_payload.get("field") or {}
    field_spec = FieldSpec(
        length_m=float(field["length_m"]),
        width_m=float(field["width_m"]),
    )
    suspicious_cones: List[Dict[str, Any]] = []
    per_cone: List[Dict[str, Any]] = []
    unclicked_recommended: List[str] = []

    for cone in guidance_payload["cones"]:
        cone_id = cone["cone_id"]
        row: Dict[str, Any] = {
            "cone_id": cone_id,
            "overall_status": cone["overall_status"],
        }
        cone_bad = False
        cone_reasons: List[str] = []

        for camera_key in ("left_camera", "right_camera"):
            point = candidate_click_points[camera_key].get(cone_id)
            camera_guide = cone[camera_key]
            if point is None:
                row[camera_key] = {"status": "missing"}
                continue

            predicted_uv = camera_guide.get("predicted_uv")
            visibility = str(camera_guide.get("visibility", "unusable"))
            if predicted_uv is None or visibility == "unusable":
                row[camera_key] = {
                    "status": "bad",
                    "reason": "clicked unusable cone",
                }
                cone_bad = True
                cone_reasons.append(f"{camera_key} unusable")
                continue

            dx = float(point[0]) - float(predicted_uv[0])
            dy = float(point[1]) - float(predicted_uv[1])
            dist = float(np.sqrt(dx * dx + dy * dy))
            warning_radius = float(
                camera_guide.get("warning_radius_px", guidance_payload["validation"]["warning_radius_px"])
            )
            bad_radius = float(camera_guide.get("bad_radius_px", guidance_payload["validation"]["bad_radius_px"]))

            if dist <= warning_radius:
                status = "good"
            elif dist <= bad_radius:
                status = "warning"
            else:
                status = "bad"
                cone_bad = True
                cone_reasons.append(f"{camera_key} {dist:.1f}px from prediction")

            row[camera_key] = {
                "status": status,
                "distance_px": dist,
                "predicted_uv": predicted_uv,
                "clicked_uv": [float(point[0]), float(point[1])],
                "visibility": visibility,
            }

        if cone["overall_status"] == "recommended":
            if (
                cone_id not in candidate_click_points["left_camera"]
                or cone_id not in candidate_click_points["right_camera"]
            ):
                unclicked_recommended.append(cone_id)

        if cone_bad:
            suspicious_cones.append(
                {
                    "cone_id": cone_id,
                    "overall_status": cone["overall_status"],
                    "reasons": cone_reasons,
                }
            )
        per_cone.append(row)

    candidate_payload, matched_ids = _candidate_payload_from_click_points(
        guidance_payload=guidance_payload,
        click_points=candidate_click_points,
        min_points=min_points,
    )

    candidate_summary = None
    notes: List[str] = []
    if candidate_payload is not None:
        candidate_summary = _summarize_candidate_solve(
            left_image_points=candidate_payload["left_camera"]["image_points"],
            right_image_points=candidate_payload["right_camera"]["image_points"],
            field_points=candidate_payload["left_camera"]["field_points_m"],
            field_spec=field_spec,
        )
        candidate_summary["matched_cone_ids"] = matched_ids
    else:
        notes.append(f"Need at least {min_points} matched cone IDs across both cameras for provisional solve.")

    return {
        "status": "ok",
        "generated_at_utc": now_utc_iso(),
        "matched_count": len(matched_ids),
        "matched_cone_ids": matched_ids,
        "unclicked_recommended_cones": unclicked_recommended,
        "suspicious_cones": suspicious_cones,
        "suspicious_count": len(suspicious_cones),
        "seed_summary": guidance_payload["seed"],
        "candidate_summary": candidate_summary,
        "quality_vs_seed": _compare_candidate_to_seed(
            seed_summary=guidance_payload["seed"],
            candidate_summary=candidate_summary,
            suspicious_count=len(suspicious_cones),
        ),
        "notes": notes,
        "per_cone": per_cone,
    }


def validate_candidate_calibration_points(
    guidance_payload: Dict[str, Any],
    candidate_calibration_points_path: Path,
) -> Dict[str, Any]:
    payload = _load_candidate_calibration_points(candidate_calibration_points_path)
    candidate_click_points = _candidate_click_points_from_calibration_payload(payload)
    if candidate_click_points is not None:
        report = validate_candidate_clicks(
            guidance_payload=guidance_payload,
            candidate_click_points=candidate_click_points,
            min_points=4,
        )
        report["notes"].append("Per-cone validation derived from calibration YAML cone_ids.")
        return report

    field = guidance_payload.get("field") or {}
    field_spec = FieldSpec(
        length_m=float(field["length_m"]),
        width_m=float(field["width_m"]),
    )
    left = payload["left_camera"]
    right = payload["right_camera"]
    candidate_summary = _summarize_candidate_solve(
        left_image_points=list(left["image_points"]),
        right_image_points=list(right["image_points"]),
        field_points=list(left["field_points_m"]),
        field_spec=field_spec,
    )
    return {
        "status": "ok",
        "generated_at_utc": now_utc_iso(),
        "matched_count": int(candidate_summary["matched_count"]),
        "matched_cone_ids": [],
        "unclicked_recommended_cones": [],
        "suspicious_cones": [],
        "suspicious_count": 0,
        "seed_summary": guidance_payload["seed"],
        "candidate_summary": candidate_summary,
        "quality_vs_seed": _compare_candidate_to_seed(
            seed_summary=guidance_payload["seed"],
            candidate_summary=candidate_summary,
            suspicious_count=0,
        ),
        "notes": [
            "Per-cone suspicion analysis is unavailable without cone IDs.",
            "Use --candidate-click-points for detailed suspicious-cone reporting.",
        ],
        "per_cone": [],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and validate seeded calibration guidance.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Build guidance JSON and optional annotated guides.")
    prepare.add_argument("--cone-layout", type=Path, default=_default_cone_layout_path())
    prepare.add_argument("--seed-click-points", type=Path, default=_default_seed_click_points_path())
    prepare.add_argument("--field-spec", type=Path, default=_default_field_spec_path())
    prepare.add_argument("--left-image", type=Path, required=True)
    prepare.add_argument("--right-image", type=Path, required=True)
    prepare.add_argument("--out-json", type=Path, required=True)
    prepare.add_argument("--left-guide-image", type=Path, default=None)
    prepare.add_argument("--right-guide-image", type=Path, default=None)
    prepare.add_argument("--edge-margin-px", type=float, default=35.0)
    prepare.add_argument("--warning-radius-px", type=float, default=28.0)
    prepare.add_argument("--bad-radius-px", type=float, default=56.0)

    validate = subparsers.add_parser(
        "validate", help="Validate candidate clicks or calibration YAML against seed guidance."
    )
    validate.add_argument("--guidance-json", type=Path, required=True)
    validate.add_argument("--candidate-click-points", type=Path, default=None)
    validate.add_argument("--candidate-calibration-points", type=Path, default=None)
    validate.add_argument("--out-json", type=Path, default=None)
    validate.add_argument("--min-points", type=int, default=4)
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "prepare":
        guidance = prepare_guidance_payload(
            cone_layout_path=args.cone_layout,
            seed_click_points_path=args.seed_click_points,
            field_spec_path=args.field_spec,
            left_image_path=args.left_image,
            right_image_path=args.right_image,
            edge_margin_px=float(args.edge_margin_px),
            warning_radius_px=float(args.warning_radius_px),
            bad_radius_px=float(args.bad_radius_px),
        )
        _write_json(args.out_json, guidance)
        if args.left_guide_image is not None:
            _draw_guide_image(args.left_image, guidance, "left_camera", args.left_guide_image)
        if args.right_guide_image is not None:
            _draw_guide_image(args.right_image, guidance, "right_camera", args.right_guide_image)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "output": str(args.out_json),
                    "recommended_click_order": guidance["recommended_click_order"],
                    "seed_cone_ids": guidance["seed"]["cone_ids"],
                },
                indent=2,
            )
        )
        return 0

    guidance_payload = json.loads(args.guidance_json.read_text(encoding="utf-8"))
    if args.candidate_click_points is None and args.candidate_calibration_points is None:
        raise SystemExit("validate requires --candidate-click-points or --candidate-calibration-points")

    if args.candidate_click_points is not None:
        click_points = load_click_points(args.candidate_click_points)
        report = validate_candidate_clicks(
            guidance_payload=guidance_payload,
            candidate_click_points=click_points,
            min_points=int(args.min_points),
        )
    else:
        report = validate_candidate_calibration_points(
            guidance_payload=guidance_payload,
            candidate_calibration_points_path=args.candidate_calibration_points,
        )

    if args.out_json is not None:
        _write_json(args.out_json, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
