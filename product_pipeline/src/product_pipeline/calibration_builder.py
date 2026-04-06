from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import yaml


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def load_cone_layout(path: Path) -> Dict[str, Any]:
    payload = _load_yaml(path)

    field_data = payload.get("field", payload)
    length_m = float(field_data.get("length_m", 0.0))
    width_m = float(field_data.get("width_m", 0.0))
    if length_m <= 0.0 or width_m <= 0.0:
        raise ValueError("field.length_m and field.width_m must be positive")

    cones_raw = payload.get("cones")
    if not isinstance(cones_raw, list) or not cones_raw:
        raise ValueError("cone layout must contain a non-empty cones list")

    cone_order: List[str] = []
    cone_to_xy: Dict[str, List[float]] = {}
    for idx, item in enumerate(cones_raw):
        if not isinstance(item, dict):
            raise ValueError(f"cones[{idx}] must be a mapping")
        cone_id = str(item.get("cone_id", "")).strip()
        if not cone_id:
            raise ValueError(f"cones[{idx}].cone_id is required")
        if cone_id in cone_to_xy:
            raise ValueError(f"Duplicate cone_id found: {cone_id}")
        x_m = float(item.get("x_m"))
        y_m = float(item.get("y_m"))
        if x_m < 0.0 or x_m > length_m or y_m < 0.0 or y_m > width_m:
            raise ValueError(
                f"Cone {cone_id} is outside field bounds: "
                f"({x_m}, {y_m}) not in [0,{length_m}]x[0,{width_m}]"
            )
        cone_order.append(cone_id)
        cone_to_xy[cone_id] = [x_m, y_m]

    return {
        "field": {"length_m": length_m, "width_m": width_m},
        "cone_order": cone_order,
        "cone_to_xy": cone_to_xy,
    }


def load_click_points(path: Path) -> Dict[str, Any]:
    payload = _load_yaml(path)

    out: Dict[str, Any] = {"left_camera": {}, "right_camera": {}, "image_sizes": {}}
    for camera_key in ("left_camera", "right_camera"):
        entries = payload.get(camera_key)
        if not isinstance(entries, list):
            raise ValueError(f"{camera_key} must be a list")

        camera_points: Dict[str, List[float]] = {}
        for idx, row in enumerate(entries):
            if not isinstance(row, dict):
                raise ValueError(f"{camera_key}[{idx}] must be a mapping")
            cone_id = str(row.get("cone_id", "")).strip()
            if not cone_id:
                raise ValueError(f"{camera_key}[{idx}].cone_id is required")
            if cone_id in camera_points:
                raise ValueError(f"Duplicate cone_id {cone_id} in {camera_key}")
            u = float(row.get("u"))
            v = float(row.get("v"))
            camera_points[cone_id] = [u, v]
        out[camera_key] = camera_points

    image_sizes = payload.get("image_sizes")
    if image_sizes is not None:
        if not isinstance(image_sizes, dict):
            raise ValueError("image_sizes must be a mapping when provided")
        parsed_sizes: Dict[str, Dict[str, int]] = {}
        for camera_key in ("left_camera", "right_camera"):
            camera_size = image_sizes.get(camera_key)
            if camera_size is None:
                continue
            if not isinstance(camera_size, dict):
                raise ValueError(f"image_sizes.{camera_key} must be a mapping")
            width = int(camera_size.get("width_px"))
            height = int(camera_size.get("height_px"))
            if width <= 0 or height <= 0:
                raise ValueError(f"image_sizes.{camera_key} must be positive")
            parsed_sizes[camera_key] = {
                "width_px": width,
                "height_px": height,
            }
        out["image_sizes"] = parsed_sizes

    return out


def build_calibration_points_payload(
    cone_layout: Dict[str, Any],
    click_points: Dict[str, Dict[str, List[float]]],
    min_points: int = 4,
    require_matching_ids: bool = True,
) -> Dict[str, Any]:
    if min_points < 4:
        raise ValueError("min_points must be at least 4")

    cone_order = list(cone_layout["cone_order"])
    cone_to_xy = dict(cone_layout["cone_to_xy"])

    left_points = dict(click_points["left_camera"])
    right_points = dict(click_points["right_camera"])
    image_sizes = dict(click_points.get("image_sizes", {}))

    left_ids = set(left_points.keys())
    right_ids = set(right_points.keys())
    layout_ids = set(cone_order)

    unknown_click_ids = sorted((left_ids | right_ids) - layout_ids)
    if unknown_click_ids:
        raise ValueError(f"Click payload contains cone IDs missing from cone layout: {unknown_click_ids}")

    if require_matching_ids and left_ids != right_ids:
        only_left = sorted(left_ids - right_ids)
        only_right = sorted(right_ids - left_ids)
        raise ValueError(
            "left_camera and right_camera cone IDs must match. "
            f"Only in left: {only_left}. Only in right: {only_right}."
        )

    use_ids = [cid for cid in cone_order if cid in left_ids and cid in right_ids]
    if len(use_ids) < min_points:
        raise ValueError(
            f"Need at least {min_points} matched cone IDs across both cameras, got {len(use_ids)}."
        )

    left_image_points = [left_points[cid] for cid in use_ids]
    right_image_points = [right_points[cid] for cid in use_ids]
    field_points = [cone_to_xy[cid] for cid in use_ids]

    field = dict(cone_layout["field"])
    return {
        "field": field,
        "left_camera": {
            "cone_ids": list(use_ids),
            "image_points": left_image_points,
            "field_points_m": field_points,
            "image_size_px": image_sizes.get("left_camera"),
        },
        "right_camera": {
            "cone_ids": list(use_ids),
            "image_points": right_image_points,
            "field_points_m": field_points,
            "image_size_px": image_sizes.get("right_camera"),
        },
    }


def _saved_camera_payload(camera_payload: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "image_points": payload_list(camera_payload["image_points"]),
        "field_points_m": payload_list(camera_payload["field_points_m"]),
    }
    cone_ids = camera_payload.get("cone_ids")
    if cone_ids:
        out["cone_ids"] = [str(value) for value in cone_ids]
    image_size = camera_payload.get("image_size_px")
    if image_size:
        out["image_size_px"] = {
            "width_px": int(image_size["width_px"]),
            "height_px": int(image_size["height_px"]),
        }
    return out


def payload_list(values: List[List[float]]) -> List[List[float]]:
    return [[float(row[0]), float(row[1])] for row in values]


def _strip_non_contract_fields(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "field": payload["field"],
        "left_camera": _saved_camera_payload(payload["left_camera"]),
        "right_camera": _saved_camera_payload(payload["right_camera"]),
    }


def save_calibration_points(payload: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sanitized = _strip_non_contract_fields(payload)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(sanitized, f, sort_keys=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build canonical calibration_points.yaml from cone layout + click payload",
    )
    parser.add_argument("--cone-layout", type=Path, required=True)
    parser.add_argument("--click-points", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-points", type=int, default=4)
    parser.add_argument(
        "--allow-unmatched-cone-ids",
        action="store_true",
        help="Allow left/right click payloads to have non-identical cone IDs and use intersection.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cone_layout = load_cone_layout(args.cone_layout)
    click_points = load_click_points(args.click_points)
    payload = build_calibration_points_payload(
        cone_layout=cone_layout,
        click_points=click_points,
        min_points=int(args.min_points),
        require_matching_ids=not bool(args.allow_unmatched_cone_ids),
    )
    save_calibration_points(payload, args.out)
    print(
        yaml.safe_dump(
            {
                "status": "ok",
                "matched_cones": len(payload["left_camera"]["image_points"]),
                "output": str(args.out),
            },
            sort_keys=False,
        ).strip()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
