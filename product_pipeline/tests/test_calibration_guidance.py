from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from product_pipeline.calibration_builder import load_cone_layout
from product_pipeline.calibration_guidance import (
    prepare_guidance_payload,
    validate_candidate_calibration_points,
    validate_candidate_clicks,
)


def _write_image(path: Path, width: int, height: int) -> None:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    ok = cv2.imwrite(str(path), image)
    assert ok


def _write_synthetic_layout(path: Path) -> None:
    path.write_text(
        """
field:
  length_m: 100.0
  width_m: 60.0
cones:
  - cone_id: C01
    x_m: 0.0
    y_m: 0.0
  - cone_id: C02
    x_m: 50.0
    y_m: 0.0
  - cone_id: C03
    x_m: 50.0
    y_m: 30.0
  - cone_id: C04
    x_m: 0.0
    y_m: 30.0
  - cone_id: C05
    x_m: 25.0
    y_m: 15.0
  - cone_id: C06
    x_m: 90.0
    y_m: 50.0
  - cone_id: C07
    x_m: 48.0
    y_m: 15.0
""".strip()
        + "\n",
        encoding="utf-8",
    )


def _write_synthetic_field_spec(path: Path) -> None:
    path.write_text(
        """
field:
  length_m: 100.0
  width_m: 60.0
""".strip()
        + "\n",
        encoding="utf-8",
    )


def _write_synthetic_seed_clicks(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "left_camera": [
                    {"cone_id": "C01", "u": 20.0, "v": 10.0},
                    {"cone_id": "C02", "u": 180.0, "v": 10.0},
                    {"cone_id": "C03", "u": 180.0, "v": 110.0},
                    {"cone_id": "C04", "u": 20.0, "v": 110.0},
                ],
                "right_camera": [
                    {"cone_id": "C01", "u": 20.0, "v": 10.0},
                    {"cone_id": "C02", "u": 180.0, "v": 10.0},
                    {"cone_id": "C03", "u": 180.0, "v": 110.0},
                    {"cone_id": "C04", "u": 20.0, "v": 110.0},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _synthetic_click_dict(include_center: bool, far_from_prediction: bool = False) -> dict:
    left = {
        "C01": [20.0, 10.0],
        "C02": [180.0, 10.0],
        "C03": [180.0, 110.0],
        "C04": [20.0, 110.0],
    }
    right = dict(left)
    if include_center:
        center = [160.0, 90.0] if far_from_prediction else [100.0, 60.0]
        left["C05"] = list(center)
        right["C05"] = list(center)
    return {
        "left_camera": left,
        "right_camera": right,
    }


def test_prepare_guidance_payload_marks_visible_edge_and_unusable(tmp_path: Path) -> None:
    cone_layout = tmp_path / "cone_layout.yaml"
    field_spec = tmp_path / "field.yaml"
    seed_clicks = tmp_path / "seed_clicks.json"
    left_image = tmp_path / "left.png"
    right_image = tmp_path / "right.png"

    _write_synthetic_layout(cone_layout)
    _write_synthetic_field_spec(field_spec)
    _write_synthetic_seed_clicks(seed_clicks)
    _write_image(left_image, width=200, height=120)
    _write_image(right_image, width=200, height=120)

    guidance = prepare_guidance_payload(
        cone_layout_path=cone_layout,
        seed_click_points_path=seed_clicks,
        field_spec_path=field_spec,
        left_image_path=left_image,
        right_image_path=right_image,
        edge_margin_px=30.0,
        warning_radius_px=20.0,
        bad_radius_px=40.0,
    )

    cone_map = {row["cone_id"]: row for row in guidance["cones"]}

    assert guidance["seed"]["cone_ids"] == ["C01", "C02", "C03", "C04"]
    assert cone_map["C05"]["overall_status"] == "recommended"
    assert cone_map["C06"]["overall_status"] == "unusable"
    assert cone_map["C07"]["overall_status"] == "optional"
    assert guidance["recommended_click_order"] == ["C05"]


def test_validate_candidate_clicks_flags_far_off_prediction(tmp_path: Path) -> None:
    cone_layout = tmp_path / "cone_layout.yaml"
    field_spec = tmp_path / "field.yaml"
    seed_clicks = tmp_path / "seed_clicks.json"
    left_image = tmp_path / "left.png"
    right_image = tmp_path / "right.png"

    _write_synthetic_layout(cone_layout)
    _write_synthetic_field_spec(field_spec)
    _write_synthetic_seed_clicks(seed_clicks)
    _write_image(left_image, width=200, height=120)
    _write_image(right_image, width=200, height=120)

    guidance = prepare_guidance_payload(
        cone_layout_path=cone_layout,
        seed_click_points_path=seed_clicks,
        field_spec_path=field_spec,
        left_image_path=left_image,
        right_image_path=right_image,
        edge_margin_px=30.0,
        warning_radius_px=20.0,
        bad_radius_px=40.0,
    )

    report = validate_candidate_clicks(
        guidance_payload=guidance,
        candidate_click_points=_synthetic_click_dict(include_center=True, far_from_prediction=True),
        min_points=4,
    )

    assert report["suspicious_count"] == 1
    assert report["suspicious_cones"][0]["cone_id"] == "C05"
    assert report["quality_vs_seed"] == "degraded"


def test_validate_candidate_clicks_accepts_guided_expansion(tmp_path: Path) -> None:
    cone_layout = tmp_path / "cone_layout.yaml"
    field_spec = tmp_path / "field.yaml"
    seed_clicks = tmp_path / "seed_clicks.json"
    left_image = tmp_path / "left.png"
    right_image = tmp_path / "right.png"

    _write_synthetic_layout(cone_layout)
    _write_synthetic_field_spec(field_spec)
    _write_synthetic_seed_clicks(seed_clicks)
    _write_image(left_image, width=200, height=120)
    _write_image(right_image, width=200, height=120)

    guidance = prepare_guidance_payload(
        cone_layout_path=cone_layout,
        seed_click_points_path=seed_clicks,
        field_spec_path=field_spec,
        left_image_path=left_image,
        right_image_path=right_image,
        edge_margin_px=30.0,
        warning_radius_px=20.0,
        bad_radius_px=40.0,
    )

    report = validate_candidate_clicks(
        guidance_payload=guidance,
        candidate_click_points=_synthetic_click_dict(include_center=True, far_from_prediction=False),
        min_points=4,
    )

    assert report["suspicious_count"] == 0
    assert report["candidate_summary"] is not None
    assert report["quality_vs_seed"] == "improved"


def test_real_asset_guidance_rejects_noisy_16_point_payload() -> None:
    root = Path(__file__).resolve().parents[1]
    guidance = prepare_guidance_payload(
        cone_layout_path=root / "calibration" / "cone_layout.template.yaml",
        seed_click_points_path=root / "calibration" / "existing_clicks.json",
        field_spec_path=root / "calibration" / "field_37_25x27_75.yaml",
        left_image_path=root / "calibration" / "cam0_marking_frame.png",
        right_image_path=root / "calibration" / "cam1_marking_frame.png",
        edge_margin_px=35.0,
        warning_radius_px=28.0,
        bad_radius_px=56.0,
    )

    recommended = set(guidance["recommended_click_order"])
    assert not recommended.intersection({"C10", "C11", "C12", "C13", "C14", "C16"})

    layout = load_cone_layout(root / "calibration" / "cone_layout.template.yaml")
    noisy = json.loads(
        json.dumps(_load_candidate_from_full_yaml(root / "calibration" / "calibration_points_16pt.yaml", layout))
    )
    report = validate_candidate_clicks(
        guidance_payload=guidance,
        candidate_click_points=noisy,
        min_points=4,
    )

    assert report["suspicious_count"] >= 1
    assert report["quality_vs_seed"] == "degraded"


def test_validate_candidate_calibration_points_uses_cone_ids_for_per_cone_validation(tmp_path: Path) -> None:
    cone_layout = tmp_path / "cone_layout.yaml"
    field_spec = tmp_path / "field.yaml"
    seed_clicks = tmp_path / "seed_clicks.json"
    left_image = tmp_path / "left.png"
    right_image = tmp_path / "right.png"
    candidate = tmp_path / "candidate.yaml"

    _write_synthetic_layout(cone_layout)
    _write_synthetic_field_spec(field_spec)
    _write_synthetic_seed_clicks(seed_clicks)
    _write_image(left_image, width=200, height=120)
    _write_image(right_image, width=200, height=120)

    guidance = prepare_guidance_payload(
        cone_layout_path=cone_layout,
        seed_click_points_path=seed_clicks,
        field_spec_path=field_spec,
        left_image_path=left_image,
        right_image_path=right_image,
        edge_margin_px=30.0,
        warning_radius_px=20.0,
        bad_radius_px=40.0,
    )

    candidate.write_text(
        """
field:
  length_m: 100.0
  width_m: 60.0
left_camera:
  image_size_px:
    width_px: 200
    height_px: 120
  cone_ids:
    - C01
    - C02
    - C03
    - C04
    - C05
  image_points:
    - [20.0, 10.0]
    - [180.0, 10.0]
    - [180.0, 110.0]
    - [20.0, 110.0]
    - [100.0, 60.0]
  field_points_m:
    - [0.0, 0.0]
    - [50.0, 0.0]
    - [50.0, 30.0]
    - [0.0, 30.0]
    - [25.0, 15.0]
right_camera:
  image_size_px:
    width_px: 200
    height_px: 120
  cone_ids:
    - C01
    - C02
    - C03
    - C04
    - C05
  image_points:
    - [20.0, 10.0]
    - [180.0, 10.0]
    - [180.0, 110.0]
    - [20.0, 110.0]
    - [100.0, 60.0]
  field_points_m:
    - [0.0, 0.0]
    - [50.0, 0.0]
    - [50.0, 30.0]
    - [0.0, 30.0]
    - [25.0, 15.0]
""".strip()
        + "\n",
        encoding="utf-8",
    )

    report = validate_candidate_calibration_points(guidance, candidate)
    assert report["quality_vs_seed"] == "improved"
    assert "Per-cone validation derived from calibration YAML cone_ids." in report["notes"]
    assert report["matched_cone_ids"] == ["C01", "C02", "C03", "C04", "C05"]


def _load_candidate_from_full_yaml(path: Path, layout: dict) -> dict:
    payload = json.loads(json.dumps(_yaml_to_obj(path)))
    cone_order = list(layout["cone_order"])
    left_points = payload["left_camera"]["image_points"]
    right_points = payload["right_camera"]["image_points"]
    assert len(left_points) == len(cone_order)
    assert len(right_points) == len(cone_order)
    return {
        "left_camera": {
            cone_id: [float(left_points[idx][0]), float(left_points[idx][1])] for idx, cone_id in enumerate(cone_order)
        },
        "right_camera": {
            cone_id: [float(right_points[idx][0]), float(right_points[idx][1])]
            for idx, cone_id in enumerate(cone_order)
        },
    }


def _yaml_to_obj(path: Path) -> dict:
    import yaml

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict)
    return data
