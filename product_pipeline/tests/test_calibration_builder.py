from pathlib import Path

import pytest

from product_pipeline.calibration_builder import (
    build_calibration_points_payload,
    load_click_points,
    load_cone_layout,
    save_calibration_points,
)


def test_load_cone_layout_rejects_duplicate_cone_ids(tmp_path: Path) -> None:
    path = tmp_path / "cones.yaml"
    path.write_text(
        """
field:
  length_m: 37.25
  width_m: 27.75
cones:
  - cone_id: C01
    x_m: 0.0
    y_m: 0.0
  - cone_id: C01
    x_m: 10.0
    y_m: 10.0
""".strip()
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate cone_id"):
        load_cone_layout(path)


def test_build_calibration_points_rejects_unmatched_ids(tmp_path: Path) -> None:
    cone_layout_path = tmp_path / "cone_layout.yaml"
    click_path = tmp_path / "click.json"

    cone_layout_path.write_text(
        """
field:
  length_m: 37.25
  width_m: 27.75
cones:
  - cone_id: C01
    x_m: 0.0
    y_m: 0.0
  - cone_id: C02
    x_m: 10.0
    y_m: 5.0
  - cone_id: C03
    x_m: 20.0
    y_m: 10.0
  - cone_id: C04
    x_m: 30.0
    y_m: 15.0
""".strip()
        + "\n",
        encoding="utf-8",
    )
    click_path.write_text(
        """
left_camera:
  - cone_id: C01
    u: 100
    v: 200
  - cone_id: C02
    u: 110
    v: 210
  - cone_id: C03
    u: 120
    v: 220
  - cone_id: C04
    u: 130
    v: 230
right_camera:
  - cone_id: C01
    u: 300
    v: 400
  - cone_id: C02
    u: 310
    v: 410
  - cone_id: C04
    u: 330
    v: 430
""".strip()
        + "\n",
        encoding="utf-8",
    )

    layout = load_cone_layout(cone_layout_path)
    clicks = load_click_points(click_path)

    with pytest.raises(ValueError, match="cone IDs must match"):
        build_calibration_points_payload(layout, clicks, min_points=4, require_matching_ids=True)


def test_build_calibration_points_rejects_unknown_ids(tmp_path: Path) -> None:
    cone_layout_path = tmp_path / "cone_layout.yaml"
    click_path = tmp_path / "click.json"

    cone_layout_path.write_text(
        """
field:
  length_m: 37.25
  width_m: 27.75
cones:
  - cone_id: C01
    x_m: 0.0
    y_m: 0.0
  - cone_id: C02
    x_m: 10.0
    y_m: 5.0
  - cone_id: C03
    x_m: 20.0
    y_m: 10.0
  - cone_id: C04
    x_m: 30.0
    y_m: 15.0
""".strip()
        + "\n",
        encoding="utf-8",
    )
    click_path.write_text(
        """
left_camera:
  - cone_id: C01
    u: 100
    v: 200
  - cone_id: C02
    u: 110
    v: 210
  - cone_id: C03
    u: 120
    v: 220
  - cone_id: C04
    u: 130
    v: 230
  - cone_id: C99
    u: 999
    v: 999
right_camera:
  - cone_id: C01
    u: 300
    v: 400
  - cone_id: C02
    u: 310
    v: 410
  - cone_id: C03
    u: 320
    v: 420
  - cone_id: C04
    u: 330
    v: 430
  - cone_id: C99
    u: 990
    v: 990
""".strip()
        + "\n",
        encoding="utf-8",
    )

    layout = load_cone_layout(cone_layout_path)
    clicks = load_click_points(click_path)

    with pytest.raises(ValueError, match="missing from cone layout"):
        build_calibration_points_payload(layout, clicks, min_points=4, require_matching_ids=True)


def test_build_calibration_points_uses_layout_order_deterministically(tmp_path: Path) -> None:
    cone_layout_path = tmp_path / "cone_layout.yaml"
    click_path = tmp_path / "click.json"

    cone_layout_path.write_text(
        """
field:
  length_m: 50.0
  width_m: 30.0
cones:
  - cone_id: C02
    x_m: 20.0
    y_m: 10.0
  - cone_id: C01
    x_m: 10.0
    y_m: 5.0
  - cone_id: C03
    x_m: 30.0
    y_m: 15.0
  - cone_id: C04
    x_m: 40.0
    y_m: 20.0
""".strip()
        + "\n",
        encoding="utf-8",
    )
    click_path.write_text(
        """
left_camera:
  - cone_id: C01
    u: 101
    v: 201
  - cone_id: C02
    u: 102
    v: 202
  - cone_id: C03
    u: 103
    v: 203
  - cone_id: C04
    u: 104
    v: 204
right_camera:
  - cone_id: C01
    u: 301
    v: 401
  - cone_id: C02
    u: 302
    v: 402
  - cone_id: C03
    u: 303
    v: 403
  - cone_id: C04
    u: 304
    v: 404
""".strip()
        + "\n",
        encoding="utf-8",
    )

    layout = load_cone_layout(cone_layout_path)
    clicks = load_click_points(click_path)
    payload = build_calibration_points_payload(layout, clicks, min_points=4, require_matching_ids=True)

    assert payload["left_camera"]["cone_ids"] == ["C02", "C01", "C03", "C04"]
    assert payload["left_camera"]["image_points"][0] == [102.0, 202.0]
    assert payload["left_camera"]["field_points_m"][0] == [20.0, 10.0]


def test_build_calibration_points_preserves_cone_ids_and_image_sizes_in_saved_artifact(tmp_path: Path) -> None:
    cone_layout_path = tmp_path / "cone_layout.yaml"
    click_path = tmp_path / "clicks.yaml"
    out_path = tmp_path / "calibration_points.yaml"

    cone_layout_path.write_text(
        """
field:
  length_m: 50.0
  width_m: 30.0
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
""".strip()
        + "\n",
        encoding="utf-8",
    )
    click_path.write_text(
        """
image_sizes:
  left_camera:
    width_px: 1920
    height_px: 1080
  right_camera:
    width_px: 1920
    height_px: 1080
left_camera:
  - cone_id: C01
    u: 100
    v: 200
  - cone_id: C02
    u: 200
    v: 200
  - cone_id: C03
    u: 200
    v: 300
  - cone_id: C04
    u: 100
    v: 300
right_camera:
  - cone_id: C01
    u: 120
    v: 210
  - cone_id: C02
    u: 220
    v: 210
  - cone_id: C03
    u: 220
    v: 310
  - cone_id: C04
    u: 120
    v: 310
""".strip()
        + "\n",
        encoding="utf-8",
    )

    layout = load_cone_layout(cone_layout_path)
    clicks = load_click_points(click_path)
    payload = build_calibration_points_payload(layout, clicks, min_points=4, require_matching_ids=True)
    save_calibration_points(payload, out_path)

    saved = out_path.read_text(encoding="utf-8")
    assert "cone_ids:" in saved
    assert "image_size_px:" in saved
    assert "C01" in saved
    assert "width_px: 1920" in saved
