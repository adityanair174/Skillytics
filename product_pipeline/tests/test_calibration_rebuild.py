from pathlib import Path

from product_pipeline.calibration_rebuild import evaluate_rebuild_candidate


def _write_baseline_fixture(root: Path) -> tuple[Path, Path, Path]:
    field_spec = root / "field.yaml"
    cone_layout = root / "cone_layout.yaml"
    baseline = root / "baseline.yaml"
    field_spec.write_text(
        "field:\n  length_m: 50.0\n  width_m: 60.0\n",
        encoding="utf-8",
    )
    cone_layout.write_text(
        """
field:
  length_m: 50.0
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
  - cone_id: C16
    x_m: 25.0
    y_m: 60.0
""".strip()
        + "\n",
        encoding="utf-8",
    )
    baseline.write_text(
        """
field:
  length_m: 50.0
  width_m: 60.0
calibration_evidence:
  schema_version: 2
  correspondence_provenance: measured
  held_out_validation:
    status: unavailable
    reason: Fixture calibration; no held-out truth.
left_camera:
  image_size_px:
    width_px: 240
    height_px: 240
  cone_ids: [C01, C02, C03, C04, C05]
  image_points:
    - [20.0, 20.0]
    - [220.0, 20.0]
    - [220.0, 120.0]
    - [20.0, 120.0]
    - [120.0, 70.0]
  field_points_m:
    - [0.0, 0.0]
    - [50.0, 0.0]
    - [50.0, 30.0]
    - [0.0, 30.0]
    - [25.0, 15.0]
right_camera:
  image_size_px:
    width_px: 240
    height_px: 240
  cone_ids: [C01, C02, C03, C04, C05]
  image_points:
    - [40.0, 20.0]
    - [240.0, 20.0]
    - [240.0, 120.0]
    - [40.0, 120.0]
    - [140.0, 70.0]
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
    return field_spec, cone_layout, baseline


def test_rebuild_candidate_accepts_clean_repeatable_width_extension(tmp_path: Path) -> None:
    field_spec, cone_layout, baseline = _write_baseline_fixture(tmp_path)
    repeats = tmp_path / "candidate_repeats.yaml"
    repeats.write_text(
        """
candidate_cone_id: C16
left_camera:
  repeats:
    - [120.0, 220.0]
    - [121.0, 220.0]
    - [119.0, 221.0]
right_camera:
  repeats:
    - [140.0, 220.0]
    - [141.0, 220.0]
    - [139.0, 221.0]
""".strip()
        + "\n",
        encoding="utf-8",
    )

    report = evaluate_rebuild_candidate(
        baseline_calibration_points_path=baseline,
        cone_layout_path=cone_layout,
        field_spec_path=field_spec,
        repeatability_payload_path=repeats,
    )

    assert report["accepted"] is True
    assert report["candidate_cone_id"] == "C16"
    assert report["gate_results"]["click_repeatability_ok"] is True
    assert report["gate_results"]["y_span_ratio_improved"] is True
    assert report["candidate_summary"]["matched_cone_ids"][-1] == "C16"


def test_rebuild_candidate_rejects_unstable_clicks(tmp_path: Path) -> None:
    field_spec, cone_layout, baseline = _write_baseline_fixture(tmp_path)
    repeats = tmp_path / "candidate_repeats_bad.yaml"
    repeats.write_text(
        """
candidate_cone_id: C16
left_camera:
  repeats:
    - [120.0, 220.0]
    - [135.0, 220.0]
    - [100.0, 225.0]
right_camera:
  repeats:
    - [140.0, 220.0]
    - [141.0, 220.0]
    - [139.0, 221.0]
""".strip()
        + "\n",
        encoding="utf-8",
    )

    report = evaluate_rebuild_candidate(
        baseline_calibration_points_path=baseline,
        cone_layout_path=cone_layout,
        field_spec_path=field_spec,
        repeatability_payload_path=repeats,
    )

    assert report["accepted"] is False
    assert "click_repeatability_failed" in report["failure_reasons"]
    assert report["gate_results"]["click_repeatability_ok"] is False
