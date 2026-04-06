from pathlib import Path

from product_pipeline.calibration_forensics import build_calibration_forensics_report


def test_calibration_forensics_flags_corrupted_shared_ids(tmp_path: Path) -> None:
    field_spec = tmp_path / "field.yaml"
    baseline = tmp_path / "baseline.yaml"
    suspect = tmp_path / "suspect.yaml"

    field_spec.write_text(
        "field:\n  length_m: 50.0\n  width_m: 30.0\n",
        encoding="utf-8",
    )
    baseline.write_text(
        """
field:
  length_m: 50.0
  width_m: 30.0
left_camera:
  image_size_px:
    width_px: 320
    height_px: 240
  cone_ids: [C01, C02, C03, C04, C05, C06]
  image_points:
    - [20.0, 20.0]
    - [140.0, 20.0]
    - [260.0, 20.0]
    - [20.0, 120.0]
    - [140.0, 120.0]
    - [260.0, 120.0]
  field_points_m:
    - [0.0, 0.0]
    - [25.0, 0.0]
    - [50.0, 0.0]
    - [0.0, 15.0]
    - [25.0, 15.0]
    - [50.0, 15.0]
right_camera:
  image_size_px:
    width_px: 320
    height_px: 240
  cone_ids: [C01, C02, C03, C04, C05, C06]
  image_points:
    - [30.0, 20.0]
    - [150.0, 20.0]
    - [270.0, 20.0]
    - [30.0, 120.0]
    - [150.0, 120.0]
    - [270.0, 120.0]
  field_points_m:
    - [0.0, 0.0]
    - [25.0, 0.0]
    - [50.0, 0.0]
    - [0.0, 15.0]
    - [25.0, 15.0]
    - [50.0, 15.0]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    suspect.write_text(
        """
field:
  length_m: 50.0
  width_m: 30.0
left_camera:
  image_size_px:
    width_px: 320
    height_px: 240
  cone_ids: [C01, C02, C03, C04, C05, C06]
  image_points:
    - [240.0, 210.0]
    - [140.0, 20.0]
    - [260.0, 20.0]
    - [20.0, 120.0]
    - [40.0, 210.0]
    - [300.0, 210.0]
  field_points_m:
    - [0.0, 0.0]
    - [25.0, 0.0]
    - [50.0, 0.0]
    - [0.0, 15.0]
    - [25.0, 15.0]
    - [50.0, 15.0]
right_camera:
  image_size_px:
    width_px: 320
    height_px: 240
  cone_ids: [C01, C02, C03, C04, C05, C06]
  image_points:
    - [260.0, 200.0]
    - [150.0, 20.0]
    - [270.0, 20.0]
    - [30.0, 120.0]
    - [50.0, 205.0]
    - [310.0, 205.0]
  field_points_m:
    - [0.0, 0.0]
    - [25.0, 0.0]
    - [50.0, 0.0]
    - [0.0, 15.0]
    - [25.0, 15.0]
    - [50.0, 15.0]
""".strip()
        + "\n",
        encoding="utf-8",
    )

    report = build_calibration_forensics_report(
        baseline_points_path=baseline,
        suspect_points_path=suspect,
        field_spec_path=field_spec,
        alignment_threshold_px=50.0,
    )

    assert report["overlap_analysis"]["corrupted_shared_cone_ids"] == ["C01", "C05", "C06"]
    assert report["overlap_analysis"]["aligned_shared_cone_ids"] == ["C02", "C03", "C04"]
    assert report["conclusion"]["status"] == "reject_suspect_artifact"

