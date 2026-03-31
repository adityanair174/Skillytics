from pathlib import Path

import pytest

from product_pipeline.run_game import main


def test_calibration_gate_hard_fail(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    bad_points = tmp_path / "bad_points.yaml"
    bad_points.write_text(
        """
field:
  length_m: 50.0
  width_m: 30.0
left_camera:
  image_points:
    - [0.0, 0.0]
    - [100.0, 0.0]
    - [100.0, 60.0]
    - [0.0, 60.0]
    - [50.0, 30.0]
  field_points_m:
    - [0.0, 0.0]
    - [50.0, 0.0]
    - [50.0, 30.0]
    - [0.0, 30.0]
    - [45.0, 28.0]
right_camera:
  image_points:
    - [10.0, 0.0]
    - [110.0, 0.0]
    - [110.0, 60.0]
    - [10.0, 60.0]
    - [60.0, 30.0]
  field_points_m:
    - [0.0, 0.0]
    - [50.0, 0.0]
    - [50.0, 30.0]
    - [0.0, 30.0]
    - [45.0, 28.0]
""".strip()
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Calibration quality gate failed"):
        main(
            [
                "--left-video",
                str(root / "samples" / "tiny_left.mp4"),
                "--right-video",
                str(root / "samples" / "tiny_right.mp4"),
                "--calibration-points",
                str(bad_points),
                "--field-spec",
                str(root / "calibration" / "field_template.yaml"),
                "--right-offset-frames",
                "0",
                "--detection-mode",
                "mock",
                "--calibration-rmse-hard-fail-m",
                "0.5",
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )
