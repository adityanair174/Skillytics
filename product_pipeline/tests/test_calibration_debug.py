import json
from pathlib import Path

from product_pipeline.calibration_debug import main


def test_calibration_debug_exports_review_pack(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = tmp_path / "calibration_debug"

    rc = main(
        [
            "--left-video",
            str(root / "samples" / "tiny_left.mp4"),
            "--right-video",
            str(root / "samples" / "tiny_right.mp4"),
            "--frame-index",
            "0",
            "--calibration-points",
            str(root / "samples" / "tiny_calibration_points.yaml"),
            "--field-spec",
            str(root / "calibration" / "field_template.yaml"),
            "--out-dir",
            str(out_dir),
            "--detection-mode",
            "mock",
        ]
    )

    assert rc == 0
    assert (out_dir / "left_reprojection_debug.png").exists()
    assert (out_dir / "right_reprojection_debug.png").exists()
    assert (out_dir / "field_map_probe.png").exists()
    report = json.loads((out_dir / "projection_probe_report.json").read_text(encoding="utf-8"))
    assert report["solve_summary"]["quality"]["matched_point_count"] == 4
    assert report["solve_summary"]["left_camera"]["inlier_cone_ids"] == ["C01", "C02", "C03", "C04"]
    assert report["probe_summary"]["left_camera_probe_count"] >= 1
    assert report["probe_summary"]["right_camera_probe_count"] >= 1
    assert report["probe_summary"]["status"] == "ok"
    assert report["outputs"]["left_reprojection_debug"].endswith("left_reprojection_debug.png")


def test_calibration_debug_marks_no_probes_when_detection_disabled(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = tmp_path / "calibration_debug_none"

    rc = main(
        [
            "--left-video",
            str(root / "samples" / "tiny_left.mp4"),
            "--right-video",
            str(root / "samples" / "tiny_right.mp4"),
            "--frame-index",
            "0",
            "--calibration-points",
            str(root / "samples" / "tiny_calibration_points.yaml"),
            "--field-spec",
            str(root / "calibration" / "field_template.yaml"),
            "--out-dir",
            str(out_dir),
            "--detection-mode",
            "none",
        ]
    )

    assert rc == 0
    report = json.loads((out_dir / "projection_probe_report.json").read_text(encoding="utf-8"))
    assert report["probe_summary"]["status"] == "no_probes"
    assert report["probe_summary"]["left_camera_probe_count"] == 0
    assert report["probe_summary"]["right_camera_probe_count"] == 0
