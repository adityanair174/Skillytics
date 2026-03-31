import json
from pathlib import Path

from product_pipeline.run_game import main


def test_e2e_smoke(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]

    out_dir = tmp_path / "smoke_out"
    rc = main(
        [
            "--left-video",
            str(root / "samples" / "tiny_left.mp4"),
            "--right-video",
            str(root / "samples" / "tiny_right.mp4"),
            "--calibration-points",
            str(root / "samples" / "tiny_calibration_points.yaml"),
            "--field-spec",
            str(root / "calibration" / "field_template.yaml"),
            "--right-offset-frames",
            "0",
            "--detection-mode",
            "mock",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    expected = json.loads((root / "samples" / "expected_outputs_manifest.json").read_text(encoding="utf-8"))
    for name in expected["required_outputs"]:
        assert (out_dir / name).exists(), f"missing output: {name}"

    metrics = json.loads((out_dir / "player_metrics.json").read_text(encoding="utf-8"))
    assert metrics
    assert all(row["distance_m"] >= 0.0 for row in metrics)

    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["distance_quality"]["calibration_gate_passed"] is True
    assert manifest["distance_quality"]["gap_fill_max_frames"] == 45

    field_positions = json.loads((out_dir / "field_positions_timeline.json").read_text(encoding="utf-8"))
    assert "frames" in field_positions
    assert field_positions["frames"]
    assert "players" in field_positions["frames"][0]

    field_map_timeline = json.loads((out_dir / "field_map_timeline.json").read_text(encoding="utf-8"))
    assert "frames" in field_map_timeline
    assert field_map_timeline["frames"]
    assert "players" in field_map_timeline["frames"][0]

    assert (out_dir / "global_overlay.mp4").stat().st_size > 0
    assert (out_dir / "field_map_overlay.mp4").stat().st_size > 0
    assert manifest["outputs"]["field_map_timeline_json"].endswith("field_map_timeline.json")
    assert manifest["outputs"]["field_map_overlay_mp4"].endswith("field_map_overlay.mp4")
