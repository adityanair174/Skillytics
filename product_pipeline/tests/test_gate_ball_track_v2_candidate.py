import json
from pathlib import Path

from product_pipeline.research.gate_ball_track_v2_candidate import gate_candidate, main


def _write_summary(path: Path, *, recall: float, oof_frames: int, oof_rate: float, occ_rate: float) -> None:
    path.write_text(
        json.dumps(
            {
                "micro_metrics": {
                    "visible_recall": recall,
                    "out_of_frame_false_positive_frames": oof_frames,
                    "out_of_frame_false_positive_rate": oof_rate,
                    "occluded_false_positive_rate": occ_rate,
                }
            }
        ),
        encoding="utf-8",
    )


def test_gate_candidate_passes_when_recall_and_fp_thresholds_hold(tmp_path: Path) -> None:
    summary = tmp_path / "summary.json"
    compare = tmp_path / "compare.json"
    _write_summary(summary, recall=0.81, oof_frames=24, oof_rate=0.08, occ_rate=0.25)
    compare.write_text(json.dumps({"regressed_clip_ids": []}), encoding="utf-8")

    gate = gate_candidate(candidate_summary_json=summary, compare_json=compare)

    assert gate["passed"] is True
    assert all(check["passed"] for check in gate["checks"])


def test_gate_candidate_fails_for_oof_fp_explosion(tmp_path: Path) -> None:
    summary = tmp_path / "summary.json"
    compare = tmp_path / "compare.json"
    _write_summary(summary, recall=0.82, oof_frames=172, oof_rate=0.49, occ_rate=0.25)
    compare.write_text(json.dumps({"regressed_clip_ids": []}), encoding="utf-8")

    gate = gate_candidate(candidate_summary_json=summary, compare_json=compare)

    assert gate["passed"] is False
    failed = {check["name"] for check in gate["checks"] if not check["passed"]}
    assert "out_of_frame_false_positive_frames" in failed
    assert "out_of_frame_false_positive_rate" in failed


def test_gate_candidate_cli_returns_nonzero_on_fail(tmp_path: Path) -> None:
    summary = tmp_path / "summary.json"
    out_json = tmp_path / "gate.json"
    _write_summary(summary, recall=0.60, oof_frames=10, oof_rate=0.05, occ_rate=0.10)

    exit_code = main(
        [
            "--candidate-summary-json",
            str(summary),
            "--out-json",
            str(out_json),
        ]
    )

    assert exit_code == 2
    payload = json.loads(out_json.read_text())
    assert payload["passed"] is False
