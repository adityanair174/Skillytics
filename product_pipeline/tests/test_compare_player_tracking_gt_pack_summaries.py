import json
from pathlib import Path

from product_pipeline.research.compare_player_tracking_gt_pack_summaries import compare_gt_pack_summaries


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _clip(
    clip_id: str,
    *,
    recall: float,
    precision: float,
    idf1: float,
    id_switches: int = 0,
    fragments: int = 0,
    fps: int = 0,
    fns: int = 0,
):
    return {
        "clip_id": clip_id,
        "label": clip_id,
        "camera": "cam0" if clip_id.endswith("0") else "cam1",
        "scenario": "anchor",
        "status": "evaluated",
        "recall": recall,
        "precision": precision,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "idf1_approx": idf1,
        "id_switches_total": id_switches,
        "fragmentation_count_total": fragments,
        "false_positives": fps,
        "false_negatives": fns,
    }


def _summary(candidate_id: str, clips, *, gate_passed: bool):
    recall_mean = sum(float(row["recall"]) for row in clips) / len(clips)
    precision_mean = sum(float(row["precision"]) for row in clips) / len(clips)
    f1_mean = sum(float(row["f1"]) for row in clips) / len(clips)
    idf1_mean = sum(float(row["idf1_approx"]) for row in clips) / len(clips)
    id_switch_mean = sum(float(row["id_switches_total"]) for row in clips) / len(clips)
    fragment_mean = sum(float(row["fragmentation_count_total"]) for row in clips) / len(clips)
    return {
        "benchmark_set": "player_tracking_v1",
        "candidate_id": candidate_id,
        "evaluated_clip_count": len(clips),
        "recall_stats": {"mean": recall_mean},
        "precision_stats": {"mean": precision_mean},
        "f1_stats": {"mean": f1_mean},
        "idf1_approx_stats": {"mean": idf1_mean},
        "id_switch_stats": {"mean": id_switch_mean},
        "fragmentation_stats": {"mean": fragment_mean},
        "promotion_gate": {
            "passed": gate_passed,
            "status": "pass" if gate_passed else "fail",
            "failures": [] if gate_passed else ["mean_recall_below_target"],
        },
        "clips": clips,
    }


def test_compare_gt_pack_summaries_promotes_gate_passing_non_regression(tmp_path: Path):
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline = _summary(
        "baseline",
        [
            _clip("clip0", recall=0.95, precision=0.92, idf1=0.91),
            _clip("clip1", recall=0.96, precision=0.93, idf1=0.92),
        ],
        gate_passed=True,
    )
    candidate = _summary(
        "candidate",
        [
            _clip("clip0", recall=0.97, precision=0.93, idf1=0.93),
            _clip("clip1", recall=0.97, precision=0.94, idf1=0.94),
        ],
        gate_passed=True,
    )
    _write_json(baseline_path, baseline)
    _write_json(candidate_path, candidate)

    comparison = compare_gt_pack_summaries(
        baseline_summary_json=baseline_path,
        candidate_summary_json=candidate_path,
    )

    assert comparison["pack_metric_deltas"]["recall_mean"]["delta"] > 0
    assert comparison["critical_regressions"] == []
    assert comparison["decision"]["status"] == "candidate_promotable"
    assert comparison["decision"]["promote_candidate"] is True
    assert comparison["decision"]["advance_candidate"] is True


def test_compare_gt_pack_summaries_advances_improvement_without_promotion_gate(tmp_path: Path):
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline = _summary(
        "baseline",
        [
            _clip("clip0", recall=0.70, precision=0.85, idf1=0.70),
            _clip("clip1", recall=0.72, precision=0.84, idf1=0.71),
        ],
        gate_passed=False,
    )
    candidate = _summary(
        "candidate",
        [
            _clip("clip0", recall=0.80, precision=0.85, idf1=0.80),
            _clip("clip1", recall=0.82, precision=0.84, idf1=0.82),
        ],
        gate_passed=False,
    )
    _write_json(baseline_path, baseline)
    _write_json(candidate_path, candidate)

    comparison = compare_gt_pack_summaries(
        baseline_summary_json=baseline_path,
        candidate_summary_json=candidate_path,
    )

    assert comparison["critical_regressions"] == []
    assert comparison["decision"]["status"] == "candidate_improves_but_not_promotable"
    assert comparison["decision"]["advance_candidate"] is True
    assert comparison["decision"]["promote_candidate"] is False
    assert "candidate_promotion_gate_not_passed" in comparison["decision"]["blockers"]


def test_compare_gt_pack_summaries_advances_identity_only_improvement(tmp_path: Path):
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline = _summary(
        "baseline",
        [
            _clip("clip0", recall=0.90, precision=0.85, idf1=0.60, id_switches=10),
            _clip("clip1", recall=0.90, precision=0.85, idf1=0.62, id_switches=8),
        ],
        gate_passed=False,
    )
    candidate = _summary(
        "candidate",
        [
            _clip("clip0", recall=0.90, precision=0.85, idf1=0.65, id_switches=8),
            _clip("clip1", recall=0.90, precision=0.85, idf1=0.66, id_switches=7),
        ],
        gate_passed=False,
    )
    _write_json(baseline_path, baseline)
    _write_json(candidate_path, candidate)

    comparison = compare_gt_pack_summaries(
        baseline_summary_json=baseline_path,
        candidate_summary_json=candidate_path,
    )

    assert comparison["critical_regressions"] == []
    assert comparison["pack_metric_deltas"]["idf1_approx_mean"]["delta"] > 0
    assert comparison["pack_metric_deltas"]["id_switches_mean"]["delta"] < 0
    assert comparison["decision"]["status"] == "candidate_improves_but_not_promotable"
    assert comparison["decision"]["advance_candidate"] is True


def test_compare_gt_pack_summaries_rejects_clip_regression(tmp_path: Path):
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline = _summary(
        "baseline",
        [
            _clip("clip0", recall=0.90, precision=0.90, idf1=0.90),
            _clip("clip1", recall=0.90, precision=0.90, idf1=0.90),
        ],
        gate_passed=False,
    )
    candidate = _summary(
        "candidate",
        [
            _clip("clip0", recall=0.91, precision=0.90, idf1=0.91),
            _clip("clip1", recall=0.80, precision=0.91, idf1=0.81, id_switches=1),
        ],
        gate_passed=False,
    )
    _write_json(baseline_path, baseline)
    _write_json(candidate_path, candidate)

    comparison = compare_gt_pack_summaries(
        baseline_summary_json=baseline_path,
        candidate_summary_json=candidate_path,
    )

    assert comparison["decision"]["status"] == "reject_candidate_regressions"
    assert comparison["decision"]["promote_candidate"] is False
    assert comparison["critical_regressions"][0]["clip_id"] == "clip1"
    assert "recall_regression" in comparison["critical_regressions"][0]["failures"]
    assert "idf1_regression" in comparison["critical_regressions"][0]["failures"]
    assert "id_switch_regression" in comparison["critical_regressions"][0]["failures"]


def test_compare_gt_pack_summaries_blocks_clip_set_mismatch(tmp_path: Path):
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline = _summary(
        "baseline",
        [
            _clip("clip0", recall=0.95, precision=0.95, idf1=0.95),
            _clip("clip1", recall=0.95, precision=0.95, idf1=0.95),
        ],
        gate_passed=True,
    )
    candidate = _summary(
        "candidate",
        [
            _clip("clip0", recall=0.98, precision=0.98, idf1=0.98),
        ],
        gate_passed=True,
    )
    _write_json(baseline_path, baseline)
    _write_json(candidate_path, candidate)

    comparison = compare_gt_pack_summaries(
        baseline_summary_json=baseline_path,
        candidate_summary_json=candidate_path,
    )

    assert comparison["evaluated_clip_counts"]["missing_in_one_summary"] == 1
    assert comparison["decision"]["status"] == "keep_baseline"
    assert "clip_set_mismatch" in comparison["decision"]["blockers"]
