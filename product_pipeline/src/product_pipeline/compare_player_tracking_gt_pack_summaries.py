from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Summary JSON must be an object: {path}")
    return payload


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _clip_map(summary: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for row in summary.get("clips", []):
        if str(row.get("status")) != "evaluated":
            continue
        clip_id = str(row.get("clip_id", "")).strip()
        if clip_id:
            out[clip_id] = row
    return out


def _stat_mean(summary: Dict[str, Any], key: str) -> float:
    return _safe_float(summary.get(key, {}).get("mean"), 0.0)


def _metric_delta(
    baseline: Dict[str, Any],
    candidate: Dict[str, Any],
    metric: str,
) -> Dict[str, float]:
    base = _safe_float(baseline.get(metric), 0.0)
    cand = _safe_float(candidate.get(metric), 0.0)
    return {
        "baseline": base,
        "candidate": cand,
        "delta": cand - base,
    }


def _gate_passed(summary: Dict[str, Any]) -> bool:
    return bool((summary.get("promotion_gate") or {}).get("passed", False))


def _critical_regressions(
    clip_deltas: List[Dict[str, Any]],
    *,
    recall_tolerance: float,
    precision_tolerance: float,
    idf1_tolerance: float,
    id_switch_tolerance: float,
) -> List[Dict[str, Any]]:
    regressions: List[Dict[str, Any]] = []
    for row in clip_deltas:
        if row.get("status") != "compared":
            continue
        failures: List[str] = []
        if _safe_float(row.get("recall_delta")) < -float(recall_tolerance):
            failures.append("recall_regression")
        if _safe_float(row.get("precision_delta")) < -float(precision_tolerance):
            failures.append("precision_regression")
        if _safe_float(row.get("idf1_approx_delta")) < -float(idf1_tolerance):
            failures.append("idf1_regression")
        if _safe_float(row.get("id_switches_delta")) > float(id_switch_tolerance):
            failures.append("id_switch_regression")
        if failures:
            regressions.append(
                {
                    "clip_id": str(row["clip_id"]),
                    "failures": failures,
                    "recall_delta": float(row["recall_delta"]),
                    "precision_delta": float(row["precision_delta"]),
                    "idf1_approx_delta": float(row["idf1_approx_delta"]),
                    "id_switches_delta": int(row["id_switches_delta"]),
                }
            )
    regressions.sort(
        key=lambda row: (
            row["recall_delta"],
            row["idf1_approx_delta"],
            -row["id_switches_delta"],
            row["clip_id"],
        )
    )
    return regressions


def _decision(
    *,
    candidate_gate_passed: bool,
    pack_metric_deltas: Dict[str, Dict[str, float]],
    regressions: List[Dict[str, Any]],
    missing_clip_count: int,
) -> Dict[str, Any]:
    recall_delta = pack_metric_deltas["recall_mean"]["delta"]
    precision_delta = pack_metric_deltas["precision_mean"]["delta"]
    idf1_delta = pack_metric_deltas["idf1_approx_mean"]["delta"]
    id_switch_delta = pack_metric_deltas["id_switches_mean"]["delta"]

    if missing_clip_count > 0:
        status = "keep_baseline"
    elif candidate_gate_passed and not regressions:
        status = "candidate_promotable"
    elif (
        not regressions
        and (
            (recall_delta > 0 and idf1_delta >= 0)
            or (
                recall_delta >= 0
                and precision_delta >= 0
                and idf1_delta > 0
                and id_switch_delta <= 0
            )
        )
    ):
        status = "candidate_improves_but_not_promotable"
    elif regressions:
        status = "reject_candidate_regressions"
    else:
        status = "keep_baseline"

    blockers: List[str] = []
    if not candidate_gate_passed:
        blockers.append("candidate_promotion_gate_not_passed")
    if regressions:
        blockers.append("critical_clip_regressions")
    if missing_clip_count > 0:
        blockers.append("clip_set_mismatch")
    if precision_delta < 0:
        blockers.append("mean_precision_regressed")
    if id_switch_delta > 0:
        blockers.append("mean_id_switches_increased")

    return {
        "status": status,
        "advance_candidate": status in {"candidate_promotable", "candidate_improves_but_not_promotable"},
        "promote_candidate": status == "candidate_promotable",
        "blockers": blockers,
        "notes": [
            "candidate_promotable still requires visual overlay review before runtime defaults change.",
            "candidate_improves_but_not_promotable means it may be useful for more mining or tuning.",
        ],
    }


def compare_gt_pack_summaries(
    *,
    baseline_summary_json: Path,
    candidate_summary_json: Path,
    recall_tolerance: float = 0.01,
    precision_tolerance: float = 0.02,
    idf1_tolerance: float = 0.01,
    id_switch_tolerance: float = 0.0,
) -> Dict[str, Any]:
    baseline = _load_json(baseline_summary_json)
    candidate = _load_json(candidate_summary_json)
    baseline_clips = _clip_map(baseline)
    candidate_clips = _clip_map(candidate)
    all_clip_ids = sorted(set(baseline_clips) | set(candidate_clips))

    clip_deltas: List[Dict[str, Any]] = []
    missing_clip_count = 0
    for clip_id in all_clip_ids:
        base = baseline_clips.get(clip_id)
        cand = candidate_clips.get(clip_id)
        if base is None or cand is None:
            missing_clip_count += 1
            clip_deltas.append(
                {
                    "clip_id": clip_id,
                    "status": "missing_in_one_summary",
                    "baseline_present": base is not None,
                    "candidate_present": cand is not None,
                }
            )
            continue

        row = {
            "clip_id": clip_id,
            "status": "compared",
            "label": str(cand.get("label", base.get("label", clip_id))),
            "camera": str(cand.get("camera", base.get("camera", "unknown"))),
            "scenario": str(cand.get("scenario", base.get("scenario", "unknown"))),
        }
        for metric in ("recall", "precision", "f1", "idf1_approx"):
            delta = _metric_delta(base, cand, metric)
            row[f"baseline_{metric}"] = delta["baseline"]
            row[f"candidate_{metric}"] = delta["candidate"]
            row[f"{metric}_delta"] = delta["delta"]

        for metric in ("id_switches_total", "fragmentation_count_total", "false_positives", "false_negatives"):
            base_value = _safe_int(base.get(metric), 0)
            cand_value = _safe_int(cand.get(metric), 0)
            row[f"baseline_{metric}"] = base_value
            row[f"candidate_{metric}"] = cand_value
            row[f"{metric}_delta"] = cand_value - base_value

        row["id_switches_delta"] = row["id_switches_total_delta"]
        clip_deltas.append(row)

    pack_metric_deltas = {
        "recall_mean": {
            "baseline": _stat_mean(baseline, "recall_stats"),
            "candidate": _stat_mean(candidate, "recall_stats"),
        },
        "precision_mean": {
            "baseline": _stat_mean(baseline, "precision_stats"),
            "candidate": _stat_mean(candidate, "precision_stats"),
        },
        "f1_mean": {
            "baseline": _stat_mean(baseline, "f1_stats"),
            "candidate": _stat_mean(candidate, "f1_stats"),
        },
        "idf1_approx_mean": {
            "baseline": _stat_mean(baseline, "idf1_approx_stats"),
            "candidate": _stat_mean(candidate, "idf1_approx_stats"),
        },
        "id_switches_mean": {
            "baseline": _stat_mean(baseline, "id_switch_stats"),
            "candidate": _stat_mean(candidate, "id_switch_stats"),
        },
        "fragmentation_mean": {
            "baseline": _stat_mean(baseline, "fragmentation_stats"),
            "candidate": _stat_mean(candidate, "fragmentation_stats"),
        },
    }
    for payload in pack_metric_deltas.values():
        payload["delta"] = payload["candidate"] - payload["baseline"]

    regressions = _critical_regressions(
        clip_deltas,
        recall_tolerance=float(recall_tolerance),
        precision_tolerance=float(precision_tolerance),
        idf1_tolerance=float(idf1_tolerance),
        id_switch_tolerance=float(id_switch_tolerance),
    )

    decision = _decision(
        candidate_gate_passed=_gate_passed(candidate),
        pack_metric_deltas=pack_metric_deltas,
        regressions=regressions,
        missing_clip_count=missing_clip_count,
    )

    return {
        "baseline_summary_json": str(baseline_summary_json),
        "candidate_summary_json": str(candidate_summary_json),
        "baseline_candidate_id": str(baseline.get("candidate_id", "")),
        "candidate_candidate_id": str(candidate.get("candidate_id", "")),
        "benchmark_set": str(candidate.get("benchmark_set", baseline.get("benchmark_set", ""))),
        "evaluated_clip_counts": {
            "baseline": int(baseline.get("evaluated_clip_count", len(baseline_clips))),
            "candidate": int(candidate.get("evaluated_clip_count", len(candidate_clips))),
            "compared": int(sum(1 for row in clip_deltas if row.get("status") == "compared")),
            "missing_in_one_summary": int(missing_clip_count),
        },
        "tolerances": {
            "recall": float(recall_tolerance),
            "precision": float(precision_tolerance),
            "idf1_approx": float(idf1_tolerance),
            "id_switches": float(id_switch_tolerance),
        },
        "pack_metric_deltas": pack_metric_deltas,
        "critical_regressions": regressions,
        "clip_deltas": clip_deltas,
        "candidate_promotion_gate": candidate.get("promotion_gate", {}),
        "decision": decision,
    }


def _print_summary(summary: Dict[str, Any]) -> None:
    metrics = summary["pack_metric_deltas"]
    decision = summary["decision"]
    print("== Player Tracking GT Pack Compare ==")
    print(
        f"recall_mean_delta={metrics['recall_mean']['delta']:+.3f} "
        f"precision_mean_delta={metrics['precision_mean']['delta']:+.3f} "
        f"idf1_mean_delta={metrics['idf1_approx_mean']['delta']:+.3f} "
        f"id_switch_mean_delta={metrics['id_switches_mean']['delta']:+.3f}"
    )
    print(f"decision={decision['status']} promote_candidate={decision['promote_candidate']}")
    if summary["critical_regressions"]:
        regressed = ",".join(row["clip_id"] for row in summary["critical_regressions"])
        print(f"critical_regressions={regressed}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare two player-tracking GT pack summary JSON files.")
    parser.add_argument("--baseline-summary-json", type=Path, required=True, help="Baseline summary JSON.")
    parser.add_argument("--candidate-summary-json", type=Path, required=True, help="Candidate summary JSON.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output comparison JSON.")
    parser.add_argument("--recall-tolerance", type=float, default=0.01, help="Allowed per-clip recall regression.")
    parser.add_argument(
        "--precision-tolerance",
        type=float,
        default=0.02,
        help="Allowed per-clip precision regression.",
    )
    parser.add_argument("--idf1-tolerance", type=float, default=0.01, help="Allowed per-clip IDF1 regression.")
    parser.add_argument(
        "--id-switch-tolerance",
        type=float,
        default=0.0,
        help="Allowed per-clip increase in ID switches.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.baseline_summary_json.exists():
        raise FileNotFoundError(f"Baseline summary not found: {args.baseline_summary_json}")
    if not args.candidate_summary_json.exists():
        raise FileNotFoundError(f"Candidate summary not found: {args.candidate_summary_json}")

    summary = compare_gt_pack_summaries(
        baseline_summary_json=args.baseline_summary_json,
        candidate_summary_json=args.candidate_summary_json,
        recall_tolerance=float(args.recall_tolerance),
        precision_tolerance=float(args.precision_tolerance),
        idf1_tolerance=float(args.idf1_tolerance),
        id_switch_tolerance=float(args.id_switch_tolerance),
    )
    _print_summary(summary)

    out_json = args.out_json or args.candidate_summary_json.with_name(
        args.candidate_summary_json.stem + ".compare_vs_baseline.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved comparison: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
