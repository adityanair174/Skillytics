from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _micro(summary: Dict[str, Any]) -> Dict[str, Any]:
    micro = summary.get("micro_metrics")
    if not isinstance(micro, dict):
        raise ValueError("Candidate summary missing micro_metrics")
    return micro


def gate_candidate(
    *,
    candidate_summary_json: Path,
    compare_json: Optional[Path] = None,
    min_micro_visible_recall: float = 0.75,
    max_oof_fp_frames: int = 50,
    max_oof_fp_rate: float = 0.15,
    max_occluded_fp_rate: float = 0.50,
    max_regressed_clips: int = 0,
) -> Dict[str, Any]:
    candidate = _load_json(candidate_summary_json)
    micro = _micro(candidate)
    compare = _load_json(compare_json) if compare_json is not None and compare_json.exists() else {}

    checks: List[Dict[str, Any]] = []

    def add_check(name: str, actual: float, op: str, threshold: float, passed: bool) -> None:
        checks.append(
            {
                "name": name,
                "actual": actual,
                "op": op,
                "threshold": threshold,
                "passed": bool(passed),
            }
        )

    micro_visible_recall = float(micro.get("visible_recall", 0.0))
    oof_fp_frames = int(micro.get("out_of_frame_false_positive_frames", 0))
    oof_fp_rate = float(micro.get("out_of_frame_false_positive_rate", 0.0))
    occluded_fp_rate = float(micro.get("occluded_false_positive_rate", 0.0))
    regressed_clips = list(compare.get("regressed_clip_ids", [])) if compare else []

    add_check(
        "micro_visible_recall",
        micro_visible_recall,
        ">=",
        float(min_micro_visible_recall),
        micro_visible_recall >= float(min_micro_visible_recall),
    )
    add_check(
        "out_of_frame_false_positive_frames",
        float(oof_fp_frames),
        "<=",
        float(max_oof_fp_frames),
        oof_fp_frames <= int(max_oof_fp_frames),
    )
    add_check(
        "out_of_frame_false_positive_rate",
        oof_fp_rate,
        "<=",
        float(max_oof_fp_rate),
        oof_fp_rate <= float(max_oof_fp_rate),
    )
    add_check(
        "occluded_false_positive_rate",
        occluded_fp_rate,
        "<=",
        float(max_occluded_fp_rate),
        occluded_fp_rate <= float(max_occluded_fp_rate),
    )
    if compare:
        add_check(
            "regressed_clip_count",
            float(len(regressed_clips)),
            "<=",
            float(max_regressed_clips),
            len(regressed_clips) <= int(max_regressed_clips),
        )

    passed = all(bool(row["passed"]) for row in checks)
    gate = {
        "candidate_summary_json": str(candidate_summary_json),
        "compare_json": str(compare_json) if compare_json is not None else None,
        "passed": bool(passed),
        "checks": checks,
        "regressed_clip_ids": regressed_clips,
        "thresholds": {
            "min_micro_visible_recall": float(min_micro_visible_recall),
            "max_oof_fp_frames": int(max_oof_fp_frames),
            "max_oof_fp_rate": float(max_oof_fp_rate),
            "max_occluded_fp_rate": float(max_occluded_fp_rate),
            "max_regressed_clips": int(max_regressed_clips),
        },
    }
    return gate


def _print_gate(gate: Dict[str, Any]) -> None:
    print("== BallTrackV2 Candidate Promotion Gate ==")
    for check in gate["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        print(
            f"{status} {check['name']}: "
            f"{check['actual']} {check['op']} {check['threshold']}"
        )
    print(f"promotion_gate_passed={gate['passed']}")
    if gate.get("regressed_clip_ids"):
        print("regressed_clip_ids=" + ",".join(str(item) for item in gate["regressed_clip_ids"]))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gate a BallTrackV2 candidate summary for production promotion.")
    parser.add_argument("--candidate-summary-json", type=Path, required=True)
    parser.add_argument("--compare-json", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--min-micro-visible-recall", type=float, default=0.75)
    parser.add_argument("--max-oof-fp-frames", type=int, default=50)
    parser.add_argument("--max-oof-fp-rate", type=float, default=0.15)
    parser.add_argument("--max-occluded-fp-rate", type=float, default=0.50)
    parser.add_argument("--max-regressed-clips", type=int, default=0)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.candidate_summary_json.exists():
        raise FileNotFoundError(f"Candidate summary not found: {args.candidate_summary_json}")
    if args.compare_json is not None and not args.compare_json.exists():
        raise FileNotFoundError(f"Compare JSON not found: {args.compare_json}")

    gate = gate_candidate(
        candidate_summary_json=args.candidate_summary_json,
        compare_json=args.compare_json,
        min_micro_visible_recall=args.min_micro_visible_recall,
        max_oof_fp_frames=args.max_oof_fp_frames,
        max_oof_fp_rate=args.max_oof_fp_rate,
        max_occluded_fp_rate=args.max_occluded_fp_rate,
        max_regressed_clips=args.max_regressed_clips,
    )
    _print_gate(gate)
    out_json = args.out_json or args.candidate_summary_json.with_name(
        args.candidate_summary_json.stem + ".promotion_gate.json"
    )
    out_json.write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print(f"Saved promotion gate: {out_json}")
    return 0 if bool(gate["passed"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
