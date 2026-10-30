"""Ball model time of two benchmark runs, priced at T4 model-call times (BALL_PROPOSER_2026_11.md).

Reads the search logs (``run_ball_track_v2 --log-sweeps``) of a baseline and a candidate run of
paired_benchmark_v2 and prices every search as ``ball_sweep_budget`` does: one crop at the single-crop
trace's 10 ms, more in the smallest 8/16/24/32-image trace that holds them (61/118/178/236 ms). A
proposal search that found nothing worth a crop costs nothing. The candidate also pays for its
proposer network calls (``--proposer-ms`` each, a T4 estimate). ``small_traces`` prices the
candidate as if 2- and 4-image traces existed (interpolated between the 1- and 8-image ones, not
measured).

  python -m product_pipeline.research.ball_proposer_cost --runs-root DIR --proposer-ms 2.0 --out cost.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from .ball_sweep_budget import T4_CALL_MS, t4_call_ms

# 2- and 4-image traces, interpolated between the measured 1- and 8-image traces (an estimate).
PER_EXTRA_IMAGE_MS = (T4_CALL_MS[8] - T4_CALL_MS[1]) / 7.0
SMALL_TRACE_MS = {2: T4_CALL_MS[1] + PER_EXTRA_IMAGE_MS, 4: T4_CALL_MS[1] + 3 * PER_EXTRA_IMAGE_MS}
LOCAL_TRIGGERS = {"local", "pending_local"}


def search_ms(tiles: int, small_traces: bool = False) -> float:
    if tiles <= 0:
        return 0.0
    if small_traces and tiles in (2, 3, 4):
        return SMALL_TRACE_MS[2 if tiles == 2 else 4]
    return t4_call_ms(tiles)


def read_log(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def price(records: Iterable[Dict[str, Any]], small_traces: bool = False) -> Dict[str, Any]:
    by_trigger: Dict[str, float] = defaultdict(float)
    searches: Dict[str, int] = defaultdict(int)
    broad_proposals = broad_full = 0
    tiles = 0
    for r in records:
        ms = search_ms(int(r["tiles"]), small_traces and bool(r.get("proposals")))
        by_trigger[str(r["trigger"])] += ms
        searches[str(r["trigger"])] += 1
        tiles += int(r["tiles"])
        if r["trigger"] not in LOCAL_TRIGGERS and r["trigger"] != "survey":
            if r.get("proposals"):
                broad_proposals += 1
            else:
                broad_full += 1
    total = sum(by_trigger.values())
    local = sum(v for k, v in by_trigger.items() if k in LOCAL_TRIGGERS)
    return {
        "model_ms": round(total, 1),
        "local_ms": round(local, 1),
        "survey_ms": round(by_trigger.get("survey", 0.0), 1),
        "broad_ms": round(total - local - by_trigger.get("survey", 0.0), 1),
        "tiles": tiles,
        "broad_searches_on_proposals": broad_proposals,
        "broad_searches_full": broad_full,
        "by_trigger_ms": {k: round(v, 1) for k, v in sorted(by_trigger.items())},
        "searches": dict(sorted(searches.items())),
    }


def compare(runs_root: Path, proposer_ms: float, clips: Sequence[str] | None = None) -> Dict[str, Any]:
    clips = list(clips or sorted(p.parent.name for p in (runs_root / "candidate").glob("*/sweep_log_candidate.jsonl")))
    rows = []
    totals: Dict[str, float] = defaultdict(float)
    for clip in clips:
        base = read_log(runs_root / "baseline" / clip / "sweep_log_baseline.jsonl")
        cand_log = runs_root / "candidate" / clip / "sweep_log_candidate.jsonl"
        if not cand_log.exists():
            continue
        cand = read_log(cand_log)
        meta = json.loads((runs_root / "candidate" / clip / "detections_meta_candidate.json").read_text())
        frames = int(meta["processed_frame_count"])
        calls = int(meta.get("ball_proposer", {}).get("network_calls", 0))
        b, c, cs = price(base), price(cand), price(cand, small_traces=True)
        net = calls * proposer_ms
        row = {
            "clip": clip,
            "frames": frames,
            "baseline": b,
            "candidate": c,
            "proposer_network_calls": calls,
            "proposer_network_ms": round(net, 1),
            "baseline_ms_per_frame": round(b["model_ms"] / frames, 2),
            "candidate_ms_per_frame": round((c["model_ms"] + net) / frames, 2),
            "candidate_small_traces_ms_per_frame": round((cs["model_ms"] + net) / frames, 2),
            "speedup": round(b["model_ms"] / max(c["model_ms"] + net, 1e-9), 2),
            "broad_speedup": round(b["broad_ms"] / max(c["broad_ms"] + net, 1e-9), 2),
        }
        rows.append(row)
        for key, value in (
            ("frames", frames),
            ("baseline_ms", b["model_ms"]),
            ("baseline_broad_ms", b["broad_ms"]),
            ("candidate_ms", c["model_ms"] + net),
            ("candidate_broad_ms", c["broad_ms"] + net),
            ("candidate_small_traces_ms", cs["model_ms"] + net),
            ("proposer_network_ms", net),
        ):
            totals[key] += value
    summary = {k: round(v, 1) for k, v in totals.items()}
    if totals["candidate_ms"]:
        summary["speedup"] = round(totals["baseline_ms"] / totals["candidate_ms"], 2)
        summary["broad_speedup"] = round(totals["baseline_broad_ms"] / totals["candidate_broad_ms"], 2)
        summary["speedup_small_traces"] = round(totals["baseline_ms"] / totals["candidate_small_traces_ms"], 2)
    return {"proposer_ms_per_call": proposer_ms, "per_clip": rows, "totals": summary}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--runs-root", type=Path, required=True, help="Folder with baseline/<clip> and candidate/<clip>"
    )
    parser.add_argument("--proposer-ms", type=float, required=True, help="T4 time of one proposer network call")
    parser.add_argument("--clip", action="append", default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = compare(args.runs_root, args.proposer_ms, args.clip)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["totals"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
