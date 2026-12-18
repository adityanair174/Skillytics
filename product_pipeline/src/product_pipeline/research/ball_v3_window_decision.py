"""Score the ball V3 Colab test (``product_pipeline/colab/ball_v3_window_test.ipynb``): R4, R5 and R6 of the V3
pre-registration (``evidence/benchmarks/ball-v3-2026-12/PREREGISTRATION.md``), by the rule recorded in RESULTS.md
before the run.

Inputs: the Colab results folder (``v3/``: the five touch-labelled windows, both cameras, each clip's Stage 1
candidates beside it; ``v3x/``: QF-2's other stuck stretches, right camera; ``t4_timing.json``); V2's results on the
same ten clips (``base/`` of the still-lock Colab test, 28 Nov 2026: production settings, phase2i weights, a T4);
the touch-label caches; V3's candidate cache of the benchmark; V2's search logs of the benchmark run of record.

R4 spare ball: per clip, the report's top-spot share (``post_game_report._stuck_spot_share_pct``: the sightings at
the camera's most crowded spot, ``ball_static_object_filter.top_spot``, over its frames), read inside the window:
every QF-2 right-camera window below the report's 25% line (``MAX_STUCK_SPOT_SHARE_PCT``), every QF-1 window and
camera at most 10%.

R5 touches: each tracker's results spliced into the AWS run (``refuse_ball.write_bundle``: post-filter, fusion and
today's touch stage redone) and scored by the touch labels (``touch_harness``). Touch F1 = 2PR/(P+R) of touches
found (recall) and real touches (precision); pooled over the five windows (found weighted by labelled touches, real
by run touches). V3 passes if its pooled F1 >= V2's and no window is more than 0.02 below V2's.

R6 cost: both trackers' model time on the benchmark, every call priced at the time of the trace it runs in. V3's
calls are read from its candidate cache (one call per frame per crop upscale; traces of 1, 2, 4, 8, 16, 24, 32
crops), plus the proposer network each frame; V2's from its search logs (traces of 1, 8, 16, 24, 32). Two readings:
(a) both priced at this session's measured T4 times: V3 <= V2; (b) the method's table (``ball_sweep_budget``,
V2 = 86.1 ms/frame) with the measured 2- and 4-image traces added, scaled to the table by the session's 8-image
time: V3 <= 86.1. R6 passes if both hold; if they disagree it is reported as unsettled.

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.ball_v3_window_decision \\
      --results <ball_v3_results> --base-results <still_lock results>/base \\
      --cache-dir output/ball_events_evidence_2026_11_28/harness_cache --work-dir <scratch> --out-json d.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..ball_static_object_filter import top_spot
from ..post_game_report import MAX_STUCK_SPOT_SHARE_PCT
from .ball_sweep_budget import T4_CALL_MS

QF1_MAX_SHARE = 0.10
F1_WINDOW_SLACK = 0.02
V3_TRACES = (1, 2, 4, 8, 16, 24, 32)
V2_TRACES = (1, 8, 16, 24, 32)
V2_METHOD_MS_PER_FRAME = 86.1
BENCH_CLIPS = (
    "anchor_jan19_cam0",
    "anchor_jan19_cam1",
    "jan19_g2_cam0",
    "jan19_g2_cam1",
    "qf1_cam0",
    "qf1_cam1",
    "prokick_game1_cam0",
    "prokick_game1_cam1",
    "night_cam0",
    "night_cam1",
)


# ---- R4 ------------------------------------------------------------------------------------------------------


def window_top_spot(track: Mapping[str, Any], cell_px: int = 12) -> Dict[str, Any]:
    """The report's top-spot share of one window result: sightings at the most crowded spot over window frames."""
    test = track["test"]
    start, end = int(test["window_start"]), int(test["end_frame"])
    points = [
        (float(f["center_px"][0]), float(f["center_px"][1]), int(f["frame_index"]))
        for f in track["frames"]
        if f.get("ball_detected") and f.get("center_px") and start <= int(f["frame_index"]) < end
    ]
    spot = top_spot(points, cell_px=cell_px)
    frames = max(1, end - start)
    return {
        "window_frames": end - start,
        "ball_frames": len(points),
        "top_spot_frames": int(spot["frames"]),
        "top_spot_px": spot["center_px"],
        "share": round(spot["frames"] / frames, 4),
    }


def clip_shares(folder: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if folder is None or not folder.exists():
        return {}
    return {p.stem: window_top_spot(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(folder.glob("*.json"))}


def decide_r4(v3: Mapping[str, Mapping[str, Any]], base: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    line = MAX_STUCK_SPOT_SHARE_PCT / 100.0
    rows, failures = [], []
    for clip, stats in sorted(v3.items()):
        match, camera = clip.split("_")[0], clip.rsplit("_", 1)[-1]
        if match in ("qf2", "qf2x") and camera == "right":
            limit = line
        elif match == "qf1":
            limit = QF1_MAX_SHARE
        else:
            limit = None  # QF-2's left camera: reported, not judged
        if limit is None:
            ok = None
        elif limit == line:
            ok = stats["share"] < limit  # the report withholds above its line
        else:
            ok = stats["share"] <= limit
        if ok is False:
            failures.append(clip)
        rows.append({"clip": clip, "v3": stats["share"], "v2": (base.get(clip) or {}).get("share"), "limit": limit})
    judged = [r for r in rows if r["limit"] is not None]
    expected = {"qf2_w1_right", "qf2_w2_right", "qf2_w3_right", "qf2x_w1_right", "qf2x_w2_right"}
    expected |= {f"qf1_w{w}_{c}" for w in (1, 2) for c in ("left", "right")}
    missing = sorted(expected - set(v3))
    return {
        "rows": rows,
        "failures": failures,
        "missing": missing,
        "passes": bool(judged) and not failures and not missing,
    }


# ---- R5 ------------------------------------------------------------------------------------------------------


def f1(recall: Optional[float], precision: Optional[float]) -> Optional[float]:
    if recall is None or precision is None or recall + precision <= 0:
        return None if recall is None or precision is None else 0.0
    return 2.0 * recall * precision / (recall + precision)


def pooled(headlines: Mapping[str, Mapping[str, Any]], keys: Sequence[str]) -> Dict[str, Optional[float]]:
    labelled = sum(headlines[k]["labelled"] for k in keys)
    run = sum(headlines[k]["run"] for k in keys)
    recall = sum(headlines[k]["found"] * headlines[k]["labelled"] for k in keys) / labelled if labelled else None
    precision = sum(headlines[k]["real"] * headlines[k]["run"] for k in keys) / run if run else None
    return {"found": recall, "real": precision, "f1": f1(recall, precision)}


def decide_r5(scores: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> Dict[str, Any]:
    base, v3 = scores["base"], scores["v3"]
    keys = sorted(set(base) & set(v3))
    windows, worse = [], []
    for k in keys:
        fb, fv = f1(base[k]["found"], base[k]["real"]), f1(v3[k]["found"], v3[k]["real"])
        windows.append({"window": k, "v2_f1": fb, "v3_f1": fv})
        if fb is not None and fv is not None and fv < fb - F1_WINDOW_SLACK:
            worse.append(k)
    pb, pv = pooled(base, keys), pooled(v3, keys)
    pooled_ok = pb["f1"] is not None and pv["f1"] is not None and pv["f1"] >= pb["f1"]
    return {
        "windows": windows,
        "pooled": {"v2": pb, "v3": pv},
        "worse_than_slack": worse,
        "passes": len(keys) == 5 and pooled_ok and not worse,
    }


# ---- R6 ------------------------------------------------------------------------------------------------------


def trace_for(n: int, traces: Sequence[int]) -> int:
    return min((t for t in traces if t >= n), default=max(traces))


def call_ms(n: int, table: Mapping[int, float], traces: Sequence[int]) -> float:
    """One call of ``n`` crops as ``detect_batch`` runs it: full calls of the largest trace, then the smallest trace
    that holds the rest (a lone remaining crop runs in the single-crop model)."""
    if n <= 0:
        return 0.0
    largest = max(traces)
    full, rest = divmod(int(n), largest)
    return full * table[largest] + (table[trace_for(rest, traces)] if rest else 0.0)


def v3_calls(frame: Mapping[str, Any]) -> List[int]:
    """Crops per detector call in one frame of the candidate cache: one call per crop upscale."""
    return list(Counter(float(c[4]) for c in frame.get("crops") or []).values())


def price_v3(frames: Iterable[Mapping[str, Any]], table: Mapping[int, float], proposer_ms: float) -> Tuple[float, int]:
    total, count = 0.0, 0
    for fr in frames:
        total += sum(call_ms(n, table, V3_TRACES) for n in v3_calls(fr)) + proposer_ms
        count += 1
    return total, count


def price_v2(records: Iterable[Mapping[str, Any]], table: Mapping[int, float]) -> float:
    return sum(call_ms(int(r["tiles"]), table, V2_TRACES) for r in records)


def tables(timing: Mapping[str, Any]) -> Dict[str, Dict[int, float]]:
    measured = {int(k): float(v["median_ms"]) for k, v in timing["detect_batch"].items()}
    session = {t: measured[t] for t in V3_TRACES if t in measured}
    scale = T4_CALL_MS[8] / measured[8]
    method = dict(T4_CALL_MS)
    method.update({2: round(measured[2] * scale, 2), 4: round(measured[4] * scale, 2)})
    return {"session": session, "method_plus_small": method}


def decide_r6(
    timing: Mapping[str, Any], v3_cache: Path, v2_runs: Path, clips: Sequence[str] = BENCH_CLIPS
) -> Dict[str, Any]:
    tabs = tables(timing)
    proposer_ms = float(timing["proposer_per_frame"]["median_ms"])
    out: Dict[str, Any] = {"tables_ms": {k: {str(t): v for t, v in tab.items()} for k, tab in tabs.items()}}
    out["proposer_ms"] = proposer_ms
    for name, tab in tabs.items():
        v3_total = v3_frames = 0.0
        v2_total = v2_frames = 0.0
        for clip in clips:
            frames = json.load(gzip.open(v3_cache / f"{clip}.json.gz", "rt"))["frames"]
            t, n = price_v3(frames, tab, proposer_ms)
            v3_total, v3_frames = v3_total + t, v3_frames + n
            run = v2_runs / clip
            logs = [json.loads(line) for line in (run / "sweep_log_baseline.jsonl").read_text().splitlines() if line]
            v2_total += price_v2(logs, tab)
            meta = json.loads((run / "detections_meta_baseline.json").read_text())
            v2_frames += int(meta["processed_frame_count"])
        out[name] = {
            "v3_ms_per_frame": round(v3_total / max(1.0, v3_frames), 1),
            "v2_ms_per_frame": round(v2_total / max(1.0, v2_frames), 1),
        }
    like_for_like = out["session"]["v3_ms_per_frame"] <= out["session"]["v2_ms_per_frame"]
    method = out["method_plus_small"]["v3_ms_per_frame"] <= V2_METHOD_MS_PER_FRAME
    out["checks"] = {"a_session_v3_le_v2": like_for_like, "b_method_v3_le_86_1": method}
    out["passes"] = like_for_like and method
    out["settled"] = like_for_like == method
    return out


def measured_on_windows(folder: Path, timing: Mapping[str, Any]) -> Dict[str, Any]:
    """V3's own T4 clock on the window clips (detector + proposer per frame) beside the price of the same calls."""
    tab = tables(timing)["session"]
    proposer_ms = float(timing["proposer_per_frame"]["median_ms"])
    measured = priced = 0.0
    frames = 0
    for path in sorted(folder.glob("*.candidates.json.gz")):
        rows = json.load(gzip.open(path, "rt"))["frames"]
        measured += sum(float(r.get("ms", 0.0)) + float(r.get("pms", 0.0)) for r in rows)
        t, n = price_v3(rows, tab, proposer_ms)
        priced, frames = priced + t, frames + n
    n = max(1, frames)
    return {
        "frames": frames,
        "measured_ms_per_frame": round(measured / n, 1),
        "priced_ms_per_frame": round(priced / n, 1),
    }


# ---- main ----------------------------------------------------------------------------------------------------


def score_touches(
    label_results: Mapping[str, Path], cache_dir: Path, work_dir: Path, repo_root: Path
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    from ..touch_detection import load_touch_model
    from .refuse_ball import write_bundle
    from .still_lock_decision import MATCHES
    from .touch_harness import build_run_cache, headline, production_touches, score_windows

    model = load_touch_model()
    scores: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for label, results in label_results.items():
        scores[label] = {}
        for match, (run, packs) in MATCHES.items():
            run_dir = repo_root / run
            bundle = work_dir / f"{match}_{label}"
            if not (bundle / "ball_timeline.json").exists():
                write_bundle(run_dir, bundle, results, match)
            cache = build_run_cache(bundle, model)
            label_caches = []
            for pack in packs:
                with (cache_dir / f"labels_{run_dir.name}_{pack}.pkl").open("rb") as f:
                    label_caches.append(pickle.load(f))
            touches = production_touches(cache, model)
            for key, score in score_windows(
                cache, label_caches, touches, work_dir / f"scratch_{match}_{label}"
            ).items():
                scores[label][key] = headline(score)
    return scores


def score_reference_run(run_dir: Path, packs: Sequence[Path], work_dir: Path) -> Dict[str, Dict[str, Any]]:
    """A finished run scored as it is (V2 with the stuck-ball retry: reported, not judged)."""
    from ..touch_detection import load_touch_model
    from .touch_harness import build_label_cache, build_run_cache, headline, production_touches, score_windows

    model = load_touch_model()
    cache = build_run_cache(run_dir, model)
    label_caches = [build_label_cache(pack, run_dir) for pack in packs]
    touches = production_touches(cache, model)
    return {k: headline(s) for k, s in score_windows(cache, label_caches, touches, work_dir / "scratch_ref").items()}


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Score the ball V3 Colab test (R4, R5, R6) by its fixed rule.")
    p.add_argument("--results", type=Path, required=True, help="ball_v3_results (v3/, v3x/, t4_timing.json)")
    p.add_argument("--base-results", type=Path, required=True, help="V2 on the same clips (still-lock test base/)")
    p.add_argument("--v3-folder", default="v3", help="V3's folder in --results (base: a plumbing check)")
    p.add_argument("--cache-dir", type=Path, required=True, help="touch_harness label caches of the AWS runs")
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--repo-root", type=Path, default=Path.cwd())
    p.add_argument("--v3-cache", type=Path, default=Path("output/ball_v3_2026_12/candidates_v1"))
    p.add_argument("--v2-runs", type=Path, default=Path("output/ball_proposer_2026_11/ab_v2/baseline"))
    p.add_argument("--retry-run", type=Path, default=None, help="QF-2 run with the stuck retry (reference)")
    p.add_argument("--skip-touches", action="store_true", help="R4 and R6 only (fast)")
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args(argv)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    v3_dir = args.results / args.v3_folder
    v3_shares = {**clip_shares(v3_dir), **clip_shares(args.results / "v3x")}
    out: Dict[str, Any] = {"results": str(args.results), "v3_folder": args.v3_folder}
    out["r4"] = decide_r4(v3_shares, clip_shares(args.base_results))
    timing_path = args.results / "t4_timing.json"
    if timing_path.exists():
        timing = json.loads(timing_path.read_text(encoding="utf-8"))
        out["r6"] = decide_r6(timing, args.repo_root / args.v3_cache, args.repo_root / args.v2_runs)
        out["r6"]["gpu"] = timing.get("gpu")
        out["r6"]["v3_clock_on_windows"] = measured_on_windows(v3_dir, timing)
    if not args.skip_touches:
        scores = score_touches({"base": args.base_results, "v3": v3_dir}, args.cache_dir, args.work_dir, args.repo_root)
        out["r5"] = decide_r5(scores)
        out["r5"]["scores"] = scores
        if args.retry_run is not None:
            from .still_lock_decision import MATCHES

            packs = [args.repo_root / "data_output/ball_events_gt" / name for name in MATCHES["qf2"][1]]
            ref = score_reference_run(args.repo_root / args.retry_run, packs, args.work_dir)
            out["r5"]["reference_v2_with_stuck_retry_qf2"] = {"scores": ref, "pooled": pooled(ref, sorted(ref))}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: (v.get("passes") if isinstance(v, dict) else v) for k, v in out.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
