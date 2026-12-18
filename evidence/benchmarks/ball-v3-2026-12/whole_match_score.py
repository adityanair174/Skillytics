"""The V3 whole-match check on QF-2: score V3's finish against V2 + stuck retry's (WHOLE_MATCH_CHECK.md).

Both finishes come from output/ball_v3_2026_12/whole_match/finish.sh with the same code and settings; only the
slices' ball passes differ (V2's AWS passes with the 12 Dec Colab stuck retry's kept passes, or V3's from the Colab
replay, research/ball_v3_match_replay). Each finish's touches are scored on QF-2's labelled window by
research/evaluate_touch_labels (touch_score_<label>.json, written by finish.sh).

  python evidence/benchmarks/ball-v3-2026-12/whole_match_score.py WHOLE_MATCH_DIR [--v2 v2retry] [--v3 v3]
      [--colab-summary ball_v3_whole_match_results/summary.json] [--summary out.json] [--chart out.png]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

CAMERAS = ("left", "right")
FPS = 30.0

# The pass rule (WHOLE_MATCH_CHECK.md, fixed before the Colab run).
STUCK_SHARE_MAX_PCT = 25.0  # the report's own line
COVERAGE_MIN_PCT = 60.0  # the report's own gate
COVERAGE_DROP_MAX_POINTS = 5.0
KEPT_FRAMES_MIN_RATIO = 0.90
TEAM_TOUCH_ERROR_MAX = 0.20  # the rule that opened team touches (team-touches-opened-2026-11-28)
TOUCH_F1_DROP_MAX = 0.02  # R5's per-window bound
POSSESSION_SHARE_POINTS_MAX = 5.0


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _f1(p: float, r: float) -> float:
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def per_minute(out: Path) -> Dict[str, list]:
    """Post-filter ball frames per minute and camera, and the fused timeline's, as shares of the minute."""
    rows: Dict[str, list] = {}
    for camera in CAMERAS:
        frames = _read(out / f"ball_tracks_{camera}.json")["frames"]
        minutes = [0] * (len(frames) // int(60 * FPS) + 1)
        for fr in frames:
            if fr.get("ball_detected"):
                minutes[int(fr["frame_index"] // (60 * FPS))] += 1
        rows[camera] = [round(m / (60 * FPS), 3) for m in minutes]
    timeline = _read(out / "ball_timeline.json")
    minutes = [0] * (len(timeline) // int(60 * FPS) + 1)
    for fr in timeline:
        if fr.get("ball_detected"):
            minutes[int(fr["aligned_frame_index"] // (60 * FPS))] += 1
    rows["fused"] = [round(m / (60 * FPS), 3) for m in minutes]
    return rows


def read_finish(out: Path, touch_score: Path, merge: Optional[Path] = None) -> Dict[str, Any]:
    manifest = _read(out / "run_manifest.json")
    report = _read(out / "post_game_report.json")
    analytics = _read(out / "game_analytics.json")
    score = _read(touch_score)
    cameras = manifest["ball_tracking"]["post_filter"]["cameras"]
    checks = (report.get("team_ball_stats") or {}).get("checks") or {}
    touches = score["touches"]
    teams = analytics["team_stats"]
    leader = max(teams, key=lambda t: teams[t]["possession_pct"])
    return {
        "report_schema": report.get("schema_version"),
        "stuck_check_fires": "camera_stuck_on_still_object" in json.dumps(report),
        "stuck_spot_share_pct": checks.get("stuck_spot_share_pct"),
        "ball_coverage_pct": checks.get("ball_coverage_pct"),
        "kept_ball_frames": {c: cameras[c]["output_detected_frames"] for c in CAMERAS},
        "raw_ball_frames": {c: cameras[c]["input_detected_frames"] for c in CAMERAS},
        "fused_ball_frames": manifest["ball_tracking"].get("fused_ball_frames_detected"),
        # The merge drops a camera's frames on a spot another slice learned to be static (match_chunks.join_ball_tracks).
        "merge_ball": _read(merge)["ball"] if merge is not None and merge.exists() else None,
        "report_ball_sections": {
            "team_possession": {k: report["team_possession"].get(k) for k in ("status", "reason_codes", "teams")},
            **{
                name: {k: section.get(k) for k in ("status", "reason_codes", "teams")}
                for name, section in (report.get("team_ball_stats") or {}).items()
                if isinstance(section, dict) and "status" in section
            },
        },
        "before_gates": {
            "possession_pct": {t: round(s["possession_pct"], 1) for t, s in teams.items()},
            "possession_leader": leader,
            "team_ball_stats": analytics["team_ball_stats"],
            "summary": analytics["summary"],
        },
        "labelled_window": {
            "touches": touches,
            "touch_f1": round(_f1(touches["precision"], touches["recall"]), 4),
            "team_touch_count_error": {side: score["team_totals"][side]["touch_count_error"] for side in ("A", "B")},
            "team_touches": {
                side: {
                    "labelled": score["team_totals"][side]["labelled"]["touches"],
                    "run": score["team_totals"][side]["run"]["touches"],
                    "run_team": score["team_totals"][side]["run_team"],
                }
                for side in ("A", "B")
            },
            "possession": score["possession"],
        },
    }


def judge(v2: Dict[str, Any], v3: Dict[str, Any], colab: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    rules: Dict[str, Any] = {}
    if colab is not None:
        rules["C1_every_slice_ran"] = colab["chunks_done"] == colab["chunks_total"] and colab["tracker"] == "v3"
    shares = v3["stuck_spot_share_pct"] or {}
    rules["M2_not_stuck"] = (not v3["stuck_check_fires"]) and all(
        float(shares.get(c, 100.0)) <= STUCK_SHARE_MAX_PCT for c in CAMERAS
    )
    ratios = {c: round(v3["kept_ball_frames"][c] / max(1, v2["kept_ball_frames"][c]), 3) for c in CAMERAS}
    drop = round(float(v2["ball_coverage_pct"]) - float(v3["ball_coverage_pct"]), 1)
    rules["M3_coverage"] = (
        float(v3["ball_coverage_pct"]) >= COVERAGE_MIN_PCT
        and drop <= COVERAGE_DROP_MAX_POINTS
        and all(r >= KEPT_FRAMES_MIN_RATIO for r in ratios.values())
    )
    errors = v3["labelled_window"]["team_touch_count_error"]
    f1_drop = round(v2["labelled_window"]["touch_f1"] - v3["labelled_window"]["touch_f1"], 4)
    rules["M4_touches"] = all(abs(float(e)) <= TEAM_TOUCH_ERROR_MAX for e in errors.values()) and (
        f1_drop <= TOUCH_F1_DROP_MAX
    )
    p2, p3 = v2["before_gates"], v3["before_gates"]
    gap = round(abs(p3["possession_pct"][p2["possession_leader"]] - p2["possession_pct"][p2["possession_leader"]]), 1)
    rules["M5_possession"] = p3["possession_leader"] == p2["possession_leader"] and gap <= POSSESSION_SHARE_POINTS_MAX
    measures = {
        "kept_frames_ratio": ratios,
        "coverage_drop_points": drop,
        "touch_f1_drop": f1_drop,
        "possession_gap_points": gap,
        "report_sections_same_status": {
            name: v3["report_ball_sections"].get(name, {}).get("status") == section.get("status")
            for name, section in v2["report_ball_sections"].items()
        },
    }
    return {"rules": rules, "measures": measures, "pass": all(rules.values()) and len(rules) == 5}


def chart(v2_out: Path, v3_out: Path, path: Path, names=("V2 + stuck retry", "V3")) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = {names[0]: per_minute(v2_out), names[1]: per_minute(v3_out)}
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    for ax, key, title in zip(axes, ("left", "right", "fused"), ("left camera", "right camera", "fused (minimap)")):
        for (name, data), colour in zip(rows.items(), ("#8a8f98", "#1f6feb")):
            ax.plot(range(len(data[key])), [100 * v for v in data[key]], label=name, color=colour, lw=1.8)
        ax.set_ylabel("% of frames")
        ax.set_ylim(0, 100)
        ax.set_title(f"QF-2 ball frames per minute after the post-filter: {title}", fontsize=10, loc="left")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9)
    axes[-1].set_xlabel("match minute")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("whole_match_dir", type=Path)
    parser.add_argument("--v2", default="v2retry")
    parser.add_argument("--v3", default="v3")
    parser.add_argument("--colab-summary", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--chart", type=Path, default=None)
    ns = parser.parse_args()
    d = ns.whole_match_dir
    v2 = read_finish(d / f"out_{ns.v2}", d / f"touch_score_{ns.v2}.json", d / f"merge_{ns.v2}.json")
    v3 = read_finish(d / f"out_{ns.v3}", d / f"touch_score_{ns.v3}.json", d / f"merge_{ns.v3}.json")
    colab = _read(ns.colab_summary) if ns.colab_summary else None
    verdict = judge(v2, v3, colab)
    summary = {"v2_with_stuck_retry": v2, "v3": v3, **verdict}
    if colab is not None:
        summary["colab"] = {k: v for k, v in colab.items() if k != "chunks"}
        summary["colab"]["per_slice"] = [
            {k: c[k] for k in ("chunk", "wall_s", "ms_per_camera_frame", "top_spot_share")} for c in colab["chunks"]
        ]
    text = json.dumps(summary, indent=1)
    print(text)
    if ns.summary:
        ns.summary.write_text(text + "\n", encoding="utf-8")
    if ns.chart:
        chart(d / f"out_{ns.v2}", d / f"out_{ns.v3}", ns.chart)
    return 0


if __name__ == "__main__":
    sys.exit(main())
