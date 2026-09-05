from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .benchmark_ball_track_v2 import compare_summaries, summarize_run

PRESET_OVERRIDES: Dict[str, List[str]] = {
    "baseline": [],
    "continuity": [
        "global_reacquire_starts_new_track=false",
        "max_prediction_gap=2",
        "max_possession_gap=5",
    ],
    "hybrid_fallback": [
        "global_reacquire_starts_new_track=false",
        "max_prediction_gap=2",
        "max_possession_gap=5",
        "full_frame_fallback_enabled=true",
        "full_frame_cold_start_interval=15",
        "full_frame_reacquire_after_misses=2",
        "full_frame_tile_rows=2",
        "full_frame_tile_cols=2",
        "full_frame_tile_upscale=1.7",
        "full_frame_score_min=0.30",
    ],
    "hybrid_moderate": [
        "global_reacquire_starts_new_track=false",
        "max_prediction_gap=2",
        "max_possession_gap=5",
        "full_frame_fallback_enabled=true",
        "full_frame_cold_start_interval=5",
        "full_frame_reacquire_after_misses=1",
        "full_frame_tile_rows=2",
        "full_frame_tile_cols=2",
        "full_frame_tile_upscale=1.7",
        "full_frame_score_min=0.32",
    ],
    "hybrid_moderate_finer_tiling_4k": [
        "global_reacquire_starts_new_track=false",
        "max_prediction_gap=2",
        "max_possession_gap=5",
        "full_frame_fallback_enabled=true",
        "full_frame_cold_start_interval=5",
        "full_frame_reacquire_after_misses=1",
        "full_frame_tile_rows=4",
        "full_frame_tile_cols=4",
        "full_frame_tile_upscale=1.7",
        "full_frame_score_min=0.32",
        "tile_rows=4",
        "tile_cols=6",
    ],
    "hybrid_moderate_finer_tiling_4x8": [
        "global_reacquire_starts_new_track=false",
        "max_prediction_gap=2",
        "max_possession_gap=5",
        "full_frame_fallback_enabled=true",
        "full_frame_cold_start_interval=5",
        "full_frame_reacquire_after_misses=1",
        "full_frame_tile_rows=4",
        "full_frame_tile_cols=4",
        "full_frame_tile_upscale=1.7",
        "full_frame_score_min=0.32",
        "tile_rows=4",
        "tile_cols=8",
    ],
    "wider_search": [
        "local_roi_half_w_px=180",
        "local_roi_half_h_px=135",
        "local_roi_growth_per_miss_w_px=64",
        "local_roi_growth_per_miss_h_px=48",
    ],
    "aggressive_reacquire": [
        "global_sweep_interval=1",
        "reacquire_score_min=0.24",
        "local_score_min=0.16",
    ],
}
DEFAULT_PRESET_NAMES: List[str] = list(PRESET_OVERRIDES.keys())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run and benchmark BallTrackV2 preset sweeps on a single clip.")
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", type=str, default="rfdetr-base")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--preset",
        action="append",
        default=[],
        metavar="NAME[,NAME...]",
        help="Preset name(s) to run. Defaults to all presets.",
    )
    parser.add_argument(
        "--config-json",
        type=Path,
        default=None,
        help="Optional JSON file with shared BallTrackConfig overrides applied to every preset.",
    )
    parser.add_argument(
        "--config-override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Shared BallTrackConfig override applied to every preset. Can be passed multiple times.",
    )
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse existing detections_meta_*.json and detections_coco_*.json if present.",
    )
    parser.add_argument("--no-draw-base-roi", action="store_true")
    parser.add_argument("--no-draw-active-search", action="store_true")
    parser.add_argument("--no-draw-trace", action="store_true")
    return parser


def resolve_preset_names(requested: Sequence[str]) -> List[str]:
    tokens: List[str] = []
    for item in requested:
        for token in str(item).split(","):
            token = token.strip()
            if token:
                tokens.append(token)

    names = tokens or list(DEFAULT_PRESET_NAMES)
    resolved: List[str] = []
    seen = set()
    for name in names:
        if name not in PRESET_OVERRIDES:
            valid = ", ".join(DEFAULT_PRESET_NAMES)
            raise ValueError(f"Unknown preset '{name}'. Expected one of: {valid}")
        if name in seen:
            continue
        resolved.append(name)
        seen.add(name)
    return resolved


def output_paths(output_dir: Path, run_tag: str) -> Dict[str, Path]:
    return {
        "annotated_video": output_dir / f"annotated_{run_tag}.mp4",
        "coco_json": output_dir / f"detections_coco_{run_tag}.json",
        "meta_json": output_dir / f"detections_meta_{run_tag}.json",
        "benchmark_json": output_dir / f"detections_coco_{run_tag}.benchmark_report.json",
    }


def build_leaderboard(run_reports: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    leaderboard: List[Dict[str, Any]] = []
    for preset_name, payload in run_reports.items():
        summary = payload["summary"]
        leaderboard.append(
            {
                "preset": preset_name,
                "coverage_ratio": float(summary["frame_metrics"]["coverage_ratio"]),
                "longest_no_ball_gap_frames": int(summary["gap_metrics"]["longest_no_ball_gap_frames"]),
                "track_resets": int(
                    summary["manager_stats"].get("net_track_resets", summary["manager_stats"].get("track_resets", 0))
                ),
                "raw_track_resets": int(
                    summary["manager_stats"].get("raw_track_resets", summary["manager_stats"].get("track_resets", 0))
                ),
                "track_rejoins": int(summary["manager_stats"].get("track_rejoins", 0)),
                "longest_track_frames": int(summary["track_metrics"]["longest_track_frames"]),
                "reacquire_successes": int(summary["manager_stats"].get("reacquire_successes", 0)),
            }
        )

    leaderboard.sort(
        key=lambda row: (
            -row["coverage_ratio"],
            row["longest_no_ball_gap_frames"],
            row["track_resets"],
            -row["longest_track_frames"],
            -row["reacquire_successes"],
        )
    )
    return leaderboard


def _run_single_preset(args: argparse.Namespace, preset_name: str) -> Dict[str, Any]:
    paths = output_paths(args.output_dir, preset_name)
    shared_overrides = list(args.config_override)
    preset_overrides = list(PRESET_OVERRIDES[preset_name])
    effective_overrides = shared_overrides + preset_overrides

    should_reuse = args.reuse_existing and paths["meta_json"].exists() and paths["coco_json"].exists()
    if not should_reuse:
        cmd = [
            sys.executable,
            "-m",
            "product_pipeline.research.run_ball_track_v2",
            "--input-video",
            str(args.input_video),
            "--output-dir",
            str(args.output_dir),
            "--model-name",
            str(args.model_name),
            "--weights",
            str(args.weights),
            "--run-tag",
            preset_name,
        ]
        if args.config_json is not None:
            cmd.extend(["--config-json", str(args.config_json)])
        for override in effective_overrides:
            cmd.extend(["--config-override", override])
        if args.no_draw_base_roi:
            cmd.append("--no-draw-base-roi")
        if args.no_draw_active_search:
            cmd.append("--no-draw-active-search")
        if args.no_draw_trace:
            cmd.append("--no-draw-trace")
        env = os.environ.copy()
        subprocess.run(
            cmd,
            check=True,
            env=env,
        )

    summary = summarize_run(paths["meta_json"], paths["coco_json"])
    report = {"candidate": summary}
    with paths["benchmark_json"].open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return {
        "preset_overrides": preset_overrides,
        "shared_overrides": shared_overrides,
        "effective_overrides": effective_overrides,
        "paths": {key: str(value) for key, value in paths.items()},
        "summary": summary,
    }


def run_sweep(args: argparse.Namespace) -> Dict[str, Any]:
    if not args.input_video.exists():
        raise FileNotFoundError(f"Input video not found: {args.input_video}")
    if not args.weights.exists():
        raise FileNotFoundError(f"Model weights not found: {args.weights}")
    if args.config_json is not None and not args.config_json.exists():
        raise FileNotFoundError(f"Config JSON not found: {args.config_json}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    preset_names = resolve_preset_names(args.preset)
    if "baseline" in preset_names:
        preset_names = ["baseline"] + [name for name in preset_names if name != "baseline"]

    run_reports: Dict[str, Dict[str, Any]] = {}
    baseline_summary: Dict[str, Any] | None = None

    for preset_name in preset_names:
        report = _run_single_preset(args, preset_name)
        if preset_name == "baseline":
            baseline_summary = report["summary"]
        elif baseline_summary is not None:
            delta = compare_summaries(baseline_summary, report["summary"])
            report["delta_vs_baseline"] = delta
            benchmark_path = Path(report["paths"]["benchmark_json"])
            with benchmark_path.open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "candidate": report["summary"],
                        "baseline": baseline_summary,
                        "delta": delta,
                    },
                    f,
                    indent=2,
                )
        run_reports[preset_name] = report

        frame_metrics = report["summary"]["frame_metrics"]
        gap_metrics = report["summary"]["gap_metrics"]
        manager_stats = report["summary"]["manager_stats"]
        print(
            f"[{preset_name}] coverage={frame_metrics['coverage_ratio']:.3f} "
            f"longest_gap={gap_metrics['longest_no_ball_gap_frames']}f "
            f"track_resets={int(manager_stats.get('net_track_resets', manager_stats.get('track_resets', 0)))} "
            f"raw_track_resets={int(manager_stats.get('raw_track_resets', manager_stats.get('track_resets', 0)))} "
            f"track_rejoins={int(manager_stats.get('track_rejoins', 0))} "
            f"reacquires={int(manager_stats.get('reacquire_successes', 0))}"
        )

    leaderboard = build_leaderboard(run_reports)
    summary_payload = {
        "input_video": str(args.input_video),
        "weights": str(args.weights),
        "output_dir": str(args.output_dir),
        "preset_names": preset_names,
        "reuse_existing": bool(args.reuse_existing),
        "shared_config_json": str(args.config_json) if args.config_json is not None else None,
        "shared_config_overrides": list(args.config_override),
        "leaderboard": leaderboard,
        "recommended_preset": leaderboard[0]["preset"] if leaderboard else None,
        "runs": run_reports,
    }

    summary_path = args.output_dir / "ball_track_v2_sweep_report.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"Saved sweep report: {summary_path}")
    if leaderboard:
        best = leaderboard[0]
        print(
            f"Best preset: {best['preset']} "
            f"(coverage={best['coverage_ratio']:.3f}, "
            f"longest_gap={best['longest_no_ball_gap_frames']}f, "
            f"track_resets={best['track_resets']})"
        )
    return summary_payload


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_sweep(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
