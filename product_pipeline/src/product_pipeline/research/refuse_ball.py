"""Redo a finished run's ball post-filter and camera fusion from per-camera raw tracks, optionally spliced.

``run_game --reuse-detections-from`` re-fuses a bundle's raw ball tracks, but it also redoes identity and every
metric (about 8 minutes and 7 GB on QF-1). Ball tracks tested on window clips (``ball_window_test``) change only the
ball, so this redoes only what depends on it, with the same production calls as the reuse path
(``annotate_ball_projection_metadata``, ``filter_product_ball_tracks``, ``fuse_ball_timelines`` with the run's
``ball_fusion`` settings), then the touch stage (``reanalyse_touches``).

The new bundle links every other file of the run and writes ``ball_tracks_<camera>[_raw].json``,
``ball_timeline.json``, a ``run_manifest.json`` whose ``ball_tracking.post_filter`` describes the new tracks,
``game_analytics.json`` and ``post_game_report.json``. With no results it must reproduce the run's own
``ball_timeline.json`` (``--check``).

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.refuse_ball \\
      --run-dir output/aws_pilot/qf2_auto_teams --results-dir <still_lock_results>/still --match qf2 \\
      --out-dir <out>/qf2_still
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..ball_static_object_filter import filter_product_ball_tracks
from ..ball_tracking import annotate_ball_projection_metadata, fuse_ball_timelines
from ..calibrate_field import load_field_spec, solve_field_calibration
from .build_touch_label_pack import run_alignment
from .reanalyse_touches import reanalyse

WRITTEN = {
    "ball_tracks_left.json",
    "ball_tracks_right.json",
    "ball_tracks_left_raw.json",
    "ball_tracks_right_raw.json",
    "ball_timeline.json",
    "run_manifest.json",
}


def _load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def splice_results(raw: Dict[str, Any], results_dir: Optional[Path], match: str, camera: str) -> int:
    """Put each clip result's window frames (from ``window_start`` on) into the camera's raw track."""
    if results_dir is None:
        return 0
    by_index = {int(f["frame_index"]): i for i, f in enumerate(raw["frames"])}
    replaced = 0
    for result in sorted(results_dir.glob(f"{match}_w*_{camera}.json")):
        payload = _load(result)
        start = int(payload["test"]["window_start"])
        for frame in payload["frames"]:
            index = int(frame["frame_index"])
            if index >= start and index in by_index:
                raw["frames"][by_index[index]] = frame
                replaced += 1
    return replaced


def refuse(
    run_dir: Path, results_dir: Optional[Path] = None, match: str = ""
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """The run's ball timeline, from its raw tracks with any clip results spliced in."""
    manifest = _load(run_dir / "run_manifest.json")
    inputs = manifest["inputs"]
    field_spec = load_field_spec(Path(inputs["field_spec"]))
    calibration = solve_field_calibration(Path(inputs["calibration_points"]), Path(inputs["field_spec"]))
    align = run_alignment(manifest)
    fusion = (manifest.get("settings") or {})["ball_fusion"]
    fps = float(manifest.get("fps") or 30.0)
    raw: Dict[str, Dict[str, Any]] = {}
    filtered: Dict[str, Dict[str, Any]] = {}
    reports: Dict[str, Any] = {}
    spliced: Dict[str, int] = {}
    for camera in ("left", "right"):
        track = _load(run_dir / f"ball_tracks_{camera}_raw.json")
        spliced[camera] = splice_results(track, results_dir, match, camera)
        h = np.asarray(calibration[f"{camera}_camera"]["homography_img_to_field"], dtype=np.float64)
        raw[camera] = annotate_ball_projection_metadata(track, h, field_spec)
        filtered[camera], reports[camera] = filter_product_ball_tracks(raw[camera])
    timeline = fuse_ball_timelines(
        left_ball=filtered["left"],
        right_ball=filtered["right"],
        alignment_left_start=align["left_start_frame"],
        alignment_right_start=align["right_start_frame"],
        aligned_frames=align["aligned_frames"],
        fps=fps,
        max_speed_mps=float(fusion["max_speed_mps"]),
        interpolate_max_gap=int(fusion["interpolate_max_gap_frames"]),
        fuse_agreeing_detections=bool(fusion["fuse_agreeing_detections"]),
        agree_tol_m=float(fusion["agreement_tolerance_m"]),
        field_spec=field_spec,
        max_projection_clamp_distance_m=float(fusion["max_projection_clamp_distance_m"]),
        right_frame_map=None,
    )
    return timeline, raw, filtered, {"cameras": reports, "spliced_frames": spliced}


def write_bundle(run_dir: Path, out_dir: Path, results_dir: Optional[Path], match: str) -> Dict[str, Any]:
    timeline, raw, filtered, stats = refuse(run_dir, results_dir, match)
    out_dir.mkdir(parents=True, exist_ok=True)
    for source in run_dir.iterdir():
        target = out_dir / source.name
        if source.name not in WRITTEN and source.name not in ("game_analytics.json", "post_game_report.json"):
            if not target.exists():
                target.symlink_to(source.resolve())
    for camera in ("left", "right"):
        (out_dir / f"ball_tracks_{camera}_raw.json").write_text(json.dumps(raw[camera]), encoding="utf-8")
        (out_dir / f"ball_tracks_{camera}.json").write_text(json.dumps(filtered[camera]), encoding="utf-8")
    (out_dir / "ball_timeline.json").write_text(json.dumps(timeline), encoding="utf-8")
    manifest = _load(run_dir / "run_manifest.json")
    post_filter = dict((manifest.get("ball_tracking") or {}).get("post_filter") or {})
    post_filter["cameras"] = stats["cameras"]
    post_filter["spliced_from"] = {"results": str(results_dir) if results_dir else None, **stats["spliced_frames"]}
    manifest.setdefault("ball_tracking", {})["post_filter"] = post_filter
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    # the touch stage and the report on the new ball timeline, in place
    staging = out_dir.parent / f".{out_dir.name}_touches"
    summary = reanalyse(out_dir, staging)
    for name in ("game_analytics.json", "post_game_report.json"):
        (staging / name).replace(out_dir / name)
    for item in staging.iterdir():
        item.unlink()
    staging.rmdir()
    return {
        "spliced_frames": stats["spliced_frames"],
        "fused_ball_frames": sum(1 for f in timeline if f.get("ball_detected")),
        "touches": summary["touches"],
        "passes": summary["passes"],
    }


def check_reproduces(run_dir: Path) -> int:
    """Frames where re-fusing the run's own raw tracks differs from its ball timeline (0 expected)."""
    timeline, _, _, _ = refuse(run_dir)
    original = {int(f["aligned_frame_index"]): f for f in _load(run_dir / "ball_timeline.json")}
    keys = ("ball_detected", "ball_xy_m", "source", "fusion_decision")
    return sum(
        1 for f in timeline if any(f.get(k) != original.get(int(f["aligned_frame_index"]), {}).get(k) for k in keys)
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Redo a run's ball post-filter, fusion and touches.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=None, help="One label's ball_window_test results.")
    parser.add_argument("--match", default="", help="The match name the results use (qf1, qf2).")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--check", action="store_true", help="Only check that re-fusing reproduces the run.")
    args = parser.parse_args(argv)
    if args.check:
        differing = check_reproduces(args.run_dir)
        print(f"{args.run_dir.name}: {differing} frames differ from the run's ball timeline")
        return 0 if differing == 0 else 1
    if args.out_dir is None:
        parser.error("--out-dir is required unless --check")
    print(json.dumps(write_bundle(args.run_dir, args.out_dir, args.results_dir, args.match), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
