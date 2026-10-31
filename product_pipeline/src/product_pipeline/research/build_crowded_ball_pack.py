"""Build a ball-labelling pack of crowded moments: the ball vanishes from a camera among players.

On labelled touches, most of the ball the tracker loses is lost among players (a quarter of QF-2's touches leave
no contact in the ball track). This finds, in each camera's own post-filtered ball track, every gap of
``min_gap``-``max_gap`` frames that starts right after a detection with at least ``min_near`` players within
``near_m`` of that detection, outside held-out windows (with a margin either side), samples up to three frames per
gap, and writes them with a ``hard_mining_manifest.json`` that ``serve_ball_hard_mining_labeler`` serves and
``export_ball_training_coco`` turns into a detector training set. Each frame carries ``hint_px``, where the ball
was last seen in that camera, so the labeller can point at it.

    python -m product_pipeline.research.build_crowded_ball_pack \\
        --run qf1=output/aws_pilot/qf1_heldout_validated --exclude qf1=5400-14400 --exclude qf1=28800-37800 \\
        --run qf2=output/aws_pilot/qf2_auto_teams --exclude qf2=9000-18000 \\
        --out-dir data_output/ball_track_v2_gt/ball_crowded_mining_v1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2

SIDES = ("left", "right")


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _detected(frame: Dict[str, Any]) -> bool:
    return bool(frame.get("ball_detected")) and frame.get("source") == "detection"


def crowded_gaps(
    track: Sequence[Dict[str, Any]],
    near_count: Callable[[Dict[str, Any]], Optional[int]],
    min_gap: int = 5,
    max_gap: int = 90,
) -> List[Dict[str, Any]]:
    """Gaps in one camera's track (by position in ``track``) that start right after a detection, with
    ``near_count(detection_frame)`` players around it. ``near_count`` returns the number of players near the
    detection's field position at that frame."""
    gaps: List[Dict[str, Any]] = []
    i, n = 0, len(track)
    last: Optional[int] = None
    while i < n:
        if _detected(track[i]):
            last = i
            i += 1
            continue
        j = i
        while j < n and not _detected(track[j]):
            j += 1
        length = j - i
        if last is not None and i - last == 1 and min_gap <= length <= max_gap and j < n:
            near = near_count(track[last])
            if near is not None:
                gaps.append({"start": i, "length": length, "seen": last, "near": near})
        i = j
    return gaps


def sample_offsets(length: int, per_gap: int = 3) -> List[int]:
    """Up to ``per_gap`` frames inside a gap: just after it starts, the middle, just before it ends."""
    picks = [2, length // 2, length - 3][:per_gap]
    return sorted({min(max(0, p), length - 1) for p in picks})


def excluded(aligned: int, ranges: Sequence[Tuple[int, int]], margin: int) -> bool:
    return any(a - margin <= aligned < b + margin for a, b in ranges)


def _players_near(frame: Dict[str, Any], point: Sequence[float], near_m: float) -> int:
    seen: Dict[int, Tuple[float, float]] = {}
    for p in frame.get("players", []):
        gid = p.get("global_player_id")
        if gid is None or p.get("x_m") is None:
            continue
        seen.setdefault(int(gid), (float(p["x_m"]), float(p["y_m"])))
    return sum(1 for x, y in seen.values() if math.hypot(x - point[0], y - point[1]) <= near_m)


def _extract(video: Path, frame_indices: Sequence[int], out_paths: Dict[int, Path]) -> None:
    """Decode in order and write the wanted frames; seeking is not frame-exact."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video}")
    try:
        position = 0
        for target in sorted(set(frame_indices)):
            while position < target:
                if not cap.grab():
                    raise ValueError(f"{video} ended at frame {position}, before frame {target}")
                position += 1
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Could not read frame {target} from {video}")
            position += 1
            cv2.imwrite(str(out_paths[target]), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    finally:
        cap.release()


def build_crowded_ball_pack(
    runs: Dict[str, Path],
    exclude: Dict[str, List[Tuple[int, int]]],
    out_dir: Path,
    repo_root: Path,
    near_m: float = 2.0,
    min_near: int = 2,
    min_gap: int = 5,
    max_gap: int = 90,
    margin_s: float = 5.0,
    per_gap: int = 3,
) -> Dict[str, Any]:
    if (out_dir / "ball_labels.json").exists():
        raise FileExistsError(f"{out_dir} already has ball_labels.json; build the pack somewhere else")
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}
    for name, run_dir in runs.items():
        manifest = _load_json(run_dir / "run_manifest.json")
        fps = float(manifest.get("fps") or 30.0)
        alignment = manifest["alignment"]
        starts = {"left": int(alignment["left_start_frame"]), "right": int(alignment["right_start_frame"])}
        positions = {
            int(f["aligned_frame_index"]): f for f in _load_json(run_dir / "field_positions_timeline.json")["frames"]
        }
        margin = int(round(margin_s * fps))
        for side in SIDES:
            track = _load_json(run_dir / f"ball_tracks_{side}.json")["frames"]
            video = Path(manifest["inputs"][f"{side}_video"])

            def near_count(detection: Dict[str, Any]) -> Optional[int]:
                aligned = int(detection["frame_index"]) - starts[side]
                if excluded(aligned, exclude.get(name, []), margin) or detection.get("ball_xy_m") is None:
                    return None
                count = _players_near(positions.get(aligned, {}), detection["ball_xy_m"], near_m)
                return count if count >= min_near else None

            gaps = crowded_gaps(track, near_count, min_gap, max_gap)
            clip_id = f"{name}_{side}"
            wanted: Dict[int, Path] = {}
            for gap in gaps:
                seen = track[gap["seen"]]
                for offset in sample_offsets(gap["length"], per_gap):
                    camera_frame = int(track[gap["start"] + offset]["frame_index"])
                    aligned = camera_frame - starts[side]
                    if excluded(aligned, exclude.get(name, []), margin):
                        continue
                    path = frames_dir / f"{clip_id}_f{camera_frame:07d}.jpg"
                    wanted[camera_frame] = path
                    rows.append(
                        {
                            "clip_id": clip_id,
                            "frame_index": camera_frame,
                            "aligned_frame": aligned,
                            "mining_role": "core_miss",
                            "image_path": str(path.resolve().relative_to(repo_root.resolve())),
                            "source_video": str(video),
                            "hint_px": [float(v) for v in (seen.get("raw_center_px") or seen["center_px"])],
                            "frames_since_seen": camera_frame - int(seen["frame_index"]),
                            "players_near": gap["near"],
                        }
                    )
            _extract(video, list(wanted), wanted)
            summary[clip_id] = {"gaps": len(gaps), "frames": len(wanted)}
    rows.sort(key=lambda r: (r["clip_id"], r["frame_index"]))
    manifest_out = {
        "benchmark_set": "ball_crowded_mining_v1",
        "note": (
            "Crowded moments: the ball vanishes from a camera with players around it. Held-out touch windows "
            "and a margin either side are excluded. hint_px = where that camera last saw the ball."
        ),
        "selection": {
            "near_m": near_m,
            "min_near": min_near,
            "min_gap_frames": min_gap,
            "max_gap_frames": max_gap,
            "margin_s": margin_s,
            "per_gap": per_gap,
            "excluded_aligned_ranges": {k: [list(r) for r in v] for k, v in exclude.items()},
        },
        "summary": summary,
        "frames": rows,
    }
    (out_dir / "hard_mining_manifest.json").write_text(json.dumps(manifest_out, indent=1), encoding="utf-8")
    return manifest_out


def _named(values: Sequence[str]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for value in values:
        name, _, rest = value.partition("=")
        if not name or not rest:
            raise ValueError(f"Expected NAME=VALUE, not {value!r}")
        out.setdefault(name, []).append(rest)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a ball-labelling pack of crowded ball-lost moments.")
    parser.add_argument("--run", action="append", required=True, help="NAME=RUN_DIR; repeat.")
    parser.add_argument("--exclude", action="append", default=[], help="NAME=START-END aligned frames; repeat.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--near-m", type=float, default=2.0)
    parser.add_argument("--min-near", type=int, default=2)
    parser.add_argument("--min-gap", type=int, default=5)
    parser.add_argument("--max-gap", type=int, default=90)
    parser.add_argument("--margin-s", type=float, default=5.0)
    parser.add_argument("--per-gap", type=int, default=3)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    runs = {name: Path(paths[0]) for name, paths in _named(args.run).items()}
    exclude = {
        name: [tuple(int(x) for x in r.split("-")) for r in ranges] for name, ranges in _named(args.exclude).items()
    }
    manifest = build_crowded_ball_pack(
        runs,
        exclude,
        args.out_dir,
        args.repo_root,
        near_m=args.near_m,
        min_near=args.min_near,
        min_gap=args.min_gap,
        max_gap=args.max_gap,
        margin_s=args.margin_s,
        per_gap=args.per_gap,
    )
    for clip_id, counts in manifest["summary"].items():
        print(f"{clip_id}: {counts['gaps']} crowded gaps -> {counts['frames']} frames")
    print(f"frames={len(manifest['frames'])} manifest={args.out_dir / 'hard_mining_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
