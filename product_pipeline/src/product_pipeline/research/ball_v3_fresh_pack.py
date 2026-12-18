"""Ball tracker V3, round 2: the fresh benchmark's label pack (evidence/benchmarks/ball-v3-2026-12/PREREGISTRATION.md).

For each fresh clip, the frames the owner labels are chosen by a fixed rule, before any label exists:

- 45 sparse frames: every 30th, from frame 15;
- 30 focus frames: up to 10 where only V3 reports a ball, up to 10 where only V2 does, and up to 10 where both
  report one more than 5 ball widths apart (ball width: the mean side of the two boxes). Each pool is drawn at
  random (seed fixed per clip), never within 5 frames of a frame already chosen; a pool that runs short is
  topped up at random from the rest of the clip, so every clip gets the same count and neither tracker's
  misses get more frames than the other's.

Both trackers are read after the benchmark post-stack with no hand-confirmed static spots (none exist for
these clips): V2 from its run (`detections_coco_baseline.json`), V3 solved from its Stage 1 candidates.

``build`` writes, under --out: gt_labels/<clip>.gt.json (every chosen frame "todo"), manifest.json and
focus.json for ``serve_ball_box_picker``, focus_sources.json (which pool each frame came from; the picker
never shows it), v2/<clip>/ and v3/<clip>/ (the post-stacked detections both are scored on) and PACK.json
(inputs and sha256s). It never overwrites a label file.

    python -m product_pipeline.research.ball_v3_fresh_pack build \\
        --videos data/test_videos/ball_v3_fresh_2026_12 \\
        --v2-root output/ball_v3_2026_12/fresh/v2 --candidates-root output/ball_v3_2026_12/fresh/candidates \\
        --out data_output/ball_track_v2_gt/ball_v3_fresh_2026_12
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..ball_v3.solver import SOLVER_VERSION, SolverSettings, solve
from .ab_ball_track_v2_paired_benchmark import post_stack
from .ball_v3_eval import FRESH_CLIPS, load_candidates, to_coco
from .evaluate_ball_track_v2_gt import _load_tracker_frames

SPARSE_EVERY, SPARSE_FIRST = 30, 15
POOL_SIZE, MIN_GAP, FAR_BW = 10, 5, 5.0
POOLS = ("v3_only", "v2_only", "far_apart")
SEED = 20261213

Box = Tuple[float, float, float, float]


def clip_seed(clip: str) -> int:
    return SEED + zlib.crc32(clip.encode("utf-8"))


def frame_pools(v2: Mapping[int, Box], v3: Mapping[int, Box], n_frames: int) -> Dict[str, List[int]]:
    """Each frame's pool: only V3 reports a ball, only V2 does, or both do, far apart (else none)."""
    pools: Dict[str, List[int]] = {p: [] for p in POOLS}
    for f in range(n_frames):
        a, b = v2.get(f), v3.get(f)
        if b is not None and a is None:
            pools["v3_only"].append(f)
        elif a is not None and b is None:
            pools["v2_only"].append(f)
        elif a is not None and b is not None:
            width = (a[2] - a[0] + a[3] - a[1] + b[2] - b[0] + b[3] - b[1]) / 4.0
            distance = float(np.hypot((a[0] + a[2] - b[0] - b[2]) / 2.0, (a[1] + a[3] - b[1] - b[3]) / 2.0))
            if distance > FAR_BW * max(width, 1.0):
                pools["far_apart"].append(f)
    return pools


def sample_frames(
    v2: Mapping[int, Box], v3: Mapping[int, Box], n_frames: int, seed: int
) -> Tuple[List[int], Dict[int, str]]:
    """The frames to label (sorted) and the pool each came from ('sparse', a pool name, or 'top_up')."""
    rng = np.random.default_rng(seed)
    source: Dict[int, str] = {f: "sparse" for f in range(SPARSE_FIRST, n_frames, SPARSE_EVERY)}
    focus: List[int] = []

    def free(f: int) -> bool:
        return f not in source and all(abs(f - g) >= MIN_GAP for g in focus)

    def draw(candidates: Sequence[int], count: int, name: str) -> int:
        taken = 0
        for f in rng.permutation(np.asarray(candidates, dtype=int)):
            if taken == count:
                break
            if free(int(f)):
                focus.append(int(f))
                source[int(f)] = name
                taken += 1
        return taken

    pools = frame_pools(v2, v3, n_frames)
    short = sum(POOL_SIZE - draw(pools[p], POOL_SIZE, p) for p in POOLS)
    draw(range(n_frames), short, "top_up")
    return sorted(source), source


def reported_boxes(coco_json: Path) -> Dict[int, Box]:
    """The ball each frame reports (highest score), as x1, y1, x2, y2."""
    _images, best = _load_tracker_frames(coco_json)
    return {f: tuple(float(v) for v in row["bbox_xyxy"]) for f, row in best.items()}  # type: ignore[misc]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(
    videos: Path,
    v2_root: Path,
    candidates_root: Path,
    out: Path,
    clips: Sequence[str],
    name: str = "ball_v3_fresh_2026_12",
    whole_clip: bool = False,
) -> Dict[str, Any]:
    """``whole_clip``: the post-stack's dead-ball filter measures over the whole clip (round 3's ruler) for
    both trackers' stored post-filtered detections."""
    labels = out / "gt_labels"
    # A label file is never overwritten, and a refused build writes nothing: a labelled pack keeps the detections
    # and provenance its labels were drawn from.
    existing = [str(labels / f"{clip}.gt.json") for clip in clips if (labels / f"{clip}.gt.json").exists()]
    if existing:
        raise FileExistsError(f"label files exist, nothing written: {', '.join(existing)}")
    labels.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {"name": name, "benchmark_set": name, "clips": []}
    focus: Dict[str, List[int]] = {}
    sources: Dict[str, Dict[str, str]] = {}
    pack: Dict[str, Any] = {
        "solver": SOLVER_VERSION,
        "seed": SEED,
        "dead_ball_over": "clip" if whole_clip else "reports",
        "clips": {},
    }
    for clip in clips:
        video = videos / f"{clip}.mp4"
        v2_coco = v2_root / clip / "detections_coco_baseline.json"
        candidates = candidates_root / f"{clip}.json.gz"
        record = load_candidates(candidates)
        n_frames = len(record["frames"])

        v2_dir, v3_dir = out / "v2" / clip, out / "v3" / clip
        v2_dir.mkdir(parents=True, exist_ok=True)
        v3_dir.mkdir(parents=True, exist_ok=True)
        v2_post = v2_dir / "detections_coco_baseline.post.json"
        v2_post.write_text(json.dumps(post_stack(json.loads(v2_coco.read_text()), clip, [], whole_clip)))
        (v2_dir / "detections_meta_baseline.json").write_text(json.dumps({"fps": record["fps"], "clip": clip}))
        v3_post = v3_dir / "detections_coco_v3.post.json"
        v3_coco = to_coco(solve(record, SolverSettings()), record)
        v3_post.write_text(json.dumps(post_stack(v3_coco, clip, [], whole_clip)))
        (v3_dir / "detections_meta_v3.json").write_text(json.dumps({"fps": record["fps"], "clip": clip}))

        frames, source = sample_frames(reported_boxes(v2_post), reported_boxes(v3_post), n_frames, clip_seed(clip))
        gt_json = labels / f"{clip}.gt.json"
        notes = {f: "sparse_sample" if source[f] == "sparse" else "focus" for f in frames}
        gt_json.write_text(
            json.dumps(
                {
                    "clip_id": clip,
                    "label": f"ball V3 fresh {clip}",
                    "video": str(video),
                    "notes": "Ball V3 round-2 fresh benchmark. Held ball = visible.",
                    "frames": [{"frame_index": f, "visibility": "todo", "notes": notes[f]} for f in frames],
                },
                indent=1,
            )
        )
        manifest["clips"].append(
            {
                "clip_id": clip,
                "label": f"ball V3 fresh {clip}",
                "camera": clip.rsplit("_", 1)[1],
                "input_video": str(video),
                "expected_input_video": str(video),
                "gt_json": str(gt_json),
                "meta_json": str(v2_dir / "detections_meta_baseline.json"),
                "coco_json": str(v2_coco),
            }
        )
        focus[clip] = frames
        sources[clip] = {str(f): source[f] for f in frames}
        counts = {name: sum(1 for f in frames if source[f] == name) for name in ("sparse", *POOLS, "top_up")}
        pack["clips"][clip] = {
            "frames": n_frames,
            "labelled": len(frames),
            "from": counts,
            "video_sha256": _sha256(video),
            "v2_coco_sha256": _sha256(v2_coco),
            "candidates_sha256": _sha256(candidates),
        }
        print(clip, counts, flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "focus.json").write_text(json.dumps(focus))
    (out / "focus_sources.json").write_text(json.dumps(sources, indent=1))
    (out / "PACK.json").write_text(json.dumps(pack, indent=1))
    return pack


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--videos", type=Path, required=True)
    b.add_argument("--v2-root", type=Path, required=True)
    b.add_argument("--candidates-root", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--clip", action="append", default=None)
    b.add_argument("--name", default="ball_v3_fresh_2026_12")
    b.add_argument(
        "--dead-ball-over",
        choices=("reports", "clip"),
        default="reports",
        help="what the dead-ball filter's span is a fraction of: first-to-last report (round 2) or the clip (round 3)",
    )
    args = p.parse_args(argv)
    build(
        args.videos,
        args.v2_root,
        args.candidates_root,
        args.out,
        args.clip or FRESH_CLIPS,
        args.name,
        args.dead_ball_over == "clip",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
