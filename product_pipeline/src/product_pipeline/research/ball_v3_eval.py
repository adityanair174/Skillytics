"""Score ball tracker V3 on cached candidates (research/ball_v3_candidates.py), the way the benchmark of
record scores V2 (research/ab_ball_track_v2_paired_benchmark: the same post-stack and scorer).

    python -m product_pipeline.research.ball_v3_eval --candidates-root output/ball_v3_2026_12/candidates_v1 \
        --out output/ball_v3_2026_12/eval/dev_try1 --set dev [--param restart_cost=2.0 ...]

`--set dev` scores the tuning clips (the proposer's dev labels); `--set benchmark` scores paired_benchmark_v2
against V2's run of record; `--set fresh` scores round 2's fresh benchmark (research/ball_v3_fresh_pack) against
V2's run on the same clips, with no hand-confirmed static spots for either. Each benchmark look is a pre-registered event
(evidence/benchmarks/ball-v3-2026-12/PREREGISTRATION.md): record it in RESULTS.md.

Also reports Stage 1's ceiling per clip: labelled-visible frames with any candidate, boxed frames with a
candidate within 2 ball widths, and non-visible frames with any candidate (what reporting everything would
cost).
"""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..ball_v3.solver import SolverSettings, solve
from .ab_ball_track_v2_paired_benchmark import post_stack, score
from .evaluate_ball_track_v2_gt import evaluate_run

DATA = Path("/Users/adityanair/Dev/skillytics")
BENCH_GT = DATA / "data_output/ball_track_v2_gt/paired_benchmark_v2/gt_labels"
DEV_GT = DATA / ".worktrees/ball-v3/evidence/benchmarks/ball-proposer-2026-11/dev_gt"
V2_RUN_OF_RECORD = DATA / "output/ball_proposer_2026_11/ab_v2/baseline"
CLASSIFICATIONS = (
    DATA / ".worktrees/ball-v3/product_pipeline/samples/static_object_classifications.paired_benchmark_v2.json"
)
BENCH_CLIPS = [f"{c}_cam{k}" for c in ("anchor_jan19", "jan19_g2", "qf1", "prokick_game1", "night") for k in (0, 1)]
DEV_CLIPS = ["qf2_cam0_780s_90s", "qf2_cam1_780s_90s"]
FRESH_PACK = DATA / "data_output/ball_track_v2_gt/ball_v3_fresh_2026_12"
FRESH_CLIPS = [
    f"{c}_cam{k}" for c in ("jan19_g3", "jan19_g4", "prokick_game2", "qf1_13m", "night_13m30") for k in (0, 1)
]


def load_candidates(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def to_coco(solved: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, Any]:
    images, annotations = [], []
    for fr in solved["frames"]:
        f = int(fr["frame_index"])
        images.append(
            {"id": f + 1, "frame_index": f, "width": record["width"], "height": record["height"], "file_name": f"{f}"}
        )
        if "x" not in fr:
            continue
        w, h = float(fr["w"]), float(fr["h"])
        annotations.append(
            {
                "id": len(annotations) + 1,
                "image_id": f + 1,
                "category_id": 1,
                "bbox": [fr["x"] - w / 2.0, fr["y"] - h / 2.0, w, h],
                "area": w * h,
                "iscrowd": 0,
                "score": float(fr["score"]),
                "track_id": int(fr["chain"]),
                "source": fr["source"],
                "center_xy": [fr["x"], fr["y"]],
                "confirmed": True,
            }
        )
    return {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "sports ball"}]}


def ceiling(record: Dict[str, Any], gt_json: Path) -> Dict[str, int]:
    gt = json.loads(gt_json.read_text())
    cands = {int(fr["f"]): fr["c"] for fr in record["frames"]}
    out = {"visible": 0, "visible_with_candidate": 0, "boxed": 0, "boxed_candidate_within_2bw": 0}
    out.update({"non_visible": 0, "non_visible_with_candidate": 0})
    for row in gt["frames"]:
        vis, c = row["visibility"], cands.get(int(row["frame_index"]), [])
        if vis == "visible":
            out["visible"] += 1
            out["visible_with_candidate"] += bool(c)
            if row.get("bbox_xyxy"):
                x1, y1, x2, y2 = row["bbox_xyxy"]
                bw = ((x2 - x1) + (y2 - y1)) / 2.0
                gx, gy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                out["boxed"] += 1
                out["boxed_candidate_within_2bw"] += any(np.hypot(k[0] - gx, k[1] - gy) <= 2.0 * bw for k in c)
        elif vis in ("occluded", "out_of_frame"):
            out["non_visible"] += 1
            out["non_visible_with_candidate"] += bool(c)
    return out


def settings_from(params: Sequence[str]) -> SolverSettings:
    settings = SolverSettings()
    types = {f.name: f.type for f in fields(SolverSettings)}
    for item in params:
        key, value = item.split("=", 1)
        if key not in types:
            raise SystemExit(f"unknown solver setting {key}")
        settings = replace(settings, **{key: int(value) if types[key] in (int, "int") else float(value)})
    return settings


def evaluate_clip(
    clip: str,
    record: Dict[str, Any],
    gt_json: Path,
    out_dir: Path,
    settings: SolverSettings,
    classifications: List[Dict[str, Any]],
    whole_clip: bool = False,
) -> Dict[str, Any]:
    solved = solve(record, settings)
    coco = to_coco(solved, record)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = out_dir / "detections_meta_v3.json"
    meta.write_text(json.dumps({"fps": record["fps"], "clip": clip}))
    (out_dir / "detections_coco_v3.json").write_text(json.dumps(coco))
    post = out_dir / "detections_coco_v3.post.json"
    post.write_text(json.dumps(post_stack(coco, clip, classifications, whole_clip)))
    report = evaluate_run(meta, post, gt_json)
    (out_dir / "gt_report_v3.json").write_text(json.dumps(report, indent=1, default=str))
    (out_dir / "solved_v3.json").write_text(json.dumps({k: v for k, v in solved.items() if k != "frames"}, indent=1))
    return {
        "v3": score(report),
        "ceiling": ceiling(record, gt_json),
        "chains": solved["chains"],
        "static_clusters": len(solved["static_clusters"]),
        "launched": sum(c["match_ball"] for c in solved["static_clusters"]),
    }


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def v2_score(clip: str, gt_json: Path, out_dir: Path, run_root: Path = V2_RUN_OF_RECORD) -> Optional[Dict[str, int]]:
    """V2's run of record re-scored on the same label file as V3 (its stored post-filtered detections, not
    re-tracked), so a label change can never favour one tracker."""
    run = run_root / clip
    meta, post = run / "detections_meta_baseline.json", run / "detections_coco_baseline.post.json"
    if not (meta.exists() and post.exists()):
        return None
    report = evaluate_run(meta, post, gt_json)
    (out_dir / "gt_report_v2_rescored.json").write_text(json.dumps(report, indent=1, default=str))
    return score(report)


KEYS = (
    "visible_labeled",
    "visible_hits",
    "boxed_frames",
    "centre_within_2_bw",
    "centre_beyond_5_bw",
    "non_visible_labeled",
    "non_visible_fp_frames",
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidates-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--set", choices=("dev", "benchmark", "fresh"), required=True)
    p.add_argument("--clip", action="append", default=None)
    p.add_argument("--gt-dir", type=Path, default=None, help="label folder (default: the live labels of the set)")
    p.add_argument("--param", action="append", default=[], help="solver setting KEY=VALUE (repeatable)")
    p.add_argument("--pack", type=Path, default=None, help="--set fresh: the fresh pack (default: round 2's)")
    p.add_argument(
        "--dead-ball-over",
        choices=("reports", "clip"),
        default="reports",
        help="what the post-stack's dead-ball span is a fraction of: first-to-last report (round 2) or the clip "
        "(round 3); V3 here, V2 in the pack's stored post-filtered detections, which must match",
    )
    args = p.parse_args(argv)
    settings = settings_from(args.param)
    whole_clip = args.dead_ball_over == "clip"
    pack = args.pack or FRESH_PACK
    if args.set == "fresh":
        pack_info = json.loads((pack / "PACK.json").read_text())
        if pack_info.get("dead_ball_over", "reports") != args.dead_ball_over:
            raise SystemExit(f"{pack} stores V2 with dead_ball_over={pack_info.get('dead_ball_over', 'reports')}")
    classifications = json.loads(CLASSIFICATIONS.read_text())["classifications"] if args.set == "benchmark" else []
    default_clips = {"benchmark": BENCH_CLIPS, "dev": DEV_CLIPS, "fresh": FRESH_CLIPS}
    default_gt = {"benchmark": BENCH_GT, "dev": DEV_GT, "fresh": pack / "gt_labels"}
    clips = args.clip or default_clips[args.set]
    rows, totals = [], {"v3": {}, "v2": {}, "ceiling": {}}
    for clip in clips:
        cand = args.candidates_root / f"{clip}.json.gz"
        if not cand.exists():
            print(f"{clip}: no candidates yet")
            continue
        gt = (args.gt_dir or default_gt[args.set]) / f"{clip}.gt.json"
        row = {
            "clip": clip,
            **evaluate_clip(clip, load_candidates(cand), gt, args.out / clip, settings, classifications, whole_clip),
        }
        if args.set in ("benchmark", "fresh"):
            run_root = V2_RUN_OF_RECORD if args.set == "benchmark" else pack / "v2"
            row["v2"] = v2_score(clip, gt, args.out / clip, run_root)
        rows.append(row)
        for part in ("v3", "v2", "ceiling"):
            for k, v in (row.get(part) or {}).items():
                totals[part][k] = totals[part].get(k, 0) + v
        brief = {k: row["v3"][k] for k in KEYS}
        print(
            json.dumps(
                {
                    "clip": clip,
                    "v3": brief,
                    "v2": {k: row["v2"][k] for k in KEYS} if row.get("v2") else None,
                    "ceiling": row["ceiling"],
                    "chains": row["chains"],
                    "static": row["static_clusters"],
                    "launched": row["launched"],
                }
            )
        )
    gt_root = args.gt_dir or default_gt[args.set]
    labels = {c["clip"]: _sha256(gt_root / f"{c['clip']}.gt.json") for c in rows}
    summary = {"set": args.set, "gt_dir": str(gt_root), "labels_sha256": labels, "settings": settings.__dict__}
    summary.update({"dead_ball_over": args.dead_ball_over, "pack": str(pack) if args.set == "fresh" else None})
    summary.update({"clips": rows, "totals": totals})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(
        json.dumps(
            {
                "totals": {k: {kk: totals[k].get(kk) for kk in KEYS if kk in totals[k]} for k in ("v3", "v2")},
                "ceiling": totals["ceiling"],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
