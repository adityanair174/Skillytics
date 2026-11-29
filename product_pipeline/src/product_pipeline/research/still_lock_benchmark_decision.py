"""Judge the still-lock fix on the benchmark of record (paired_benchmark_v2, ADR-0004) by the rule fixed before it ran.

The run is ``ab_ball_track_v2_paired_benchmark`` with the production config as baseline and
``...field_of_play.still_lock_split.json`` as candidate (``BALL_TRACKER_STILL_LOCK_2026_11.md``, "Benchmark of
record"). Each clip is one camera, scored on its own. The fix passes if:

1. the re-run ``anchor_jan19_cam0`` baseline gives the run of record's boxes (otherwise every baseline is re-run);
2. in total over the 10 clips, visible hits and IoU >= 0.25 hits fall by at most 2 each, and false-sighting frames
   rise by at most 5;
3. no clip loses more than 3 visible hits or 2 IoU >= 0.25 hits, or gains more than 5 false-sighting frames.

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.still_lock_benchmark_decision \\
      --summary <run>/ab_summary.json --rerun <run>/baseline/anchor_jan19_cam0/detections_coco_baseline.json \\
      --record <run of record>/combined/anchor_jan19_cam0/detections_coco_combined.json --out-json decision.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

TOTAL_MAX_HIT_LOSS = 2
TOTAL_MAX_FALSE_SIGHTING_GAIN = 5
CLIP_MAX_VISIBLE_LOSS = 3
CLIP_MAX_IOU_LOSS = 2
CLIP_MAX_FALSE_SIGHTING_GAIN = 5
KEYS = ("visible_hits", "iou_0_25_hits", "non_visible_fp_frames")


def same_boxes(rerun: Mapping[str, Any], record: Mapping[str, Any]) -> bool:
    """The two COCO detection files hold the same boxes (frame, box and score)."""

    def boxes(coco: Mapping[str, Any]) -> List[tuple]:
        return sorted(
            (
                a.get("image_id"),
                tuple(round(float(v), 2) for v in a.get("bbox", [])),
                round(float(a.get("score", 0.0)), 4),
            )
            for a in coco.get("annotations", [])
        )

    return boxes(rerun) == boxes(record)


def decide_benchmark(summary: Mapping[str, Any], reproduces: bool) -> Dict[str, Any]:
    """The fixed rule on an ``ab_summary.json`` (``per_clip`` rows with ``baseline`` and ``candidate`` scores)."""
    per_clip: Dict[str, Dict[str, int]] = {}
    failing: Dict[str, List[str]] = {}
    for row in summary["per_clip"]:
        delta = {key: int(row["candidate"][key]) - int(row["baseline"][key]) for key in KEYS}
        per_clip[row["clip"]] = delta
        reasons = []
        if delta["visible_hits"] < -CLIP_MAX_VISIBLE_LOSS:
            reasons.append(f"visible hits {delta['visible_hits']:+d}")
        if delta["iou_0_25_hits"] < -CLIP_MAX_IOU_LOSS:
            reasons.append(f"IoU >= 0.25 hits {delta['iou_0_25_hits']:+d}")
        if delta["non_visible_fp_frames"] > CLIP_MAX_FALSE_SIGHTING_GAIN:
            reasons.append(f"false-sighting frames {delta['non_visible_fp_frames']:+d}")
        if reasons:
            failing[row["clip"]] = reasons
    total = {key: sum(d[key] for d in per_clip.values()) for key in KEYS}
    checks = {
        "1_baseline_reproduces": bool(reproduces),
        "2_totals_within_bounds": (
            total["visible_hits"] >= -TOTAL_MAX_HIT_LOSS
            and total["iou_0_25_hits"] >= -TOTAL_MAX_HIT_LOSS
            and total["non_visible_fp_frames"] <= TOTAL_MAX_FALSE_SIGHTING_GAIN
        ),
        "3_no_clip_worse": not failing,
    }
    return {
        "passes": all(checks.values()),
        "checks": checks,
        "total_delta": total,
        "clips_failing": failing,
        "per_clip_delta": per_clip,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Judge the still-lock benchmark-of-record run by its fixed rule.")
    parser.add_argument("--summary", type=Path, required=True, help="ab_ball_track_v2_paired_benchmark's summary")
    parser.add_argument("--rerun", type=Path, required=True, help="The re-run baseline clip's detections_coco file")
    parser.add_argument("--record", type=Path, required=True, help="The same clip's file in the run of record")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)
    reproduces = same_boxes(json.loads(args.rerun.read_text()), json.loads(args.record.read_text()))
    result = decide_benchmark(json.loads(args.summary.read_text()), reproduces)
    if args.out_json:
        args.out_json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
