#!/usr/bin/env python3
"""Create a human-click repair pack for calibration edge-anchor failures."""

from __future__ import annotations

import json
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
SUMMARY = REPO / "output" / "game4_candidate_promotion_eval" / "promotion_eval_summary.json"
OUT_DIR = REPO / "output" / "game4_edge_anchor_repair"


def main() -> None:
    if not SUMMARY.exists():
        raise FileNotFoundError(f"Missing promotion eval summary: {SUMMARY}")

    summary = json.loads(SUMMARY.read_text())
    left = summary["projection"]["left"]
    right = summary["projection"]["right"]
    l7 = summary["specific_probes"]["left_L7_frame_1222"]

    targets = {
        "source_summary": str(SUMMARY.relative_to(REPO)),
        "objective": "Repair old-pose game4 homography edge extrapolation without disturbing the good central/L7 mapping.",
        "field_dimensions_m": summary["settings"]["field"],
        "known_good_probe": {
            "left_L7_frame_1222_field_xy_m": l7.get("field_xy_m"),
            "note": "Keep this player in W=0..5 band after repair.",
        },
        "failed_edges": [
            {
                "camera": "left",
                "failure": "x_lt_0",
                "count": left["clamp_side_counts"].get("x_lt_0", 0),
                "click_need": "More reliable left/endline x=0 anchors along visible left boundary, especially where players collapse to x=0.",
                "priority": 1,
            },
            {
                "camera": "left",
                "failure": "w_lt_0",
                "count": left["clamp_side_counts"].get("w_lt_0", 0),
                "click_need": "Far touchline W=0 anchors/traces at left, middle, and right visible stripe intersections.",
                "priority": 1,
            },
            {
                "camera": "right",
                "failure": "x_gt_length",
                "count": right["clamp_side_counts"].get("x_gt_length", 0),
                "click_need": "Right/endline x=field_length anchors, including right goal-post/goal-line references where visible.",
                "priority": 1,
            },
            {
                "camera": "left",
                "failure": "x_gt_length",
                "count": left["clamp_side_counts"].get("x_gt_length", 0),
                "click_need": "Right/endline x=field_length confirmation anchors from cam0 if visible.",
                "priority": 2,
            },
            {
                "camera": "right",
                "failure": "w_gt_width",
                "count": right["clamp_side_counts"].get("w_gt_width", 0),
                "click_need": "Near touchline W=field_width anchors/traces near right-camera lower edge.",
                "priority": 2,
            },
        ],
        "required_clicks_next_round": [
            {
                "camera": "left",
                "minimum": [
                    "3+ points/traces on W=0 far touchline",
                    "2+ points on x=0 left/endline boundary",
                    "1+ point near x=field_length if visible",
                    "Keep existing centerline/L7-support anchors.",
                ],
            },
            {
                "camera": "right",
                "minimum": [
                    "3+ points/traces on x=field_length right/endline/goal line",
                    "2+ points/traces on W=field_width near touchline",
                    "Keep existing goal-post anchors.",
                ],
            },
        ],
        "promotion_gate_after_repair": {
            "left_clamp_pct_target": "<= 2.0",
            "right_clamp_pct_target": "<= 2.0",
            "fresh_fusion_p90_agreement_m_target": "<= 1.8",
            "l7_probe": "still inside W=0..5",
            "must_rerun": "reproject detections, rerun fresh global association, render review_combo_overlay.mp4",
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "edge_anchor_repair_targets.json").write_text(json.dumps(targets, indent=2))

    lines = [
        "# Game4 Edge-Anchor Repair Pack",
        "",
        "Purpose: repair edge extrapolation while preserving the improved central mapping.",
        "",
        "## Why This Is Needed",
        f"- Left clamp: {left['clamped_pct']}%",
        f"- Right clamp: {right['clamped_pct']}%",
        f"- L7 good probe: `{l7.get('field_xy_m')}`; keep this in W=0..5.",
        "",
        "## Click Targets",
    ]
    for target in targets["failed_edges"]:
        lines.append(
            f"- P{target['priority']} {target['camera']} `{target['failure']}` "
            f"({target['count']} hits): {target['click_need']}"
        )
    lines.extend(
        [
            "",
            "## Promotion Gate After Re-Solve",
            "- Left/right clamp <= 2.0%.",
            "- Fresh fusion p90 <= 1.8m.",
            "- L7 remains in W=0..5.",
            "- Render the standard review combo: left detections, right detections, minimap below.",
        ]
    )
    (OUT_DIR / "edge_anchor_repair_targets.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_DIR.relative_to(REPO)}")


if __name__ == "__main__":
    main()
