#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

import cv2


def load_clicks(path: Path) -> Dict[Tuple[str, str], Dict[str, object]]:
    out: Dict[Tuple[str, str], Dict[str, object]] = {}
    with path.open() as f:
        rr = csv.DictReader(f)
        for r in rr:
            cam = str(r.get("camera", "")).strip()
            pid = str(r.get("point_id", "")).strip()
            if not cam or not pid:
                continue
            if r.get("status") != "manually_clicked":
                continue
            u = r.get("pixel_u")
            v = r.get("pixel_v")
            if u in (None, "") or v in (None, ""):
                continue
            out[(cam, pid)] = {
                "u": float(u),
                "v": float(v),
                "row_name": str(r.get("row_name", "unspecified")),
                "point_group": str(r.get("point_group", "common")),
            }
    return out


def draw_before_after(base, camera, prior, after, out_path: Path) -> Dict[str, float]:
    img = base.copy()
    deltas: Dict[str, float] = {}
    for (cam, pid), b in prior.items():
        if cam != camera:
            continue
        a = after.get((cam, pid))
        bu, bv = int(round(float(b["u"]))), int(round(float(b["v"])))
        cv2.circle(img, (bu, bv), 5, (255, 180, 0), -1)
        cv2.putText(img, f"prev:{pid}", (bu + 6, bv + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 180, 0), 1, cv2.LINE_AA)
        if a is not None:
            au, av = int(round(float(a["u"]))), int(round(float(a["v"])))
            cv2.circle(img, (au, av), 5, (0, 255, 0), -1)
            cv2.line(img, (bu, bv), (au, av), (0, 0, 255), 2)
            delta = ((au - bu) ** 2 + (av - bv) ** 2) ** 0.5
            deltas[pid] = delta
            cv2.putText(img, f"new:{pid} d={delta:.1f}px", (au + 6, av - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, cv2.LINE_AA)
        else:
            cv2.putText(img, f"new missing:{pid}", (bu + 6, bv - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), img)
    return deltas


def draw_row_connections(base, camera, points, out_path: Path):
    img = base.copy()
    by_row = defaultdict(list)
    for (cam, pid), p in points.items():
        if cam != camera:
            continue
        by_row[str(p.get("row_name", "unspecified"))].append((pid, float(p["u"]), float(p["v"])))

    for row_name, plist in by_row.items():
        plist = sorted(plist, key=lambda x: x[1])
        color = (255, 0, 255)
        for i, (pid, u, v) in enumerate(plist):
            pt = (int(round(u)), int(round(v)))
            cv2.circle(img, pt, 4, color, -1)
            cv2.putText(img, f"{pid}", (pt[0] + 6, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
            if i > 0:
                pu, pv = plist[i - 1][1], plist[i - 1][2]
                cv2.line(img, (int(round(pu)), int(round(pv))), pt, color, 2)
        if plist:
            cv2.putText(img, f"row:{row_name}", (int(round(plist[0][1])) + 5, int(round(plist[0][2])) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    cv2.imwrite(str(out_path), img)


def main() -> int:
    ap = argparse.ArgumentParser(description="QA overlays for targeted re-click micro-pass.")
    ap.add_argument("--prior-csv", required=True)
    ap.add_argument("--reclick-csv", required=True)
    ap.add_argument("--left-image", default="product_pipeline/calibration/cam0_marking_frame.png")
    ap.add_argument("--right-image", default="product_pipeline/calibration/cam1_marking_frame.png")
    ap.add_argument("--out-dir", default="product_pipeline/calibration/generated_lower_anchor_guides/manual_full_cone_review_pack")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prior = load_clicks(Path(args.prior_csv))
    reclick = load_clicks(Path(args.reclick_csv))

    left = cv2.imread(str(Path(args.left_image)))
    right = cv2.imread(str(Path(args.right_image)))
    if left is None or right is None:
        raise RuntimeError("failed to load input images")

    left_overlay = out_dir / "left_targeted_reclick_overlay.png"
    right_overlay = out_dir / "right_targeted_reclick_overlay.png"
    left_row_overlay = out_dir / "left_targeted_reclick_row_connection_overlay.png"
    right_row_overlay = out_dir / "right_targeted_reclick_row_connection_overlay.png"

    left_deltas = draw_before_after(left, "left_camera", prior, reclick, left_overlay)
    right_deltas = draw_before_after(right, "right_camera", prior, reclick, right_overlay)

    draw_row_connections(left, "left_camera", reclick, left_row_overlay)
    draw_row_connections(right, "right_camera", reclick, right_row_overlay)

    # side-by-side comparison
    left_cmp = cv2.imread(str(left_overlay))
    right_cmp = cv2.imread(str(right_overlay))
    if left_cmp is None or right_cmp is None:
        raise RuntimeError("failed to load generated overlays for side-by-side comparison")
    h = max(left_cmp.shape[0], right_cmp.shape[0])
    left_cmp = cv2.resize(left_cmp, (left_cmp.shape[1], h))
    right_cmp = cv2.resize(right_cmp, (right_cmp.shape[1], h))
    comb = cv2.hconcat([left_cmp, right_cmp])
    comp_path = out_dir / "targeted_reclick_before_after_comparison_overlay.png"
    cv2.imwrite(str(comp_path), comb)

    report = {
        "prior_csv": str(Path(args.prior_csv).resolve()),
        "reclick_csv": str(Path(args.reclick_csv).resolve()),
        "left_delta_px": left_deltas,
        "right_delta_px": right_deltas,
        "artifacts": {
            "left_targeted_reclick_overlay": str(left_overlay.resolve()),
            "right_targeted_reclick_overlay": str(right_overlay.resolve()),
            "before_after_comparison_overlay": str(comp_path.resolve()),
            "left_row_connection_overlay": str(left_row_overlay.resolve()),
            "right_row_connection_overlay": str(right_row_overlay.resolve()),
        },
        "notes": [
            "Candidate-only QA for targeted re-click.",
            "No solve/audit/yaml/promotion performed by this script."
        ]
    }

    report_json = out_dir / "manual_click_sequence_targeted_reclick_QA_report.json"
    report_md = out_dir / "manual_click_sequence_targeted_reclick_QA_report.md"
    report_json.write_text(json.dumps(report, indent=2))

    lines = [
        "# Targeted re-click QA report",
        "",
        f"prior_csv: {report['prior_csv']}",
        f"reclick_csv: {report['reclick_csv']}",
        "",
        "## delta summary (px)",
        "left:",
    ]
    for k, v in sorted(left_deltas.items()):
        lines.append(f"- {k}: {v:.2f}")
    lines.append("right:")
    for k, v in sorted(right_deltas.items()):
        lines.append(f"- {k}: {v:.2f}")
    lines.append("")
    lines.append("## artifacts")
    for k, v in report["artifacts"].items():
        lines.append(f"- {k}: {v}")
    report_md.write_text("\n".join(lines))

    print(f"wrote {report_json}")
    print(f"wrote {report_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
