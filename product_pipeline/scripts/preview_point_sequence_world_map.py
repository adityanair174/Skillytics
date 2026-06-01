#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description="Preview world-map for point-sequence template")
    ap.add_argument("--template-json", required=True)
    ap.add_argument("--out-png", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    tpl = json.loads(Path(args.template_json).read_text())
    points = tpl.get("points", [])
    if not points:
        raise RuntimeError("No points in template")

    xs = [float(p["world_x_m"]) for p in points]
    ys = [float(p["world_y_m"]) for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(1e-6, max_x - min_x)
    span_y = max(1e-6, max_y - min_y)

    w, h = 1400, 900
    pad = 90
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (18, 18, 18)

    cv2.rectangle(img, (pad, pad), (w - pad, h - pad), (120, 120, 120), 2)
    cv2.putText(img, "Corrected template world-map preview", (pad, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (235, 235, 235), 2, cv2.LINE_AA)

    colors = {
        "common": (0, 220, 0),
        "left_only": (0, 180, 255),
        "right_only": (255, 0, 255),
    }

    def to_px(xm: float, ym: float):
        x = pad + int(((xm - min_x) / span_x) * (w - 2 * pad))
        y = h - pad - int(((ym - min_y) / span_y) * (h - 2 * pad))
        return x, y

    row_counts = {}
    group_counts = {"common": 0, "left_only": 0, "right_only": 0}

    for p in points:
        pid = p["point_id"]
        grp = p.get("point_group", "common")
        row = p.get("row_name", "unspecified")
        row_counts[row] = row_counts.get(row, 0) + 1
        if grp in group_counts:
            group_counts[grp] += 1
        else:
            group_counts[grp] = group_counts.get(grp, 0) + 1

        x, y = to_px(float(p["world_x_m"]), float(p["world_y_m"]))
        c = colors.get(grp, (200, 200, 200))
        cv2.circle(img, (x, y), 6, c, -1)
        cv2.putText(img, pid, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2, cv2.LINE_AA)

    cv2.imwrite(args.out_png, img)

    lines = [
        "# Corrected point sequence world-map preview",
        "",
        f"Template: `{args.template_json}`",
        f"Preview image: `{args.out_png}`",
        "",
        "## Group counts",
    ]
    for k, v in group_counts.items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Row counts")
    for k, v in sorted(row_counts.items()):
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("Status: DRAFT ONLY - waiting for user coordinate confirmation before clicking again.")
    Path(args.out_md).write_text("\n".join(lines) + "\n")

    print(f"wrote {args.out_png}")
    print(f"wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
