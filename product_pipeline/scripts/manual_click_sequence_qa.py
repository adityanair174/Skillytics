#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def band_from_world_y(y: float, max_y: float) -> str:
    if y <= max_y * 0.25:
        return "top"
    if y <= max_y * 0.65:
        return "mid"
    return "lower"


def load_rows(csv_path: Path) -> List[dict]:
    with csv_path.open() as f:
        return list(csv.DictReader(f))


def draw_click_overlay(img_path: Path, points: List[dict], title: str, out_path: Path) -> None:
    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"Cannot read image: {img_path}")
    cv2.putText(img, title, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

    for r in points:
        if r["status"] != "manually_clicked" or r["pixel_u"] in ("", None) or r["pixel_v"] in ("", None):
            continue
        u = int(round(float(r["pixel_u"])))
        v = int(round(float(r["pixel_v"])))
        pid = r["point_id"]
        grp = r["point_group"]
        color = (0, 255, 0) if grp == "common" else ((255, 200, 0) if grp == "left_only" else (255, 0, 255))
        cv2.circle(img, (u, v), 6, color, -1)
        cv2.putText(img, pid, (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def draw_row_connection_overlay(img_path: Path, points: List[dict], title: str, out_path: Path) -> None:
    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"Cannot read image: {img_path}")
    cv2.putText(img, title, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

    by_row: Dict[str, List[Tuple[str, float, float]]] = defaultdict(list)
    for r in points:
        if r["status"] != "manually_clicked" or r["pixel_u"] in ("", None) or r["pixel_v"] in ("", None):
            continue
        row = r.get("row_name", "unspecified")
        by_row[row].append((r["point_id"], float(r["pixel_u"]), float(r["pixel_v"])))

    palette = [(0, 255, 255), (255, 255, 0), (0, 180, 255), (255, 0, 255), (120, 255, 120), (255, 120, 120)]
    for idx, row_name in enumerate(sorted(by_row.keys())):
        pts = sorted(by_row[row_name], key=lambda x: x[1])
        color = palette[idx % len(palette)]
        arr = np.array([[int(round(u)), int(round(v))] for _, u, v in pts], dtype=np.int32)
        if len(arr) >= 2:
            cv2.polylines(img, [arr], False, color, 2, cv2.LINE_AA)
        for pid, u, v in pts:
            p = (int(round(u)), int(round(v)))
            cv2.circle(img, p, 5, color, -1)
            cv2.putText(img, pid, (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
        if pts:
            anchor = (int(round(pts[0][1])), int(round(pts[0][2])) + 20)
            cv2.putText(img, f"row:{row_name}", anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    cv2.imwrite(str(out_path), img)


def draw_field_map(rows: List[dict], out_path: Path) -> None:
    clicked = [r for r in rows if r["status"] == "manually_clicked"]
    canvas = np.zeros((800, 1200, 3), dtype=np.uint8)
    canvas[:] = (20, 20, 20)
    if not clicked:
        cv2.putText(canvas, "No manually_clicked points", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (220, 220, 220), 2, cv2.LINE_AA)
        cv2.imwrite(str(out_path), canvas)
        return

    xs = [float(r["world_x_m"]) for r in clicked]
    ys = [float(r["world_y_m"]) for r in clicked]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(1e-6, max_x - min_x)
    span_y = max(1e-6, max_y - min_y)

    pad = 80
    cv2.rectangle(canvas, (pad, pad), (1200 - pad, 800 - pad), (100, 100, 100), 2)
    cv2.putText(canvas, "World-point field map", (pad, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (240, 240, 240), 2, cv2.LINE_AA)

    def to_px(xm: float, ym: float) -> Tuple[int, int]:
        x = pad + int(((xm - min_x) / span_x) * (1200 - 2 * pad))
        y = 800 - pad - int(((ym - min_y) / span_y) * (800 - 2 * pad))
        return x, y

    for r in clicked:
        x, y = to_px(float(r["world_x_m"]), float(r["world_y_m"]))
        grp = r["point_group"]
        color = (0, 255, 0) if grp == "common" else ((255, 200, 0) if grp == "left_only" else (255, 0, 255))
        cv2.circle(canvas, (x, y), 6, color, -1)
        cv2.putText(canvas, r["point_id"], (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)

    cv2.imwrite(str(out_path), canvas)


def main() -> int:
    ap = argparse.ArgumentParser(description="QA overlays for manual sequence click CSV")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--left-image", required=True)
    ap.add_argument("--right-image", required=True)
    ap.add_argument("--out-dir", default="product_pipeline/calibration/generated_lower_anchor_guides/manual_full_cone_review_pack")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(csv_path)
    left_rows = [r for r in rows if r["camera"] == "left_camera"]
    right_rows = [r for r in rows if r["camera"] == "right_camera"]

    left_overlay = out_dir / "left_clicked_points_with_labels.png"
    right_overlay = out_dir / "right_clicked_points_with_labels.png"
    left_conn = out_dir / "left_row_connection_overlay.png"
    right_conn = out_dir / "right_row_connection_overlay.png"
    world_map = out_dir / "world_points_field_map.png"

    draw_click_overlay(Path(args.left_image), left_rows, "Left camera clicked points", left_overlay)
    draw_click_overlay(Path(args.right_image), right_rows, "Right camera clicked points", right_overlay)
    draw_row_connection_overlay(Path(args.left_image), left_rows, "Left row/connection overlay", left_conn)
    draw_row_connection_overlay(Path(args.right_image), right_rows, "Right row/connection overlay", right_conn)
    draw_field_map(rows, world_map)

    clicked = [r for r in rows if r["status"] == "manually_clicked"]
    max_y = max((float(r["world_y_m"]) for r in clicked), default=1.0)
    coverage = {"top": 0, "mid": 0, "lower": 0}
    by_cam = {
        "left_camera": {"top": 0, "mid": 0, "lower": 0},
        "right_camera": {"top": 0, "mid": 0, "lower": 0},
    }
    skipped = [r for r in rows if r["status"] != "manually_clicked"]

    for r in clicked:
        band = band_from_world_y(float(r["world_y_m"]), max_y)
        coverage[band] += 1
        by_cam[r["camera"]][band] += 1

    report = {
        "input_csv": str(csv_path),
        "clicked_count": len(clicked),
        "skipped_count": len(skipped),
        "coverage_by_band_total": coverage,
        "coverage_by_band_per_camera": by_cam,
        "outputs": {
            "left_overlay": str(left_overlay),
            "right_overlay": str(right_overlay),
            "left_row_connection_overlay": str(left_conn),
            "right_row_connection_overlay": str(right_conn),
            "field_map": str(world_map),
        },
        "notes": ["QA only. Do not calibrate until visual approval."],
    }

    (out_dir / "manual_click_sequence_QA_report.json").write_text(json.dumps(report, indent=2))
    md_lines = [
        "# Manual click sequence QA report",
        "",
        f"Input CSV: `{csv_path}`",
        "",
        f"- clicked_count: {len(clicked)}",
        f"- skipped_count: {len(skipped)}",
        f"- coverage total: top={coverage['top']}, mid={coverage['mid']}, lower={coverage['lower']}",
        f"- left coverage: top={by_cam['left_camera']['top']}, mid={by_cam['left_camera']['mid']}, lower={by_cam['left_camera']['lower']}",
        f"- right coverage: top={by_cam['right_camera']['top']}, mid={by_cam['right_camera']['mid']}, lower={by_cam['right_camera']['lower']}",
        "",
        "## Outputs",
        f"- {left_overlay}",
        f"- {right_overlay}",
        f"- {left_conn}",
        f"- {right_conn}",
        f"- {world_map}",
        "",
        "QA gate: visually approve these overlays before calibration/audit.",
    ]
    (out_dir / "manual_click_sequence_QA_report.md").write_text("\n".join(md_lines) + "\n")

    print(f"wrote {left_overlay}")
    print(f"wrote {right_overlay}")
    print(f"wrote {left_conn}")
    print(f"wrote {right_conn}")
    print(f"wrote {world_map}")
    print(f"wrote {out_dir / 'manual_click_sequence_QA_report.md'}")
    print(f"wrote {out_dir / 'manual_click_sequence_QA_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
