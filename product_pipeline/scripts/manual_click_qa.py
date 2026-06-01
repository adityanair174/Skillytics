#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import yaml

CSV_PATH = Path("product_pipeline/calibration/generated_lower_anchor_guides/manual_full_cone_review_pack/manual_click_truth_review.csv")
LEFT_IMG = Path("product_pipeline/calibration/cam0_marking_frame.png")
RIGHT_IMG = Path("product_pipeline/calibration/cam1_marking_frame.png")
TRUTH_PATH = Path("product_pipeline/calibration/lower_band_truth_pack_filled.yaml")
OUT_DIR = Path("product_pipeline/calibration/generated_lower_anchor_guides/manual_full_cone_review_pack")

ROW_GROUPS = {
    "far_row": ["C01", "C02", "C03", "C04", "C05"],
    "mid_row": ["C06", "C07", "C08", "C09"],
    "lower_row": ["C10", "C11", "C12", "C13", "C14"],
}
CROSS_POINTS = ["C15", "C16"]


def load_rows() -> Dict[str, Dict[str, dict]]:
    by_cam: Dict[str, Dict[str, dict]] = {"left_camera": {}, "right_camera": {}}
    with CSV_PATH.open() as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r.get("status") != "manually_clicked":
                continue
            cam = r["camera"]
            by_cam[cam][r["cone_id"]] = {
                "u": float(r["pixel_u"]),
                "v": float(r["pixel_v"]),
                "source": r.get("source", ""),
            }
    return by_cam


def load_truth() -> Dict[str, Dict[str, Tuple[float, float]]]:
    data = yaml.safe_load(TRUTH_PATH.read_text())
    out: Dict[str, Dict[str, Tuple[float, float]]] = {"left_camera": {}, "right_camera": {}}
    for m in data.get("markers", []):
        cid = m["marker_id"]
        l = m.get("left_uv")
        r = m.get("right_uv")
        if l is not None:
            out["left_camera"][cid] = (float(l[0]), float(l[1]))
        if r is not None:
            out["right_camera"][cid] = (float(r[0]), float(r[1]))
    return out


def row_consistency(points: Dict[str, dict], cone_ids: List[str]) -> dict:
    missing = [c for c in cone_ids if c not in points]
    present = [c for c in cone_ids if c in points]
    if len(present) < 2:
        return {
            "plausible": False,
            "reason": "insufficient_points",
            "missing": missing,
            "inversions": [],
            "u_sequence": [],
            "v_span": None,
            "spearman_like": None,
        }

    us = [points[c]["u"] for c in present]
    vs = [points[c]["v"] for c in present]
    inversions = []
    for i in range(len(present) - 1):
        if us[i + 1] <= us[i]:
            inversions.append({"left": present[i], "right": present[i + 1], "u_left": us[i], "u_right": us[i + 1]})

    # Simple order score: Pearson between index and sorted-by-cone U ordering
    idx = np.arange(len(us), dtype=float)
    corr = float(np.corrcoef(idx, np.array(us, dtype=float))[0, 1]) if len(us) >= 2 else 0.0
    v_span = float(max(vs) - min(vs))

    plausible = len(inversions) == 0 and corr > 0.6
    return {
        "plausible": plausible,
        "missing": missing,
        "inversions": inversions,
        "u_sequence": [{"cone_id": c, "u": points[c]["u"], "v": points[c]["v"]} for c in present],
        "v_span": v_span,
        "spearman_like": corr,
    }


def draw_overlay(base_img: np.ndarray, points: Dict[str, dict], suspicious: set, title: str) -> np.ndarray:
    img = base_img.copy()
    colors = {
        "normal": (0, 255, 0),
        "suspicious": (0, 0, 255),
        "line": (255, 255, 0),
        "cross": (255, 0, 255),
    }

    cv2.putText(img, title, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

    for _, cids in ROW_GROUPS.items():
        chain = []
        for cid in cids:
            if cid in points:
                chain.append((int(round(points[cid]["u"])), int(round(points[cid]["v"]))))
        if len(chain) >= 2:
            cv2.polylines(img, [np.array(chain, dtype=np.int32)], False, colors["line"], 2, cv2.LINE_AA)

    for cid in CROSS_POINTS:
        if cid in points:
            p = (int(round(points[cid]["u"])), int(round(points[cid]["v"])))
            cv2.drawMarker(img, p, colors["cross"], cv2.MARKER_TILTED_CROSS, 24, 2)

    for cid, p in points.items():
        xy = (int(round(p["u"])), int(round(p["v"])))
        c = colors["suspicious"] if cid in suspicious else colors["normal"]
        cv2.circle(img, xy, 6, c, -1)
        cv2.putText(img, cid, (xy[0] + 8, xy[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2, cv2.LINE_AA)

    return img


def draw_grid_lines(base_img: np.ndarray, points: Dict[str, dict], title: str) -> np.ndarray:
    img = base_img.copy()
    cv2.putText(img, title, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    palette = {
        "far_row": (0, 255, 255),
        "mid_row": (255, 255, 0),
        "lower_row": (255, 128, 0),
    }
    for row_name, cids in ROW_GROUPS.items():
        chain = []
        for cid in cids:
            if cid in points:
                chain.append((int(round(points[cid]["u"])), int(round(points[cid]["v"]))))
        if len(chain) >= 2:
            cv2.polylines(img, [np.array(chain, dtype=np.int32)], False, palette[row_name], 3, cv2.LINE_AA)
        for cid in cids:
            if cid in points:
                p = (int(round(points[cid]["u"])), int(round(points[cid]["v"])))
                cv2.circle(img, p, 5, palette[row_name], -1)
                cv2.putText(img, cid, (p[0] + 6, p[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, palette[row_name], 2, cv2.LINE_AA)

    for cid in CROSS_POINTS:
        if cid in points:
            p = (int(round(points[cid]["u"])), int(round(points[cid]["v"])))
            cv2.drawMarker(img, p, (255, 0, 255), cv2.MARKER_CROSS, 26, 2)
            cv2.putText(img, cid, (p[0] + 6, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv2.LINE_AA)

    return img


def conflicts_with_truth(points: Dict[str, dict], truth_points: Dict[str, Tuple[float, float]], threshold: float = 120.0) -> List[dict]:
    out = []
    for cid, (tu, tv) in truth_points.items():
        if cid not in points:
            continue
        du = points[cid]["u"] - tu
        dv = points[cid]["v"] - tv
        d = float((du * du + dv * dv) ** 0.5)
        if d >= threshold:
            out.append({"cone_id": cid, "clicked_uv": [points[cid]["u"], points[cid]["v"]], "approved_uv": [tu, tv], "distance_px": d})
    return sorted(out, key=lambda x: -x["distance_px"])


def suspected_swaps(points: Dict[str, dict], lower_ids: List[str]) -> List[dict]:
    suspects = []
    for i in range(len(lower_ids) - 1):
        a, b = lower_ids[i], lower_ids[i + 1]
        if a in points and b in points and points[b]["u"] < points[a]["u"]:
            suspects.append({"type": "adjacent_order_inversion", "pair": [a, b], "u_values": [points[a]["u"], points[b]["u"]]})
    return suspects


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_cam = load_rows()
    truth = load_truth()

    images = {
        "left_camera": cv2.imread(str(LEFT_IMG)),
        "right_camera": cv2.imread(str(RIGHT_IMG)),
    }
    if images["left_camera"] is None or images["right_camera"] is None:
        raise RuntimeError("Could not load one or more native frames")

    report = {"input_csv": str(CSV_PATH), "cameras": {}, "notes": ["QA only: no calibration solve, no runtime changes, no promotion."]}

    for cam in ["left_camera", "right_camera"]:
        pts = by_cam[cam]
        img = images[cam]
        if img is None:
            raise RuntimeError(f"missing image for {cam}")
        far_eval = row_consistency(pts, ROW_GROUPS["far_row"])
        mid_eval = row_consistency(pts, ROW_GROUPS["mid_row"])
        low_eval = row_consistency(pts, ROW_GROUPS["lower_row"])
        lower_order_consistent = len(low_eval.get("inversions", [])) == 0

        conflicts = conflicts_with_truth(pts, truth.get(cam, {}), threshold=120.0)
        swaps = suspected_swaps(pts, ROW_GROUPS["lower_row"])

        suspicious = set()
        for inv in far_eval.get("inversions", []) + mid_eval.get("inversions", []) + low_eval.get("inversions", []):
            suspicious.add(inv["left"])
            suspicious.add(inv["right"])
        for s in swaps:
            suspicious.update(s["pair"])
        for c in conflicts:
            suspicious.add(c["cone_id"])

        overlay = draw_overlay(img, pts, suspicious, f"{cam}: manual click QA")
        grid = draw_grid_lines(img, pts, f"{cam}: row/grid lines")

        if cam == "left_camera":
            cv2.imwrite(str(OUT_DIR / "left_manual_click_QA_overlay.png"), overlay)
            cv2.imwrite(str(OUT_DIR / "left_manual_click_grid_lines.png"), grid)
        else:
            cv2.imwrite(str(OUT_DIR / "right_manual_click_QA_overlay.png"), overlay)
            cv2.imwrite(str(OUT_DIR / "right_manual_click_grid_lines.png"), grid)

        report["cameras"][cam] = {
            "manually_clicked_count": len(pts),
            "row_checks": {
                "C01_C05_far_row": far_eval,
                "C06_C09_middle_row": mid_eval,
                "C10_C14_lower_row": low_eval,
                "lower_row_left_to_right_consistent": lower_order_consistent,
            },
            "conflicts_with_earlier_approved_lower_band": conflicts,
            "suspected_swapped_or_misassigned_ids": swaps,
            "suspicious_ids": sorted(suspicious),
        }

    json_path = OUT_DIR / "manual_click_QA_report.json"
    md_path = OUT_DIR / "manual_click_QA_report.md"
    json_path.write_text(json.dumps(report, indent=2))

    lines = []
    lines.append("# Manual click QA report")
    lines.append("")
    lines.append(f"Input CSV: `{CSV_PATH}`")
    lines.append("")
    for cam in ["left_camera", "right_camera"]:
        c = report["cameras"][cam]
        lines.append(f"## {cam}")
        lines.append(f"- manually_clicked_count: {c['manually_clicked_count']}")
        fr = c["row_checks"]["C01_C05_far_row"]
        mr = c["row_checks"]["C06_C09_middle_row"]
        lr = c["row_checks"]["C10_C14_lower_row"]
        lines.append(f"- C01-C05 plausible far row: {fr['plausible']} (corr={fr['spearman_like']}, inversions={len(fr['inversions'])})")
        lines.append(f"- C06-C09 plausible middle row: {mr['plausible']} (corr={mr['spearman_like']}, inversions={len(mr['inversions'])})")
        lines.append(f"- C10-C14 plausible lower row: {lr['plausible']} (corr={lr['spearman_like']}, inversions={len(lr['inversions'])})")
        lines.append(f"- lower-row left->right consistent: {c['row_checks']['lower_row_left_to_right_consistent']}")
        lines.append(f"- conflicts with approved lower-band (>=120px): {len(c['conflicts_with_earlier_approved_lower_band'])}")
        for item in c["conflicts_with_earlier_approved_lower_band"]:
            lines.append(f"  - {item['cone_id']}: clicked={item['clicked_uv']} vs approved={item['approved_uv']} d={item['distance_px']:.1f}px")
        lines.append(f"- suspected swapped/misassigned IDs: {len(c['suspected_swapped_or_misassigned_ids'])}")
        for s in c["suspected_swapped_or_misassigned_ids"]:
            lines.append(f"  - {s['pair'][0]} <-> {s['pair'][1]} inversion, u={s['u_values']}")
        lines.append(f"- suspicious IDs: {', '.join(c['suspicious_ids']) if c['suspicious_ids'] else 'none'}")
        lines.append("")

    md_path.write_text("\n".join(lines) + "\n")

    print(f"wrote {OUT_DIR / 'left_manual_click_QA_overlay.png'}")
    print(f"wrote {OUT_DIR / 'right_manual_click_QA_overlay.png'}")
    print(f"wrote {OUT_DIR / 'left_manual_click_grid_lines.png'}")
    print(f"wrote {OUT_DIR / 'right_manual_click_grid_lines.png'}")
    print(f"wrote {md_path}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
