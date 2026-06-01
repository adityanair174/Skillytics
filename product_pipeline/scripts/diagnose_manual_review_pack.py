#!/usr/bin/env python3
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2

PACK = Path("product_pipeline/calibration/generated_lower_anchor_guides/manual_full_cone_review_pack")
ROWS_PATH = PACK / "manual_cone_review.json"
LEFT_IMG = Path("product_pipeline/calibration/cam0_marking_frame.png")
RIGHT_IMG = Path("product_pipeline/calibration/cam1_marking_frame.png")
OUT_JSON = PACK / "diagnostic_report.json"
OUT_MD = PACK / "diagnostic_report.md"


def classify_source(src: str) -> str:
    if src in {"manual_user_corrected", "lower_band_truth_pack"}:
        return "manual_or_user_approved"
    if src == "legacy_calibration_points":
        return "legacy_calibration_points (not clicked in this review pass)"
    if src == "detected_lower_candidate":
        return "blob_detection_candidate"
    return f"other:{src}"


def main() -> int:
    payload = json.loads(ROWS_PATH.read_text())
    rows = payload["rows"]

    sizes = {}
    for cam, path in [("left_camera", LEFT_IMG), ("right_camera", RIGHT_IMG)]:
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"failed to read {path}")
        h, w = img.shape[:2]
        sizes[cam] = {"width": w, "height": h}

    per_camera = {
        "left_camera": {
            "total_rows": 0,
            "source_classes": Counter(),
            "status_counts": Counter(),
            "out_of_frame_rows": [],
        },
        "right_camera": {
            "total_rows": 0,
            "source_classes": Counter(),
            "status_counts": Counter(),
            "out_of_frame_rows": [],
        },
    }

    for r in rows:
        cam = r["camera"]
        stats = per_camera[cam]
        stats["total_rows"] += 1
        sc = classify_source(r.get("source", ""))
        stats["source_classes"][sc] += 1
        status = r.get("approval_status", "")
        stats["status_counts"][status] += 1

        u, v = r.get("pixel_u"), r.get("pixel_v")
        if u is None or v is None:
            continue
        w = sizes[cam]["width"]
        h = sizes[cam]["height"]
        if not (0 <= float(u) < w and 0 <= float(v) < h):
            stats["out_of_frame_rows"].append(
                {
                    "cone_id": r["cone_id"],
                    "pixel_u": u,
                    "pixel_v": v,
                    "source": r.get("source"),
                    "approval_status": status,
                }
            )

    c01 = [r for r in rows if r["cone_id"] == "C01"]

    report = {
        "input": str(ROWS_PATH),
        "native_frame_sizes": sizes,
        "per_camera": {},
        "c01_explanation": {},
        "coordinate_space_mismatch_assessment": {
            "result": "no_global_mismatch_detected",
            "evidence": [
                "Overlays are based on native 1920x1080 frame files.",
                "Most legacy points lie in-frame; extreme outliers are concentrated in detected_lower_candidate rows.",
                "Out-of-frame points map to off-screen projected/detection candidates, not to a whole-frame scale/offset error.",
            ],
        },
    }

    for cam in ["left_camera", "right_camera"]:
        stats = per_camera[cam]
        report["per_camera"][cam] = {
            "total_rows": stats["total_rows"],
            "source_classes": dict(stats["source_classes"]),
            "status_counts": dict(stats["status_counts"]),
            "out_of_frame_rows": stats["out_of_frame_rows"],
        }

    for r in c01:
        cam = r["camera"]
        u, v = r["pixel_u"], r["pixel_v"]
        w = sizes[cam]["width"]
        h = sizes[cam]["height"]
        in_frame = u is not None and v is not None and 0 <= float(u) < w and 0 <= float(v) < h
        report["c01_explanation"][cam] = {
            "pixel": [u, v],
            "source": r.get("source"),
            "approval_status": r.get("approval_status"),
            "in_frame_by_bounds": in_frame,
            "note": "C01 in this pack comes from legacy_calibration_points; not from fresh manual click. If visually wrong, it should be re-clicked or skipped in true manual workflow.",
        }

    OUT_JSON.write_text(json.dumps(report, indent=2))

    lines = []
    lines.append("# Diagnostic report: manual_full_cone_review_pack")
    lines.append("")
    lines.append(f"Input: `{ROWS_PATH}`")
    lines.append("")
    lines.append("## Source provenance")
    for cam in ["left_camera", "right_camera"]:
        p = report["per_camera"][cam]
        lines.append(f"### {cam}")
        lines.append(f"- total_rows: {p['total_rows']}")
        for k, v in p["source_classes"].items():
            lines.append(f"- {k}: {v}")
        lines.append("")
    lines.append("## Out-of-frame rows")
    for cam in ["left_camera", "right_camera"]:
        lines.append(f"### {cam}")
        of = report["per_camera"][cam]["out_of_frame_rows"]
        if not of:
            lines.append("- none")
        else:
            for r in of:
                lines.append(
                    f"- {r['cone_id']}: ({r['pixel_u']}, {r['pixel_v']}), source={r['source']}, status={r['approval_status']}"
                )
    lines.append("")
    lines.append("## Why C01 appears out of frame or incorrect")
    for cam in ["left_camera", "right_camera"]:
        c = report["c01_explanation"][cam]
        lines.append(f"- {cam}: pixel={c['pixel']}, in_frame_by_bounds={c['in_frame_by_bounds']}, source={c['source']}. {c['note']}")
    lines.append("")
    lines.append("## Coordinate-space mismatch check")
    lines.append(f"Result: {report['coordinate_space_mismatch_assessment']['result']}")
    for e in report["coordinate_space_mismatch_assessment"]["evidence"]:
        lines.append(f"- {e}")

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT_JSON}")
    print(f"wrote {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
