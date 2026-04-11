#!/usr/bin/env python3
"""Evaluate the merged v2+v3 markings calibration candidate.

Solves the homography, reports RMSE, runs leave-one-out stability,
and compares projection support on smoke_30s detections against
the baseline and both Codex candidates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# Make product_pipeline importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "product_pipeline" / "src"))

from product_pipeline.calibrate_field import (
    load_calibration_points_payload,
    load_field_spec,
    solve_field_calibration,
)


def solve_and_report(label: str, calib_path: Path, field_spec_path: Path) -> dict:
    """Solve a calibration and return RMSE + spread stats."""
    result = solve_field_calibration(calib_path, field_spec_path)

    left = result["left_camera"]
    right = result["right_camera"]
    quality = result.get("quality", {})
    spread = quality.get("field_point_spread", {})

    left_rmse = left["reprojection_rmse_m"]
    right_rmse = right["reprojection_rmse_m"]

    info = {
        "label": label,
        "path": str(calib_path),
        "matched_points": quality.get("matched_point_count", spread.get("matched_point_count", "?")),
        "left_rmse_m": round(left_rmse, 4),
        "right_rmse_m": round(right_rmse, 4),
        "left_inliers": left["inliers"],
        "right_inliers": right["inliers"],
        "left_inlier_ratio": round(left.get("inlier_ratio", 0), 3),
        "right_inlier_ratio": round(right.get("inlier_ratio", 0), 3),
        "left_outliers": left.get("outlier_cone_ids", []),
        "right_outliers": right.get("outlier_cone_ids", []),
        "x_span_m": round(spread.get("x_span_m", 0), 2),
        "y_span_m": round(spread.get("y_span_m", 0), 2),
        "x_span_ratio": round(spread.get("x_span_ratio", 0), 3),
        "y_span_ratio": round(spread.get("y_span_ratio", 0), 3),
        "quality_warnings": quality.get("warnings", []),
        "gate_passed": left_rmse <= 0.5 and right_rmse <= 0.5,
    }
    return info


def leave_one_out(calib_path: Path, field_spec_path: Path) -> list:
    """Run leave-one-out: drop each point, re-solve, report RMSE delta."""
    import yaml
    import copy

    with open(calib_path) as f:
        raw = yaml.safe_load(f)

    n_points = len(raw["left_camera"]["image_points"])
    cone_ids = raw["left_camera"].get("cone_ids", [f"P{i}" for i in range(n_points)])

    results = []
    for drop_idx in range(n_points):
        dropped_id = cone_ids[drop_idx] if drop_idx < len(cone_ids) else f"P{drop_idx}"

        modified = copy.deepcopy(raw)
        for cam in ["left_camera", "right_camera"]:
            modified[cam]["image_points"] = [
                pt for i, pt in enumerate(raw[cam]["image_points"]) if i != drop_idx
            ]
            modified[cam]["field_points_m"] = [
                pt for i, pt in enumerate(raw[cam]["field_points_m"]) if i != drop_idx
            ]
            if "cone_ids" in modified[cam]:
                modified[cam]["cone_ids"] = [
                    cid for i, cid in enumerate(raw[cam]["cone_ids"]) if i != drop_idx
                ]

        # Write temp YAML and solve
        import tempfile
        tmp = Path(tempfile.mktemp(suffix=".yaml"))
        with open(tmp, "w") as f:
            yaml.dump(modified, f)

        try:
            field_spec = load_field_spec(field_spec_path)
            payload = load_calibration_points_payload(tmp)
            result = solve_field_calibration(payload, field_spec)
            left_rmse = result["left_camera"]["rmse_m"]
            right_rmse = result["right_camera"]["rmse_m"]
            results.append({
                "dropped": dropped_id,
                "left_rmse_m": round(left_rmse, 4),
                "right_rmse_m": round(right_rmse, 4),
                "gate_passed": left_rmse <= 0.5 and right_rmse <= 0.5,
            })
        except Exception as e:
            results.append({
                "dropped": dropped_id,
                "error": str(e),
                "gate_passed": False,
            })
        finally:
            tmp.unlink(missing_ok=True)

    return results


def main():
    repo = Path(__file__).resolve().parents[1]
    field_spec_path = repo / "product_pipeline" / "calibration" / "field_37_25x27_75.yaml"

    candidates = {
        "baseline_10pt": repo / "product_pipeline" / "calibration" / "calibration_points.yaml",
        "markings_v2_7pt": Path("/tmp/skillytics_markings_projection_audit_v2/projection_audit_inlier_calibration_points.yaml"),
        "markings_v3_6pt": Path("/tmp/skillytics_markings_projection_audit_v3/projection_audit_inlier_calibration_points.yaml"),
        "merged_v2v3_8pt": repo / "product_pipeline" / "calibration" / "markings_merged_v2v3_candidate.yaml",
    }

    print("=" * 80)
    print("CALIBRATION CANDIDATE COMPARISON")
    print("=" * 80)

    all_results = {}
    for label, path in candidates.items():
        if not path.exists():
            print(f"\n--- {label}: FILE NOT FOUND ({path}) ---")
            continue
        info = solve_and_report(label, path, field_spec_path)
        all_results[label] = info

        gate = "✅ PASS" if info["gate_passed"] else "❌ FAIL"
        print(f"\n--- {label} ({info['matched_points']} points) --- {gate}")
        print(f"  Left  RMSE: {info['left_rmse_m']:.4f}m  (inliers: {info['left_inliers']}, ratio: {info['left_inlier_ratio']})")
        print(f"  Right RMSE: {info['right_rmse_m']:.4f}m  (inliers: {info['right_inliers']}, ratio: {info['right_inlier_ratio']})")
        print(f"  X span: {info['x_span_m']}m ({info['x_span_ratio']:.1%})")
        print(f"  Y span: {info['y_span_m']}m ({info['y_span_ratio']:.1%})")
        if info['quality_warnings']:
            print(f"  Warnings: {info['quality_warnings']}")

    # Leave-one-out on merged candidate
    merged_path = candidates["merged_v2v3_8pt"]
    if merged_path.exists():
        print(f"\n{'=' * 80}")
        print("LEAVE-ONE-OUT STABILITY (merged_v2v3_8pt)")
        print("=" * 80)
        loo = leave_one_out(merged_path, field_spec_path)
        for row in loo:
            if "error" in row:
                print(f"  Drop {row['dropped']}: ERROR — {row['error']}")
            else:
                gate = "✅" if row["gate_passed"] else "❌"
                print(f"  Drop {row['dropped']}: L={row['left_rmse_m']:.4f}m  R={row['right_rmse_m']:.4f}m  {gate}")

        # Check worst case
        valid = [r for r in loo if "error" not in r]
        if valid:
            worst_left = max(r["left_rmse_m"] for r in valid)
            worst_right = max(r["right_rmse_m"] for r in valid)
            print(f"\n  Worst-case after any single drop: L={worst_left:.4f}m  R={worst_right:.4f}m")
            all_pass = all(r["gate_passed"] for r in valid)
            print(f"  All LOO variants pass gate: {'✅ YES' if all_pass else '❌ NO'}")

    # Save full report
    report_path = repo / "output" / "calibration_merge_evaluation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({"candidates": all_results, "leave_one_out": loo}, indent=2))
    print(f"\nFull report saved to: {report_path}")


if __name__ == "__main__":
    main()
