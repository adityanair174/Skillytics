#!/usr/bin/env python3
"""Audit ball field-of-play trust and stereo-pose feasibility on saved tracks."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from product_pipeline.ball_tracking import (
    annotate_ball_projection_metadata,
    fuse_ball_timelines,
    gate_ball_ground_projections,
)
from product_pipeline.calibrate_field import (
    load_calibration_points_payload,
    load_field_spec,
    solve_field_calibration,
)
from product_pipeline.metric_projection import ImagePointTransform, build_projection_support_reference


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _state(frame: dict[str, Any], tolerance_m: float) -> str:
    if frame.get("projection_quality") == "unsupported":
        return "unsupported"
    distance = float(frame.get("projection_clamp_distance_m", 0.0) or 0.0)
    if distance <= 1e-6:
        return "trusted_ground_candidate"
    if distance <= tolerance_m:
        return "boundary_uncertain"
    return "outside_rejected"


def _summarize(frames: list[dict[str, Any]], tolerance_m: float) -> dict[str, Any]:
    detected = [f for f in frames if f.get("ball_detected")]
    counts = Counter(_state(f, tolerance_m) for f in detected)
    trusted = counts["trusted_ground_candidate"]
    return {
        "tolerance_m": tolerance_m,
        "detected": len(detected),
        "state_counts": dict(sorted(counts.items())),
        "trusted_ground_coverage_pct": round(100.0 * trusted / max(len(detected), 1), 3),
        "clamped_suppressed": sum(
            count for state, count in counts.items() if state != "trusted_ground_candidate"
        ),
    }


def _timeline_summary(timeline: list[dict[str, Any]], fps: float = 30.0) -> dict[str, Any]:
    detected = [frame for frame in timeline if frame.get("ball_detected")]
    adjacent_steps: list[float] = []
    for previous, current in zip(timeline, timeline[1:]):
        if previous.get("ball_detected") and current.get("ball_detected"):
            adjacent_steps.append(
                float(
                    np.linalg.norm(
                        np.asarray(current["ball_xy_m"], dtype=float)
                        - np.asarray(previous["ball_xy_m"], dtype=float)
                    )
                )
            )
    windows = {"49.87_to_51.57s": (49.87, 51.57), "88.87_to_89.97s": (88.87, 89.97)}
    return {
        "detected_frames": len(detected),
        "coverage_pct": round(100.0 * len(detected) / max(len(timeline), 1), 3),
        "adjacent_steps_gt_1m": sum(step > 1.0 for step in adjacent_steps),
        "adjacent_steps_gt_3m": sum(step > 3.0 for step in adjacent_steps),
        "max_adjacent_step_m": max(adjacent_steps, default=0.0),
        "hotspot_detected_frames": {
            name: sum(
                frame.get("ball_detected", False)
                for frame in timeline[int(start * fps) : min(int(end * fps) + 1, len(timeline))]
            )
            for name, (start, end) in windows.items()
        },
    }


def _pose_from_plane_homography(h_field_to_image: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    normalized = np.linalg.inv(k) @ h_field_to_image
    scale = 2.0 / (np.linalg.norm(normalized[:, 0]) + np.linalg.norm(normalized[:, 1]))
    r1 = scale * normalized[:, 0]
    r2 = scale * normalized[:, 1]
    t = scale * normalized[:, 2]
    r3 = np.cross(r1, r2)
    raw_r = np.column_stack([r1, r2, r3])
    u, _, vt = np.linalg.svd(raw_r)
    r = u @ vt
    if np.linalg.det(r) < 0:
        r = -r
        t = -t
    return r, t


def _project_plane(points: np.ndarray, k: np.ndarray, r: np.ndarray, t: np.ndarray) -> np.ndarray:
    xyz = np.column_stack([points, np.zeros(len(points))])
    camera = (r @ xyz.T + t.reshape(3, 1)).T
    pixels = (k @ camera.T).T
    return pixels[:, :2] / pixels[:, 2:3]


def _stereo_pose_audit(
    calibration: dict[str, Any], calibration_payload: dict[str, Any], intrinsics: dict[str, Any]
) -> dict[str, Any]:
    cameras: dict[str, Any] = {}
    centers: dict[str, np.ndarray] = {}
    for camera_key in ("left_camera", "right_camera"):
        h_img_to_field = np.asarray(
            calibration[camera_key]["homography_img_to_field"], dtype=np.float64
        )
        h_field_to_image = np.linalg.inv(h_img_to_field)
        k = np.asarray(intrinsics["cameras"][camera_key]["newK_P"], dtype=np.float64)
        field_points = np.asarray(calibration_payload[camera_key]["field_points_m"], dtype=np.float64)
        image_points = np.asarray(calibration_payload[camera_key]["image_points"], dtype=np.float64)

        direct = cv2.perspectiveTransform(
            field_points.astype(np.float32).reshape(-1, 1, 2), h_field_to_image.astype(np.float32)
        ).reshape(-1, 2)
        direct_rmse = float(np.sqrt(np.mean(np.sum((direct - image_points) ** 2, axis=1))))
        r, t = _pose_from_plane_homography(h_field_to_image, k)
        physical = _project_plane(field_points, k, r, t)
        physical_rmse = float(np.sqrt(np.mean(np.sum((physical - image_points) ** 2, axis=1))))
        center = -r.T @ t
        centers[camera_key] = center
        cameras[camera_key] = {
            "direct_homography_rmse_px": direct_rmse,
            "physical_pose_rmse_px": physical_rmse,
            "camera_center_field_xyz_m": center.tolist(),
            "pose_gate_pass": physical_rmse <= 3.0,
        }
    baseline = float(np.linalg.norm(centers["left_camera"] - centers["right_camera"]))
    passed = all(v["pose_gate_pass"] for v in cameras.values())
    return {
        "status": "PASS" if passed else "FAIL",
        "gate": "physical_pose_rmse_px <= 3.0 for both cameras",
        "baseline_m_diagnostic_only": baseline,
        "cameras": cameras,
        "decision": (
            "Stereo triangulation may proceed to correspondence validation."
            if passed
            else "Do not triangulate: the field homographies are not compatible with the camera matrices."
        ),
    }


def _draw_dashboard(
    out_path: Path,
    frames_by_camera: dict[str, list[dict[str, Any]]],
    field_length: float,
    field_width: float,
    pose: dict[str, Any],
) -> None:
    canvas = np.full((900, 1500, 3), (25, 28, 32), dtype=np.uint8)
    x0, y0, w, h = 70, 100, 1050, 720
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (55, 115, 70), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (230, 230, 230), 2)
    colors = {"trusted_ground_candidate": (90, 220, 90), "boundary_uncertain": (0, 190, 255), "outside_rejected": (60, 60, 240), "unsupported": (210, 100, 210)}
    for frames in frames_by_camera.values():
        for frame in frames:
            if not frame.get("ball_detected"):
                continue
            raw = frame.get("ball_xy_m_unclamped")
            if not raw:
                continue
            state = _state(frame, 0.5)
            px = int(x0 + np.clip(float(raw[0]) / field_length, -0.05, 1.05) * w)
            py = int(y0 + np.clip(float(raw[1]) / field_width, -0.05, 1.05) * h)
            cv2.circle(canvas, (px, py), 2, colors[state], -1)
    cv2.putText(canvas, "Ball ground-projection trust audit (0.5 m boundary band)", (55, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2)
    cv2.putText(canvas, f"Stereo pose gate: {pose['status']}", (1160, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 220, 80) if pose["status"] == "PASS" else (60, 60, 240), 2)
    yy = 215
    for camera_key, metrics in pose["cameras"].items():
        label = camera_key.replace("_camera", "")
        for text in (
            f"{label}: H RMSE {metrics['direct_homography_rmse_px']:.3f}px",
            f"{label}: pose RMSE {metrics['physical_pose_rmse_px']:.1f}px",
        ):
            cv2.putText(canvas, text, (1160, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (225, 225, 225), 1)
            yy += 35
    yy += 25
    for state, color in colors.items():
        cv2.circle(canvas, (1180, yy - 5), 7, color, -1)
        cv2.putText(canvas, state, (1200, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (225, 225, 225), 1)
        yy += 35
    cv2.imwrite(str(out_path), canvas)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--calibration-points", type=Path, required=True)
    parser.add_argument("--field-spec", type=Path, required=True)
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    calibration_payload = load_calibration_points_payload(args.calibration_points)
    field_spec = load_field_spec(args.field_spec)
    calibration = solve_field_calibration(args.calibration_points, args.field_spec)
    support = build_projection_support_reference(
        calibration_payload,
        undistort_mode="fisheye",
        image_point_transforms_by_camera={
            "left_camera": ImagePointTransform(mode="fisheye"),
            "right_camera": ImagePointTransform(mode="fisheye"),
        },
    )
    frames_by_camera: dict[str, list[dict[str, Any]]] = {}
    for short, camera_key in (("left", "left_camera"), ("right", "right_camera")):
        tracks = _load_json(args.run_dir / f"ball_tracks_{short}.json")
        annotate_ball_projection_metadata(
            tracks,
            np.asarray(calibration[camera_key]["homography_img_to_field"], dtype=np.float64),
            field_spec,
            support.get(camera_key),
        )
        frames_by_camera[short] = tracks["frames"]
        (args.out_dir / f"ball_tracks_{short}_enriched.json").write_text(
            json.dumps(tracks, indent=2), encoding="utf-8"
        )

    thresholds = [0.0, 0.25, 0.5, 0.75, 1.0]
    boundary = {
        camera: [_summarize(frames, threshold) for threshold in thresholds]
        for camera, frames in frames_by_camera.items()
    }
    combined = [frame for frames in frames_by_camera.values() for frame in frames]
    boundary["combined"] = [_summarize(combined, threshold) for threshold in thresholds]
    baseline_timeline = fuse_ball_timelines(
        {"frames": frames_by_camera["left"]},
        {"frames": frames_by_camera["right"]},
        alignment_left_start=0,
        alignment_right_start=0,
        aligned_frames=min(len(frames_by_camera["left"]), len(frames_by_camera["right"])),
        field_spec=field_spec,
    )
    gated_timeline = fuse_ball_timelines(
        gate_ball_ground_projections({"frames": frames_by_camera["left"]}),
        gate_ball_ground_projections({"frames": frames_by_camera["right"]}),
        alignment_left_start=0,
        alignment_right_start=0,
        aligned_frames=min(len(frames_by_camera["left"]), len(frames_by_camera["right"])),
        field_spec=field_spec,
    )
    fusion_ab = {
        "baseline": _timeline_summary(baseline_timeline),
        "strict_ground_gate": _timeline_summary(gated_timeline),
    }
    (args.out_dir / "ball_timeline_strict_ground_gate.json").write_text(
        json.dumps(gated_timeline, indent=2), encoding="utf-8"
    )
    pose = _stereo_pose_audit(calibration, calibration_payload, _load_json(args.intrinsics))
    report = {
        "inputs": {key: str(value) for key, value in vars(args).items()},
        "field_of_play_gate": boundary,
        "fused_timeline_ab": fusion_ab,
        "stereo_pose_feasibility": pose,
        "promotion": {
            "boundary_metadata": "PASS",
            "stereo_triangulation": pose["status"],
            "recommended_ground_policy": "Render exact ground position only for unclamped exact/degraded observations; fade or break trails for all other states.",
        },
    }
    (args.out_dir / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _draw_dashboard(
        args.out_dir / "audit_dashboard.png",
        frames_by_camera,
        field_spec.length_m,
        field_spec.width_m,
        pose,
    )
    lines = [
        "# Ball ground projection and stereo audit",
        "",
        f"- Stereo pose gate: **{pose['status']}** — {pose['decision']}",
        f"- Diagnostic baseline: {pose['baseline_m_diagnostic_only']:.3f} m",
        "- Exact ground policy: only unclamped observations with exact/degraded calibration support.",
        "",
        "## Boundary sweep",
        "",
    ]
    for item in boundary["combined"]:
        lines.append(
            f"- {item['tolerance_m']:.2f} m: {item['state_counts']} "
            f"(trusted coverage {item['trusted_ground_coverage_pct']:.2f}%)"
        )
    lines += ["", "## Stereo pose compatibility", ""]
    for camera, metrics in pose["cameras"].items():
        lines.append(
            f"- {camera}: direct H {metrics['direct_homography_rmse_px']:.3f} px; "
            f"physical pose {metrics['physical_pose_rmse_px']:.3f} px."
        )
    lines += ["", "## Fused timeline A/B", ""]
    for name, metrics in fusion_ab.items():
        lines.append(f"- {name}: {metrics}")
    (args.out_dir / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report["promotion"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
