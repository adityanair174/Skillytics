from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from .calibrate_field import load_calibration_points_payload, load_field_spec, solve_field_calibration
from .calibration_builder import load_cone_layout
from .calibration_guidance import validate_candidate_calibration_points
from .detect_track import VideoDetectorTracker
from .io_models import FieldSpec, now_utc_iso
from .metric_projection import clamp_to_field, project_point_to_field


def _default_cone_layout_path(calibration_points: Path) -> Path:
    candidate = calibration_points.parent / "cone_layout.template.yaml"
    if candidate.exists():
        return candidate
    return Path(__file__).resolve().parents[2] / "calibration" / "cone_layout.template.yaml"


def _default_guidance_path(calibration_points: Path) -> Path:
    return calibration_points.parent / "calibration_guidance.json"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def _parse_point_rows(calibration_payload: Dict[str, Any], camera_key: str) -> List[Dict[str, Any]]:
    camera_payload = calibration_payload.get(camera_key) or {}
    image_points = list(camera_payload.get("image_points") or [])
    field_points = list(camera_payload.get("field_points_m") or [])
    cone_ids = list(camera_payload.get("cone_ids") or [])
    rows: List[Dict[str, Any]] = []
    for idx, (image_xy, field_xy) in enumerate(zip(image_points, field_points)):
        cone_id = str(cone_ids[idx]) if idx < len(cone_ids) else f"P{idx + 1:02d}"
        rows.append(
            {
                "cone_id": cone_id,
                "image_xy": [float(image_xy[0]), float(image_xy[1])],
                "field_xy_m": [float(field_xy[0]), float(field_xy[1])],
            }
        )
    return rows


def _project_field_xy_to_image(field_xy_m: List[float], homography_img_to_field: np.ndarray) -> List[float] | None:
    try:
        inv_h = np.linalg.inv(homography_img_to_field)
    except np.linalg.LinAlgError:
        return None
    field_np = np.asarray(field_xy_m, dtype=np.float32).reshape(1, 1, 2)
    projected = cv2.perspectiveTransform(field_np, inv_h).reshape(-1)
    if projected.size != 2:
        return None
    u = float(projected[0])
    v = float(projected[1])
    if not np.isfinite(u) or not np.isfinite(v):
        return None
    return [u, v]


def _load_frame(video_path: Path, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok or frame_bgr is None:
        raise RuntimeError(f"Failed to read frame {frame_index} from {video_path}")
    return frame_bgr


def _load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Failed to load image: {path}")
    return image


def _resolve_images(args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if args.left_image and args.right_image:
        left = _load_image(args.left_image)
        right = _load_image(args.right_image)
        return (
            left,
            right,
            {
                "source": "images",
                "left_image": str(args.left_image),
                "right_image": str(args.right_image),
            },
        )
    if args.left_video and args.right_video:
        left = _load_frame(args.left_video, int(args.frame_index))
        right = _load_frame(args.right_video, int(args.frame_index))
        return (
            left,
            right,
            {
                "source": "videos",
                "left_video": str(args.left_video),
                "right_video": str(args.right_video),
                "frame_index": int(args.frame_index),
            },
        )
    raise ValueError("Provide either both --left-image/--right-image or both --left-video/--right-video")


def _extract_layout_predictions(
    cone_layout_path: Path | None,
    homography_img_to_field: np.ndarray,
) -> List[Dict[str, Any]]:
    if cone_layout_path is None or not cone_layout_path.exists():
        return []
    layout = load_cone_layout(cone_layout_path)
    rows: List[Dict[str, Any]] = []
    for cone_id in layout["cone_order"]:
        field_xy = layout["cone_to_xy"][cone_id]
        predicted = _project_field_xy_to_image(field_xy, homography_img_to_field)
        rows.append(
            {
                "cone_id": cone_id,
                "field_xy_m": [float(field_xy[0]), float(field_xy[1])],
                "predicted_uv": predicted,
            }
        )
    return rows


def _draw_reprojection_overlay(
    image_bgr: np.ndarray,
    matched_rows: List[Dict[str, Any]],
    layout_rows: List[Dict[str, Any]],
    homography_img_to_field: np.ndarray,
    probes: List[Dict[str, Any]],
    title: str,
) -> np.ndarray:
    canvas = image_bgr.copy()

    for row in layout_rows:
        predicted = row.get("predicted_uv")
        if predicted is None:
            continue
        u = int(round(float(predicted[0])))
        v = int(round(float(predicted[1])))
        cv2.circle(canvas, (u, v), 8, (0, 215, 255), 1)
        cv2.putText(
            canvas,
            str(row["cone_id"]),
            (u + 8, max(18, v - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 215, 255),
            1,
            cv2.LINE_AA,
        )

    for row in matched_rows:
        clicked = row["image_xy"]
        predicted = _project_field_xy_to_image(row["field_xy_m"], homography_img_to_field)
        u = int(round(float(clicked[0])))
        v = int(round(float(clicked[1])))
        cv2.circle(canvas, (u, v), 7, (0, 255, 0), -1)
        if predicted is not None:
            pu = int(round(float(predicted[0])))
            pv = int(round(float(predicted[1])))
            cv2.drawMarker(canvas, (pu, pv), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.line(canvas, (u, v), (pu, pv), (255, 255, 255), 1)
            err = float(np.linalg.norm(np.asarray(clicked, dtype=np.float32) - np.asarray(predicted, dtype=np.float32)))
        else:
            err = float("nan")
        cv2.putText(
            canvas,
            f"{row['cone_id']} err={err:.1f}px" if np.isfinite(err) else str(row["cone_id"]),
            (u + 10, max(22, v - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    for probe in probes:
        bc = probe["bottom_center_px"]
        u = int(round(float(bc[0])))
        v = int(round(float(bc[1])))
        cv2.circle(canvas, (u, v), 6, (0, 140, 255), -1)
        cv2.putText(
            canvas,
            str(probe["label"]),
            (u + 8, max(24, v - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 140, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(canvas, title, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "green=clicked  magenta=reprojected  yellow=all layout anchors  orange=player probes",
        (20, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _build_field_canvas(field_spec: FieldSpec, pixels_per_meter: float = 28.0, margin_px: int = 42) -> np.ndarray:
    width_px = int(round(field_spec.length_m * pixels_per_meter)) + 2 * margin_px
    height_px = int(round(field_spec.width_m * pixels_per_meter)) + 2 * margin_px
    canvas = np.full((height_px, width_px, 3), (20, 80, 35), dtype=np.uint8)
    stripe_h = max(14, int(round(1.5 * pixels_per_meter)))
    for y in range(0, height_px, stripe_h * 2):
        y2 = min(y + stripe_h, height_px)
        canvas[y:y2, :] = (24, 94, 42)
    field_tl = (margin_px, margin_px)
    field_br = (
        margin_px + int(round(field_spec.length_m * pixels_per_meter)),
        margin_px + int(round(field_spec.width_m * pixels_per_meter)),
    )
    cv2.rectangle(canvas, field_tl, field_br, (235, 235, 235), 2)
    center_x = margin_px + int(round((field_spec.length_m / 2.0) * pixels_per_meter))
    center_y = margin_px + int(round((field_spec.width_m / 2.0) * pixels_per_meter))
    cv2.line(canvas, (center_x, field_tl[1]), (center_x, field_br[1]), (220, 220, 220), 1)
    cv2.circle(canvas, (center_x, center_y), 3, (235, 235, 235), -1)
    return canvas


def _field_to_pixel(
    x_m: float, y_m: float, field_spec: FieldSpec, pixels_per_meter: float = 28.0, margin_px: int = 42
) -> Tuple[int, int]:
    x_clamped = min(max(float(x_m), 0.0), field_spec.length_m)
    y_clamped = min(max(float(y_m), 0.0), field_spec.width_m)
    px = int(round(margin_px + x_clamped * pixels_per_meter))
    py = int(round(margin_px + y_clamped * pixels_per_meter))
    return px, py


def _draw_field_map_probe(
    field_spec: FieldSpec,
    left_probes: List[Dict[str, Any]],
    right_probes: List[Dict[str, Any]],
) -> np.ndarray:
    canvas = _build_field_canvas(field_spec)
    all_probes = left_probes + right_probes
    if not all_probes:
        cv2.putText(
            canvas,
            "No player probes. Use video input with detection_mode=model/mock for projection proof.",
            (24, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    for probe in all_probes:
        field_xy = probe["field_xy_m"]
        px, py = _field_to_pixel(field_xy[0], field_xy[1], field_spec)
        color = (0, 140, 255) if probe["camera_id"] == "left" else (255, 180, 0)
        cv2.circle(canvas, (px, py), 6, color, -1)
        cv2.putText(
            canvas,
            str(probe["label"]),
            (px + 8, py - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
    cv2.putText(
        canvas,
        "Player bottom-center projection probes",
        (24, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _detect_player_probes(
    *,
    frame_bgr: np.ndarray,
    camera_id: str,
    homography_img_to_field: np.ndarray,
    field_spec: FieldSpec,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    if args.detection_mode == "none":
        return []

    detector = VideoDetectorTracker(
        model_name=str(args.model_name),
        detection_threshold=float(args.detection_threshold),
        class_filter=["person"],
        tracker_activation_threshold=float(args.tracker_activation_threshold),
        tracker_high_conf_threshold=float(args.tracker_high_conf_threshold),
        tracker_lost_buffer=int(args.tracker_lost_buffer),
        detection_mode=str(args.detection_mode),
    )

    if args.detection_mode == "mock":
        tracks = detector._predict_tracks_mock(int(args.frame_index), frame_bgr.shape[1], frame_bgr.shape[0], camera_id)
    else:
        tracker = detector._new_tracker()
        tracks = detector._predict_tracks_model(frame_bgr, tracker)

    players = [track for track in tracks if str(track.get("class_name", "")).lower() == "person"]
    players.sort(key=lambda row: float(row.get("score", 0.0)), reverse=True)
    probes: List[Dict[str, Any]] = []
    prefix = "L" if camera_id == "left" else "R"

    for idx, track in enumerate(players[: int(args.max_probes_per_camera)]):
        bottom_center = track.get("bottom_center_px")
        if not bottom_center:
            continue
        projected = project_point_to_field((bottom_center[0], bottom_center[1]), homography_img_to_field)
        projected = clamp_to_field(projected, field_spec)
        probes.append(
            {
                "camera_id": camera_id,
                "label": f"{prefix}{len(probes) + 1}",
                "local_track_id": int(track.get("local_track_id", -1)),
                "score": float(track.get("score", 0.0)),
                "bottom_center_px": [float(bottom_center[0]), float(bottom_center[1])],
                "field_xy_m": [float(projected[0]), float(projected[1])],
                "bbox_xyxy": [float(value) for value in track.get("bbox_xyxy", [])],
            }
        )
    return probes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calibration reprojection and projection QA workflow")
    parser.add_argument("--calibration-points", type=Path, required=True)
    parser.add_argument("--field-spec", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--left-video", type=Path, default=None)
    parser.add_argument("--right-video", type=Path, default=None)
    parser.add_argument("--left-image", type=Path, default=None)
    parser.add_argument("--right-image", type=Path, default=None)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--cone-layout", type=Path, default=None)
    parser.add_argument("--guidance-json", type=Path, default=None)
    parser.add_argument("--detection-mode", choices=["model", "mock", "none"], default="model")
    parser.add_argument("--model-name", type=str, default="rfdetr-large")
    parser.add_argument("--detection-threshold", type=float, default=0.35)
    parser.add_argument("--tracker-activation-threshold", type=float, default=0.5)
    parser.add_argument("--tracker-high-conf-threshold", type=float, default=0.5)
    parser.add_argument("--tracker-lost-buffer", type=int, default=90)
    parser.add_argument("--max-probes-per-camera", type=int, default=6)
    return parser


def run_debug(args: argparse.Namespace) -> Dict[str, Any]:
    field_spec = load_field_spec(args.field_spec)
    calibration_payload = load_calibration_points_payload(args.calibration_points)
    calibration = solve_field_calibration(args.calibration_points, args.field_spec)
    left_h = np.asarray(calibration["left_camera"]["homography_img_to_field"], dtype=np.float64)
    right_h = np.asarray(calibration["right_camera"]["homography_img_to_field"], dtype=np.float64)
    left_frame, right_frame, source_meta = _resolve_images(args)

    left_rows = _parse_point_rows(calibration_payload, "left_camera")
    right_rows = _parse_point_rows(calibration_payload, "right_camera")
    cone_layout_path = args.cone_layout or _default_cone_layout_path(args.calibration_points)
    left_layout_rows = _extract_layout_predictions(cone_layout_path if cone_layout_path.exists() else None, left_h)
    right_layout_rows = _extract_layout_predictions(cone_layout_path if cone_layout_path.exists() else None, right_h)

    left_probes = _detect_player_probes(
        frame_bgr=left_frame,
        camera_id="left",
        homography_img_to_field=left_h,
        field_spec=field_spec,
        args=args,
    )
    right_probes = _detect_player_probes(
        frame_bgr=right_frame,
        camera_id="right",
        homography_img_to_field=right_h,
        field_spec=field_spec,
        args=args,
    )

    left_overlay = _draw_reprojection_overlay(
        image_bgr=left_frame,
        matched_rows=left_rows,
        layout_rows=left_layout_rows,
        homography_img_to_field=left_h,
        probes=left_probes,
        title="Left camera reprojection debug",
    )
    right_overlay = _draw_reprojection_overlay(
        image_bgr=right_frame,
        matched_rows=right_rows,
        layout_rows=right_layout_rows,
        homography_img_to_field=right_h,
        probes=right_probes,
        title="Right camera reprojection debug",
    )
    field_probe = _draw_field_map_probe(field_spec, left_probes, right_probes)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    left_path = args.out_dir / "left_reprojection_debug.png"
    right_path = args.out_dir / "right_reprojection_debug.png"
    field_probe_path = args.out_dir / "field_map_probe.png"
    report_path = args.out_dir / "projection_probe_report.json"
    _write_image(left_path, left_overlay)
    _write_image(right_path, right_overlay)
    _write_image(field_probe_path, field_probe)

    guidance_report = None
    guidance_path = args.guidance_json or _default_guidance_path(args.calibration_points)
    if guidance_path.exists():
        guidance_report = validate_candidate_calibration_points(
            guidance_payload=json.loads(guidance_path.read_text(encoding="utf-8")),
            candidate_calibration_points_path=args.calibration_points,
        )

    report = {
        "generated_at_utc": now_utc_iso(),
        "inputs": {
            "calibration_points": str(args.calibration_points),
            "field_spec": str(args.field_spec),
            "cone_layout": str(cone_layout_path) if cone_layout_path and cone_layout_path.exists() else None,
            "guidance_json": str(guidance_path) if guidance_path.exists() else None,
            **source_meta,
        },
        "solve_summary": calibration,
        "guidance_validation": guidance_report,
        "image_sizes": {
            "left_camera": {"width_px": int(left_frame.shape[1]), "height_px": int(left_frame.shape[0])},
            "right_camera": {"width_px": int(right_frame.shape[1]), "height_px": int(right_frame.shape[0])},
        },
        "probe_summary": {
            "status": "no_probes" if not (left_probes or right_probes) else "ok",
            "left_camera_probe_count": len(left_probes),
            "right_camera_probe_count": len(right_probes),
            "probes": left_probes + right_probes,
        },
        "outputs": {
            "left_reprojection_debug": str(left_path),
            "right_reprojection_debug": str(right_path),
            "field_map_probe": str(field_probe_path),
            "projection_probe_report": str(report_path),
        },
    }
    _write_json(report_path, report)
    return report


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = run_debug(args)
    print(
        json.dumps(
            {
                "status": "ok",
                "out_dir": str(args.out_dir),
                "matched_point_count": int(report["solve_summary"]["quality"]["matched_point_count"]),
                "quality_warnings": report["solve_summary"]["quality"]["warnings"],
                "guidance_quality_vs_seed": None
                if report["guidance_validation"] is None
                else report["guidance_validation"]["quality_vs_seed"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
