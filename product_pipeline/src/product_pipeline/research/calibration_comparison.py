from __future__ import annotations

import argparse
import csv
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import cv2
import numpy as np

from ..calibrate_field import load_calibration_points_payload, load_field_spec, solve_field_calibration
from ..detect_track import VideoDetectorTracker
from ..io_models import FieldSpec, now_utc_iso
from ..metric_projection import (
    ImagePointTransform,
    build_projection_support_reference,
    calibration_anchor_coordinate_space,
    make_image_point_transform,
    project_detections_to_field,
    summarize_projection_support,
)
from ..projection_audit import _build_field_canvas, _field_to_pixel, _write_image
from ..run_game import _resolve_projection_config

_CLAMP_DELTA_THRESHOLD_M = 0.05
_PERSON_CLASS = "person"


@dataclass
class CalibrationPath:
    label: str
    kind: str
    sources: Dict[str, str]
    coordinate_space_by_camera: Dict[str, str]
    image_point_transforms: Dict[str, ImagePointTransform]
    homography_by_camera: Dict[str, np.ndarray]
    support_reference_by_camera: Dict[str, Dict[str, Any]]
    field_spec: FieldSpec
    transform_applied_before_homography: bool
    transform_mode: str
    double_undistortion_risk: Dict[str, Any]
    calibration_notes: List[str]
    solve_summary: Dict[str, Any] | None = None


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_markdown(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _percentile(values: Iterable[float], pct: float) -> float | None:
    data = [float(v) for v in values if v is not None]
    if not data:
        return None
    return float(np.percentile(np.asarray(data, dtype=np.float64), pct))


def _mean(values: Iterable[float]) -> float | None:
    data = [float(v) for v in values if v is not None]
    if not data:
        return None
    return float(np.mean(np.asarray(data, dtype=np.float64)))


def _max(values: Iterable[float]) -> float | None:
    data = [float(v) for v in values if v is not None]
    if not data:
        return None
    return float(max(data))


def _euclidean(a: Iterable[float] | None, b: Iterable[float] | None) -> float | None:
    if not a or not b:
        return None
    av = np.asarray(list(a), dtype=np.float64)
    bv = np.asarray(list(b), dtype=np.float64)
    return float(np.linalg.norm(av - bv))


def _clamp_delta_m(track: Dict[str, Any]) -> float:
    field_xy = track.get("field_xy_m")
    unclamped = track.get("field_xy_m_unclamped")
    if not field_xy or not unclamped:
        return 0.0
    return float(np.linalg.norm(np.asarray(field_xy, dtype=np.float64) - np.asarray(unclamped, dtype=np.float64)))


def _camera_key(camera_id: str) -> str:
    return "left_camera" if camera_id == "left" else "right_camera"


def _parse_fisheye_balance(coordinate_space: str | None) -> float | None:
    if not coordinate_space:
        return None
    match = re.search(r"fisheye_undistorted_balance_([0-9.]+)", coordinate_space)
    if not match:
        return None
    return float(match.group(1))


def _format_float(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _extract_frame(video_path: Path, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video frame source: {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read frame {frame_index} from {video_path}")
        return frame
    finally:
        cap.release()


def _select_tracks_for_overlay(rows: List[Dict[str, Any]], max_tracks: int) -> List[Dict[str, Any]]:
    ordered = sorted(
        rows,
        key=lambda row: (
            -float(row.get("delta_m") or 0.0),
            int(row.get("frame_index") or 0),
            int(row.get("track_ordinal") or 0),
        ),
    )
    return ordered[: max(0, int(max_tracks))]


def _draw_image_panel(frame_bgr: np.ndarray, rows: List[Dict[str, Any]], title: str) -> np.ndarray:
    canvas = frame_bgr.copy()
    for idx, row in enumerate(rows, start=1):
        bc = row.get("bottom_center_px") or [0.0, 0.0]
        u = int(round(float(bc[0])))
        v = int(round(float(bc[1])))
        cv2.circle(canvas, (u, v), 7, (255, 255, 255), 2)
        cv2.putText(
            canvas,
            f"{idx} d={_format_float(row.get('delta_m'), 2)}m",
            (u + 8, max(22, v - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(canvas, title, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "white circle=raw detection bottom-center; labels map to field comparison panel",
        (20, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _draw_field_panel(field_spec: FieldSpec, rows: List[Dict[str, Any]], title: str) -> np.ndarray:
    canvas = _build_field_canvas(field_spec)
    for idx, row in enumerate(rows, start=1):
        a_xy = row.get("a_field_xy_m")
        b_xy = row.get("b_field_xy_m")
        if not a_xy or not b_xy:
            continue
        a_px = _field_to_pixel(float(a_xy[0]), float(a_xy[1]), field_spec)
        b_px = _field_to_pixel(float(b_xy[0]), float(b_xy[1]), field_spec)
        cv2.circle(canvas, a_px, 6, (255, 255, 0), -1)
        cv2.drawMarker(canvas, b_px, (0, 140, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.line(canvas, a_px, b_px, (255, 255, 255), 1)
        label_pos = (min(a_px[0], b_px[0]) + 8, max(24, min(a_px[1], b_px[1]) - 8))
        cv2.putText(
            canvas,
            f"{idx} {_format_float(row.get('delta_m'), 2)}m",
            label_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(canvas, title, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "cyan=A live runtime projection; orange=B manual candidate; white line=field delta",
        (20, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _combine_panels(left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
    h = max(left_bgr.shape[0], right_bgr.shape[0])

    def _pad(img: np.ndarray) -> np.ndarray:
        if img.shape[0] == h:
            return img
        pad = np.zeros((h - img.shape[0], img.shape[1], 3), dtype=np.uint8)
        return np.vstack([img, pad])

    return np.hstack([_pad(left_bgr), _pad(right_bgr)])


def _filter_detection_frames(detections: Dict[str, Any], start_frame: int, max_frames: int | None) -> Dict[str, Any]:
    frames = detections.get("frames", [])
    end_frame = None if max_frames is None else int(start_frame) + int(max_frames)
    filtered = [
        frame
        for frame in frames
        if int(frame.get("frame_index", -1)) >= int(start_frame)
        and (end_frame is None or int(frame.get("frame_index", -1)) < end_frame)
    ]
    out = dict(detections)
    out["frames"] = filtered
    return out


def _load_detection_json(path: Path) -> Dict[str, Any]:
    return _load_json(path)


def _save_detection_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _extract_detections_from_videos(
    *,
    left_video: Path,
    right_video: Path,
    detection_mode: str,
    model_name: str,
    detection_threshold: float,
    class_filter: List[str],
    out_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, str]]:
    detector = VideoDetectorTracker(
        model_name=model_name,
        detection_threshold=detection_threshold,
        class_filter=class_filter,
        tracker_activation_threshold=0.5,
        tracker_high_conf_threshold=0.5,
        tracker_lost_buffer=90,
        detection_mode=detection_mode,
    )
    left = detector.process_video(left_video, "left")
    right = detector.process_video(right_video, "right")
    left_path = out_dir / "generated_detections_left_tracks.json"
    right_path = out_dir / "generated_detections_right_tracks.json"
    _save_detection_json(left_path, left)
    _save_detection_json(right_path, right)
    return left, right, {"left": str(left_path), "right": str(right_path)}


def _manual_support_reference(image_points: np.ndarray, coordinate_space: str) -> Dict[str, Any]:
    hull = cv2.convexHull(image_points.astype(np.float32).reshape(-1, 1, 2))
    return {
        "hull_px": hull,
        "max_anchor_y_px": float(np.max(image_points[:, 1])),
        "min_anchor_y_px": float(np.min(image_points[:, 1])),
        "coordinate_space": coordinate_space,
        "undistortion_applied": False,
        "undistort_mode": "none",
    }


def _read_clicked_points_csv(path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    image_points: List[List[float]] = []
    field_points: List[List[float]] = []
    cone_ids: List[str] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            cone_ids.append(str(row["ConeID"]))
            field_points.append([float(row["WorldX_m"]), float(row["WorldY_m"])])
            image_points.append([float(row["PixelX"]), float(row["PixelY"])])
    return np.asarray(image_points, dtype=np.float32), np.asarray(field_points, dtype=np.float32), cone_ids


def _infer_clicked_points_path(calibration_json_path: Path, payload: Dict[str, Any]) -> Path:
    raw = payload.get("clicked_points_path")
    if not raw:
        raise ValueError(f"Manual calibration JSON is missing clicked_points_path: {calibration_json_path}")
    return Path(str(raw))


def _infer_manifest_path(calibration_json_path: Path, camera_name: str) -> Path | None:
    candidate = calibration_json_path.parent / f"representative_{camera_name}_manifest.json"
    return candidate if candidate.exists() else None


def _normalise_fisheye_intrinsics(
    camera_payload: Dict[str, Any], root_payload: Dict[str, Any], balance: float
) -> Dict[str, Any]:
    image_size = camera_payload.get("image_size_px") or root_payload.get("image_size_px") or {}
    selected_key = f"{float(balance):.1f}"
    newk = None
    by_balance = camera_payload.get("newK_by_balance") or {}
    if selected_key in by_balance:
        newk = by_balance[selected_key]
    else:
        alt_key = f"{float(balance):.3f}"
        if alt_key in by_balance:
            newk = by_balance[alt_key]
    payload = {
        "fisheye_K": camera_payload.get("fisheye_K") or camera_payload.get("K"),
        "fisheye_D": camera_payload.get("fisheye_D") or camera_payload.get("D"),
        "image_size_px": image_size,
    }
    if newk is not None:
        payload["newK_P"] = newk
    return payload


def _build_double_undistortion_risk(
    *,
    label: str,
    coordinate_space_by_camera: Dict[str, str],
    transform_mode: str,
    calibration_name_hint: str,
    metadata_complete: bool,
) -> Dict[str, Any]:
    notes: List[str] = []
    level = "none"
    expected_modes = set()
    for space in coordinate_space_by_camera.values():
        if space == "raw_image_space":
            expected_modes.add("none")
        elif space == "undistorted_runtime_space":
            expected_modes.add("pinhole")
        elif space.startswith("fisheye_undistorted_balance_"):
            expected_modes.add("fisheye")
        else:
            expected_modes.add("unknown")
    if "unknown" in expected_modes:
        level = "high"
        notes.append(f"{label}: unknown coordinate-space contract; cannot rule out double-undistortion.")
    elif len(expected_modes) > 1:
        level = "possible"
        notes.append(f"{label}: mixed camera coordinate spaces detected: {sorted(expected_modes)}.")
    elif transform_mode not in expected_modes:
        level = "high"
        notes.append(
            f"{label}: transform mode {transform_mode!r} does not match expected anchor-space mode {sorted(expected_modes)!r}."
        )
    if not metadata_complete:
        level = "possible" if level == "none" else level
        notes.append(
            f"{label}: calibration JSON lacked complete coordinate-space metadata; comparison relied on side metadata."
        )
    if "undistorted" in calibration_name_hint.lower() and transform_mode == "pinhole" and not metadata_complete:
        notes.append(
            f"{label}: runtime path name contains 'undistorted'; script mirrors current runtime behavior but filename alone cannot prove anchors are raw vs already-undistorted."
        )
        if level == "none":
            level = "possible"
    return {"level": level, "notes": notes}


def load_runtime_path(
    calibration_points: Path,
    field_spec_path: Path,
    *,
    intrinsics_json: Path | None,
    undistort_mode: str | None,
    fisheye_balance: float | None,
) -> CalibrationPath:
    field_spec = load_field_spec(field_spec_path)
    calibration_payload = load_calibration_points_payload(calibration_points)
    solve_summary = solve_field_calibration(calibration_points, field_spec_path)
    projection_config = _resolve_projection_config(
        calibration_points,
        undistort_mode=undistort_mode,
        intrinsics_json=intrinsics_json,
        fisheye_balance=fisheye_balance,
    )
    transform_mode = str(projection_config["mode"])
    camera_intrinsics = projection_config["camera_intrinsics"]
    image_point_transforms = {
        camera_key: make_image_point_transform(
            transform_mode,
            camera_intrinsics.get(camera_key),
            fisheye_balance=projection_config.get("fisheye_balance"),
        )
        for camera_key in ("left_camera", "right_camera")
    }
    support_reference = build_projection_support_reference(
        calibration_payload,
        image_point_transforms_by_camera=image_point_transforms,
        undistort_mode=transform_mode,
    )
    anchor_space = calibration_anchor_coordinate_space(calibration_payload)
    metadata_complete = bool(anchor_space and calibration_payload.get("detection_transform_before_homography"))
    coordinate_space_by_camera = {
        camera_key: str((support_reference.get(camera_key) or {}).get("coordinate_space") or "raw_image_space")
        for camera_key in ("left_camera", "right_camera")
    }
    homography_by_camera = {
        camera_key: np.asarray(solve_summary[camera_key]["homography_img_to_field"], dtype=np.float64)
        for camera_key in ("left_camera", "right_camera")
    }
    risk = _build_double_undistortion_risk(
        label="A",
        coordinate_space_by_camera=coordinate_space_by_camera,
        transform_mode=transform_mode,
        calibration_name_hint=calibration_points.name,
        metadata_complete=metadata_complete,
    )
    return CalibrationPath(
        label="A",
        kind="runtime_yaml",
        sources={
            "calibration_points": str(calibration_points),
            "field_spec": str(field_spec_path),
            "camera_intrinsics": str(projection_config["intrinsics_path"])
            if projection_config.get("intrinsics_path")
            else "",
        },
        coordinate_space_by_camera=coordinate_space_by_camera,
        image_point_transforms=image_point_transforms,
        homography_by_camera=homography_by_camera,
        support_reference_by_camera=support_reference,
        field_spec=field_spec,
        transform_applied_before_homography=bool(transform_mode != "none"),
        transform_mode=transform_mode,
        double_undistortion_risk=risk,
        calibration_notes=[
            f"Runtime comparison path mirrors run_game projection mode={transform_mode!r}.",
            "Raw detections are compared against the live YAML without modifying launch configs.",
        ],
        solve_summary=solve_summary,
    )


def load_manual_path(
    *,
    left_calibration_json: Path,
    right_calibration_json: Path,
    field_spec_path: Path,
    fisheye_intrinsics_json: Path,
    manual_coordinate_space: str | None,
    manual_balance: float | None,
    out_dir: Path,
) -> Tuple[CalibrationPath, Dict[str, Any] | None]:
    field_spec = load_field_spec(field_spec_path)
    fisheye_intrinsics_root = _load_json(fisheye_intrinsics_json)
    fisheye_intrinsics_map = fisheye_intrinsics_root.get("cameras", fisheye_intrinsics_root)

    metadata_complete = True
    metadata_sidecar: Dict[str, Any] | None = None
    coordinate_space_by_camera: Dict[str, str] = {}
    homography_by_camera: Dict[str, np.ndarray] = {}
    image_point_transforms: Dict[str, ImagePointTransform] = {}
    support_reference_by_camera: Dict[str, Dict[str, Any]] = {}
    sources: Dict[str, str] = {
        "left_calibration_json": str(left_calibration_json),
        "right_calibration_json": str(right_calibration_json),
        "fisheye_intrinsics": str(fisheye_intrinsics_json),
        "field_spec": str(field_spec_path),
    }
    notes: List[str] = []

    for camera_id, calibration_path in (("left", left_calibration_json), ("right", right_calibration_json)):
        camera_key = _camera_key(camera_id)
        calibration_payload = _load_json(calibration_path)
        homography_by_camera[camera_key] = np.asarray(
            calibration_payload["homography_image_to_field"], dtype=np.float64
        )
        clicked_points_path = _infer_clicked_points_path(calibration_path, calibration_payload)
        sources[f"{camera_id}_clicked_points"] = str(clicked_points_path)
        image_points, _, _ = _read_clicked_points_csv(clicked_points_path)

        manifest_path = _infer_manifest_path(calibration_path, "cam0" if camera_id == "left" else "cam1")
        coordinate_space = calibration_payload.get("coordinate_space")
        if not coordinate_space and manifest_path is not None:
            manifest_payload = _load_json(manifest_path)
            coordinate_space = manifest_payload.get("coordinate_space")
            sources[f"{camera_id}_representative_manifest"] = str(manifest_path)
        if not coordinate_space:
            coordinate_space = manual_coordinate_space
        if not coordinate_space:
            metadata_complete = False
            raise ValueError(
                f"Manual calibration metadata missing coordinate space for {calibration_path}. "
                "Provide --manual-coordinate-space to create a comparison-side sidecar."
            )
        coordinate_space = str(coordinate_space)
        coordinate_space_by_camera[camera_key] = coordinate_space
        support_reference_by_camera[camera_key] = _manual_support_reference(image_points, coordinate_space)

        parsed_balance = manual_balance if manual_balance is not None else _parse_fisheye_balance(coordinate_space)
        if coordinate_space.startswith("fisheye_undistorted_balance_"):
            if parsed_balance is None:
                raise ValueError(f"Could not infer fisheye balance from coordinate space: {coordinate_space}")
            camera_intrinsics = _normalise_fisheye_intrinsics(
                fisheye_intrinsics_map[camera_key],
                fisheye_intrinsics_root,
                float(parsed_balance),
            )
            image_point_transforms[camera_key] = make_image_point_transform(
                "fisheye",
                camera_intrinsics,
                fisheye_balance=float(parsed_balance),
            )
            notes.append(
                f"{camera_id}: raw detections are transformed once into {coordinate_space} before manual candidate homography."
            )
        elif coordinate_space == "raw_image_space":
            image_point_transforms[camera_key] = ImagePointTransform(mode="none")
            notes.append(f"{camera_id}: manual candidate uses raw image-space detections directly.")
        elif coordinate_space == "undistorted_runtime_space":
            raise ValueError(
                "Manual candidate declared undistorted_runtime_space, but this harness only supports raw or fisheye-undistorted manual audit candidates."
            )
        else:
            raise ValueError(f"Unsupported manual coordinate space: {coordinate_space}")

    if manual_coordinate_space is not None:
        metadata_sidecar = {
            "created_at_utc": now_utc_iso(),
            "manual_coordinate_space": manual_coordinate_space,
            "manual_balance": manual_balance,
            "reason": "Explicit sidecar used because manual calibration JSON does not encode coordinate-space metadata.",
        }
        sidecar_path = out_dir / "manual_candidate_metadata_sidecar.json"
        _write_json(sidecar_path, metadata_sidecar)
        sources["manual_metadata_sidecar"] = str(sidecar_path)
        metadata_sidecar["path"] = str(sidecar_path)

    risk = _build_double_undistortion_risk(
        label="B",
        coordinate_space_by_camera=coordinate_space_by_camera,
        transform_mode="fisheye"
        if any(space.startswith("fisheye_") for space in coordinate_space_by_camera.values())
        else "none",
        calibration_name_hint=left_calibration_json.name,
        metadata_complete=metadata_complete,
    )
    return (
        CalibrationPath(
            label="B",
            kind="manual_audit_json",
            sources=sources,
            coordinate_space_by_camera=coordinate_space_by_camera,
            image_point_transforms=image_point_transforms,
            homography_by_camera=homography_by_camera,
            support_reference_by_camera=support_reference_by_camera,
            field_spec=field_spec,
            transform_applied_before_homography=any(
                transform.mode != "none" for transform in image_point_transforms.values()
            ),
            transform_mode="fisheye"
            if any(space.startswith("fisheye_") for space in coordinate_space_by_camera.values())
            else "none",
            double_undistortion_risk=risk,
            calibration_notes=notes
            + [
                "Manual candidate homographies come from passed calibration_audit JSON outputs.",
                "Support hull uses clicked audit anchors in their saved candidate coordinate space without re-undistorting them.",
            ],
            solve_summary=None,
        ),
        metadata_sidecar,
    )


def _project_for_path(
    detections_by_camera: Dict[str, Dict[str, Any]],
    calibration_path: CalibrationPath,
) -> Dict[str, Dict[str, Any]]:
    projected: Dict[str, Dict[str, Any]] = {}
    for camera_id in ("left", "right"):
        camera_key = _camera_key(camera_id)
        payload = deepcopy(detections_by_camera[camera_id])
        project_detections_to_field(
            payload,
            calibration_path.homography_by_camera[camera_key],
            calibration_path.field_spec,
            clamp=True,
            support_reference=calibration_path.support_reference_by_camera[camera_key],
            image_point_transform=calibration_path.image_point_transforms[camera_key],
        )
        projected[camera_id] = payload
    return projected


def _flatten_comparison_rows(
    original: Dict[str, Any],
    a_projected: Dict[str, Any],
    b_projected: Dict[str, Any],
    camera_id: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for frame_original, frame_a, frame_b in zip(
        original.get("frames", []),
        a_projected.get("frames", []),
        b_projected.get("frames", []),
    ):
        frame_index = int(frame_original.get("frame_index", -1))
        tracks_original = frame_original.get("tracks", [])
        tracks_a = frame_a.get("tracks", [])
        tracks_b = frame_b.get("tracks", [])
        for ordinal, (track_original, track_a, track_b) in enumerate(zip(tracks_original, tracks_a, tracks_b)):
            if str(track_original.get("class_name")) != _PERSON_CLASS:
                continue
            a_field = track_a.get("field_xy_m")
            b_field = track_b.get("field_xy_m")
            delta_m = _euclidean(a_field, b_field)
            rows.append(
                {
                    "camera_id": camera_id,
                    "frame_index": frame_index,
                    "track_ordinal": ordinal,
                    "local_track_id": int(track_original.get("local_track_id", -1)),
                    "score": float(track_original.get("score", 0.0)),
                    "class_name": str(track_original.get("class_name")),
                    "bottom_center_px": [
                        float(track_original.get("bottom_center_px", [0.0, 0.0])[0]),
                        float(track_original.get("bottom_center_px", [0.0, 0.0])[1]),
                    ],
                    "bbox_xyxy": [float(v) for v in track_original.get("bbox_xyxy", [])],
                    "a_projection_input_px": track_a.get("projection_input_px"),
                    "a_projection_undistort_mode": track_a.get("projection_undistort_mode"),
                    "a_field_xy_m": a_field,
                    "a_field_xy_m_unclamped": track_a.get("field_xy_m_unclamped"),
                    "a_projection_quality": track_a.get("projection_quality"),
                    "a_inside_anchor_hull": track_a.get("inside_anchor_hull"),
                    "a_distance_to_anchor_hull_px": track_a.get("distance_to_anchor_hull_px"),
                    "a_below_anchor_band_px": track_a.get("below_anchor_band_px"),
                    "a_projection_support_score": track_a.get("projection_support_score"),
                    "a_clamp_delta_m": _clamp_delta_m(track_a),
                    "b_projection_input_px": track_b.get("projection_input_px"),
                    "b_projection_undistort_mode": track_b.get("projection_undistort_mode"),
                    "b_field_xy_m": b_field,
                    "b_field_xy_m_unclamped": track_b.get("field_xy_m_unclamped"),
                    "b_projection_quality": track_b.get("projection_quality"),
                    "b_inside_anchor_hull": track_b.get("inside_anchor_hull"),
                    "b_distance_to_anchor_hull_px": track_b.get("distance_to_anchor_hull_px"),
                    "b_below_anchor_band_px": track_b.get("below_anchor_band_px"),
                    "b_projection_support_score": track_b.get("projection_support_score"),
                    "b_clamp_delta_m": _clamp_delta_m(track_b),
                    "delta_m": delta_m,
                }
            )
    return rows


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _path_projection_stats(projected_by_camera: Dict[str, Dict[str, Any]], field_spec: FieldSpec) -> Dict[str, Any]:
    return summarize_projection_support(projected_by_camera, field_spec)


def _camera_delta_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    deltas = [float(row["delta_m"]) for row in rows if row.get("delta_m") is not None]
    a_clamps = [row for row in rows if float(row.get("a_clamp_delta_m") or 0.0) > _CLAMP_DELTA_THRESHOLD_M]
    b_clamps = [row for row in rows if float(row.get("b_clamp_delta_m") or 0.0) > _CLAMP_DELTA_THRESHOLD_M]
    return {
        "person_track_count": len(rows),
        "mean_delta_m": _mean(deltas),
        "median_delta_m": _percentile(deltas, 50.0),
        "p90_delta_m": _percentile(deltas, 90.0),
        "max_delta_m": _max(deltas),
        "a_clamp_rate_pct": (100.0 * len(a_clamps) / len(rows)) if rows else None,
        "b_clamp_rate_pct": (100.0 * len(b_clamps) / len(rows)) if rows else None,
    }


def _overall_delta_stats(by_camera_rows: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    all_rows = [row for rows in by_camera_rows.values() for row in rows]
    return _camera_delta_stats(all_rows)


def _visual_interpretation(
    summary_by_camera: Dict[str, Any], support_a: Dict[str, Any], support_b: Dict[str, Any]
) -> str:
    exact_a = float(support_a.get("exact_pct") or 0.0)
    exact_b = float(support_b.get("exact_pct") or 0.0)
    unsupported_a = float(support_a.get("unsupported_pct") or 0.0)
    unsupported_b = float(support_b.get("unsupported_pct") or 0.0)
    clamp_a = float(support_a.get("clamped_projection_pct") or 0.0)
    clamp_b = float(support_b.get("clamped_projection_pct") or 0.0)
    mean_delta = float(summary_by_camera.get("mean_delta_m") or 0.0)
    if exact_b > exact_a + 5.0 and unsupported_b < unsupported_a - 5.0 and clamp_b <= clamp_a:
        return (
            f"Manual candidate appears to improve support coverage on this window: exact_pct {exact_a:.2f}% -> {exact_b:.2f}%, "
            f"unsupported_pct {unsupported_a:.2f}% -> {unsupported_b:.2f}%, mean A/B delta {mean_delta:.3f}m."
        )
    if exact_b < exact_a - 5.0 and unsupported_b > unsupported_a + 5.0:
        return (
            f"Manual candidate appears worse on this window: exact_pct {exact_a:.2f}% -> {exact_b:.2f}%, "
            f"unsupported_pct {unsupported_a:.2f}% -> {unsupported_b:.2f}%, mean A/B delta {mean_delta:.3f}m."
        )
    return (
        f"A/B displacement is measurable (mean delta {mean_delta:.3f}m), but same-window support/clamp changes are mixed. "
        "Without field-truth markers on this clip, the comparison is directional rather than a promotion-ready proof of improvement."
    )


def _report_lines(
    *,
    summary: Dict[str, Any],
    path_a: CalibrationPath,
    path_b: CalibrationPath,
    per_camera_stats: Dict[str, Any],
    support_a: Dict[str, Any],
    support_b: Dict[str, Any],
) -> str:
    lines: List[str] = []
    lines.append("# Calibration Projection Comparison")
    lines.append("")
    lines.append(f"Generated: {summary['created_at_utc']}")
    lines.append("")
    lines.append("## Inputs")
    lines.append("")
    lines.append(f"- Detection source left: {summary['inputs']['left_detections']}")
    lines.append(f"- Detection source right: {summary['inputs']['right_detections']}")
    lines.append(
        f"- Frame window: start={summary['inputs']['start_frame']}, max_frames={summary['inputs']['max_frames']}"
    )
    lines.append("")
    lines.append("## Calibration paths")
    lines.append("")
    lines.append("### A) Current runtime calibration")
    lines.append(f"- Calibration: {path_a.sources.get('calibration_points')}")
    lines.append(
        f"- Coordinate spaces: left={path_a.coordinate_space_by_camera['left_camera']}, right={path_a.coordinate_space_by_camera['right_camera']}"
    )
    lines.append(f"- Raw detection points transformed before homography: {path_a.transform_applied_before_homography}")
    lines.append(f"- Transform mode: {path_a.transform_mode}")
    lines.append(f"- Double-undistortion risk: {path_a.double_undistortion_risk['level']}")
    for note in path_a.double_undistortion_risk["notes"]:
        lines.append(f"  - {note}")
    lines.append("")
    lines.append("### B) Manual calibration candidate")
    lines.append(f"- Left calibration JSON: {path_b.sources.get('left_calibration_json')}")
    lines.append(f"- Right calibration JSON: {path_b.sources.get('right_calibration_json')}")
    lines.append(
        f"- Coordinate spaces: left={path_b.coordinate_space_by_camera['left_camera']}, right={path_b.coordinate_space_by_camera['right_camera']}"
    )
    lines.append(f"- Raw detection points transformed before homography: {path_b.transform_applied_before_homography}")
    lines.append(f"- Transform mode: {path_b.transform_mode}")
    lines.append(f"- Double-undistortion risk: {path_b.double_undistortion_risk['level']}")
    for note in path_b.double_undistortion_risk["notes"]:
        lines.append(f"  - {note}")
    lines.append("")
    if summary.get("metadata_warnings"):
        lines.append("## Metadata warnings")
        lines.append("")
        for warning in summary["metadata_warnings"]:
            lines.append(f"- {warning}")
        lines.append("")
    lines.append("## Per-camera field delta")
    lines.append("")
    for camera_id in ("left", "right"):
        stats = per_camera_stats[camera_id]
        lines.append(f"### {camera_id}")
        lines.append(f"- Person track rows: {stats['person_track_count']}")
        lines.append(f"- Mean delta: {_format_float(stats['mean_delta_m'])}m")
        lines.append(f"- Median delta: {_format_float(stats['median_delta_m'])}m")
        lines.append(f"- P90 delta: {_format_float(stats['p90_delta_m'])}m")
        lines.append(f"- Max delta: {_format_float(stats['max_delta_m'])}m")
        lines.append(
            f"- Clamp rate A/B: {_format_float(stats['a_clamp_rate_pct'], 2)}% / {_format_float(stats['b_clamp_rate_pct'], 2)}%"
        )
        lines.append(f"- Visual interpretation: {stats['visual_interpretation']}")
        lines.append("")
    lines.append("## Projection support summary")
    lines.append("")
    lines.append(
        f"- A exact/degraded/unsupported: {_format_float(support_a.get('exact_pct'), 2)}% / {_format_float(support_a.get('degraded_pct'), 2)}% / {_format_float(support_a.get('unsupported_pct'), 2)}%"
    )
    lines.append(
        f"- B exact/degraded/unsupported: {_format_float(support_b.get('exact_pct'), 2)}% / {_format_float(support_b.get('degraded_pct'), 2)}% / {_format_float(support_b.get('unsupported_pct'), 2)}%"
    )
    lines.append(f"- A clamp rate: {_format_float(support_a.get('clamped_projection_pct'), 2)}%")
    lines.append(f"- B clamp rate: {_format_float(support_b.get('clamped_projection_pct'), 2)}%")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- Field deltas compare identical saved detections projected through A vs B; detector variance is intentionally removed."
    )
    lines.append("- Bottom-center projection point is preserved for both paths.")
    lines.append("- Fusion is not changed; this harness isolates per-camera projection only.")
    lines.append(
        "- Visual overlays show raw detection points on the left and A/B field-space displacement on the right."
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare live runtime calibration vs manual candidate using identical detections."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Existing output run directory containing detections_left_tracks.json and detections_right_tracks.json",
    )
    parser.add_argument("--left-detections", type=Path, default=None)
    parser.add_argument("--right-detections", type=Path, default=None)
    parser.add_argument("--left-video", type=Path, default=None)
    parser.add_argument("--right-video", type=Path, default=None)
    parser.add_argument(
        "--runtime-calibration",
        type=Path,
        default=Path("product_pipeline/calibration/calibration_undistorted_8pt.yaml"),
    )
    parser.add_argument("--field-spec", type=Path, default=Path("product_pipeline/calibration/field_37_25x27_75.yaml"))
    parser.add_argument(
        "--manual-left-calibration-json",
        type=Path,
        default=Path("output/calibration_audit/cam0_old/calibration_cam0.json"),
    )
    parser.add_argument(
        "--manual-right-calibration-json",
        type=Path,
        default=Path("output/calibration_audit/cam1_old/calibration_cam1.json"),
    )
    parser.add_argument("--manual-coordinate-space", type=str, default=None)
    parser.add_argument("--manual-fisheye-balance", type=float, default=None)
    parser.add_argument(
        "--manual-fisheye-intrinsics",
        type=Path,
        default=Path("product_pipeline/calibration/camera_intrinsics_fisheye_candidate.json"),
    )
    parser.add_argument("--runtime-camera-intrinsics", type=Path, default=None)
    parser.add_argument("--runtime-undistort-mode", type=str, choices=["none", "pinhole", "fisheye"], default=None)
    parser.add_argument("--runtime-fisheye-balance", type=float, default=None)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--overlay-frame-index", type=int, default=0)
    parser.add_argument("--overlay-max-tracks", type=int, default=24)
    parser.add_argument("--output-dir", type=Path, default=Path("output/calibration_comparison"))
    parser.add_argument("--detection-mode", type=str, choices=["model", "mock"], default="model")
    parser.add_argument("--model-name", type=str, default="rfdetr-large")
    parser.add_argument("--detection-threshold", type=float, default=0.35)
    parser.add_argument("--class-filter", type=str, default="person")
    return parser


def _resolve_detection_inputs(args: argparse.Namespace) -> Tuple[Path | None, Path | None, Path | None, Path | None]:
    left_det = args.left_detections
    right_det = args.right_detections
    left_video = args.left_video
    right_video = args.right_video
    if args.run_dir is not None:
        run_dir = Path(args.run_dir)
        if left_det is None:
            candidate = run_dir / "detections_left_tracks.json"
            if candidate.exists():
                left_det = candidate
        if right_det is None:
            candidate = run_dir / "detections_right_tracks.json"
            if candidate.exists():
                right_det = candidate
        manifest_path = run_dir / "run_manifest.json"
        if manifest_path.exists():
            manifest = _load_json(manifest_path)
            inputs = manifest.get("inputs") or {}
            if left_video is None and inputs.get("left_video"):
                left_video = Path(str(inputs["left_video"]))
            if right_video is None and inputs.get("right_video"):
                right_video = Path(str(inputs["right_video"]))
    return left_det, right_det, left_video, right_video


def run_comparison(args: argparse.Namespace) -> Dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)

    path_a = load_runtime_path(
        args.runtime_calibration,
        args.field_spec,
        intrinsics_json=args.runtime_camera_intrinsics,
        undistort_mode=args.runtime_undistort_mode,
        fisheye_balance=args.runtime_fisheye_balance,
    )
    path_b, metadata_sidecar = load_manual_path(
        left_calibration_json=args.manual_left_calibration_json,
        right_calibration_json=args.manual_right_calibration_json,
        field_spec_path=args.field_spec,
        fisheye_intrinsics_json=args.manual_fisheye_intrinsics,
        manual_coordinate_space=args.manual_coordinate_space,
        manual_balance=args.manual_fisheye_balance,
        out_dir=args.output_dir,
    )

    left_det_path, right_det_path, left_video, right_video = _resolve_detection_inputs(args)
    metadata_warnings: List[str] = []
    generated_detection_paths: Dict[str, str] = {}

    if left_det_path is not None and right_det_path is not None and left_det_path.exists() and right_det_path.exists():
        left_detections = _load_detection_json(left_det_path)
        right_detections = _load_detection_json(right_det_path)
    else:
        if left_video is None or right_video is None:
            raise ValueError(
                "Saved detections were not available. Provide --left-detections/--right-detections or videos for one-time extraction."
            )
        left_detections, right_detections, generated_detection_paths = _extract_detections_from_videos(
            left_video=left_video,
            right_video=right_video,
            detection_mode=args.detection_mode,
            model_name=args.model_name,
            detection_threshold=float(args.detection_threshold),
            class_filter=[part.strip() for part in str(args.class_filter).split(",") if part.strip()],
            out_dir=args.output_dir,
        )
        metadata_warnings.append(
            "Saved detections were unavailable; the harness generated detections once and reused them for both calibration paths."
        )
        left_det_path = Path(generated_detection_paths["left"])
        right_det_path = Path(generated_detection_paths["right"])

    filtered_original = {
        "left": _filter_detection_frames(left_detections, int(args.start_frame), args.max_frames),
        "right": _filter_detection_frames(right_detections, int(args.start_frame), args.max_frames),
    }

    projected_a = _project_for_path(filtered_original, path_a)
    projected_b = _project_for_path(filtered_original, path_b)

    rows_by_camera = {
        camera_id: _flatten_comparison_rows(
            filtered_original[camera_id], projected_a[camera_id], projected_b[camera_id], camera_id
        )
        for camera_id in ("left", "right")
    }

    cam0_csv = args.output_dir / "cam0_projection_comparison.csv"
    cam1_csv = args.output_dir / "cam1_projection_comparison.csv"
    _write_csv(cam0_csv, rows_by_camera["left"])
    _write_csv(cam1_csv, rows_by_camera["right"])

    support_a = _path_projection_stats(projected_a, path_a.field_spec)
    support_b = _path_projection_stats(projected_b, path_b.field_spec)

    per_camera_stats = {
        "left": _camera_delta_stats(rows_by_camera["left"]),
        "right": _camera_delta_stats(rows_by_camera["right"]),
    }
    per_camera_stats["left"]["visual_interpretation"] = _visual_interpretation(
        per_camera_stats["left"],
        support_a.get("per_camera", {}).get("left", {}),
        support_b.get("per_camera", {}).get("left", {}),
    )
    per_camera_stats["right"]["visual_interpretation"] = _visual_interpretation(
        per_camera_stats["right"],
        support_a.get("per_camera", {}).get("right", {}),
        support_b.get("per_camera", {}).get("right", {}),
    )
    overall_stats = _overall_delta_stats(rows_by_camera)

    if metadata_sidecar is None:
        metadata_warnings.append(
            "Manual calibration JSON files do not encode coordinate space directly; this run resolved candidate-space metadata from representative manifest side files."
        )

    if left_video is None:
        source_path = filtered_original["left"].get("video_meta", {}).get("source_path")
        if source_path:
            left_video = Path(str(source_path))
    if right_video is None:
        source_path = filtered_original["right"].get("video_meta", {}).get("source_path")
        if source_path:
            right_video = Path(str(source_path))

    overlay_outputs: Dict[str, str] = {}
    overlay_frame_index = int(args.overlay_frame_index)
    for camera_id, video_path in (("left", left_video), ("right", right_video)):
        if video_path is None or not video_path.exists():
            metadata_warnings.append(
                f"Missing {camera_id} video for overlay extraction; visual overlay could not be produced from runtime footage."
            )
            continue
        frame = _extract_frame(video_path, overlay_frame_index)
        camera_rows = [row for row in rows_by_camera[camera_id] if int(row["frame_index"]) == overlay_frame_index]
        selected = _select_tracks_for_overlay(camera_rows, int(args.overlay_max_tracks))
        image_panel = _draw_image_panel(frame, selected, f"{camera_id} raw detections")
        field_panel = _draw_field_panel(path_a.field_spec, selected, f"{camera_id} field projection A/B")
        combined = _combine_panels(image_panel, field_panel)
        out_path = args.output_dir / (
            "visual_overlay_cam0_ab.png" if camera_id == "left" else "visual_overlay_cam1_ab.png"
        )
        _write_image(out_path, combined)
        overlay_outputs[camera_id] = str(out_path)

    summary = {
        "created_at_utc": now_utc_iso(),
        "inputs": {
            "left_detections": str(left_det_path) if left_det_path is not None else None,
            "right_detections": str(right_det_path) if right_det_path is not None else None,
            "left_video": str(left_video) if left_video is not None else None,
            "right_video": str(right_video) if right_video is not None else None,
            "start_frame": int(args.start_frame),
            "max_frames": int(args.max_frames) if args.max_frames is not None else None,
            "overlay_frame_index": overlay_frame_index,
            "generated_detection_paths": generated_detection_paths,
        },
        "path_a": {
            "label": "A",
            "description": "Current runtime calibration",
            "kind": path_a.kind,
            "sources": path_a.sources,
            "coordinate_space_by_camera": path_a.coordinate_space_by_camera,
            "transform_mode": path_a.transform_mode,
            "raw_detection_points_transformed_before_homography": path_a.transform_applied_before_homography,
            "double_undistortion_risk": path_a.double_undistortion_risk,
            "notes": path_a.calibration_notes,
        },
        "path_b": {
            "label": "B",
            "description": "Manual calibration candidate",
            "kind": path_b.kind,
            "sources": path_b.sources,
            "coordinate_space_by_camera": path_b.coordinate_space_by_camera,
            "transform_mode": path_b.transform_mode,
            "raw_detection_points_transformed_before_homography": path_b.transform_applied_before_homography,
            "double_undistortion_risk": path_b.double_undistortion_risk,
            "notes": path_b.calibration_notes,
        },
        "metadata_warnings": metadata_warnings,
        "comparison": {
            "overall": overall_stats,
            "per_camera": per_camera_stats,
        },
        "projection_support": {
            "path_a": support_a,
            "path_b": support_b,
        },
        "outputs": {
            "comparison_summary_json": str(args.output_dir / "comparison_summary.json"),
            "comparison_report_md": str(args.output_dir / "comparison_report.md"),
            "cam0_projection_comparison_csv": str(cam0_csv),
            "cam1_projection_comparison_csv": str(cam1_csv),
            "visual_overlay_cam0_ab": overlay_outputs.get("left"),
            "visual_overlay_cam1_ab": overlay_outputs.get("right"),
        },
    }

    report = _report_lines(
        summary=summary,
        path_a=path_a,
        path_b=path_b,
        per_camera_stats=per_camera_stats,
        support_a=support_a,
        support_b=support_b,
    )
    _write_json(args.output_dir / "comparison_summary.json", summary)
    _write_markdown(args.output_dir / "comparison_report.md", report)
    return summary


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    summary = run_comparison(args)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
