#!/usr/bin/env python3
"""Evaluate whether the game4 candidate homographies are promotion-ready.

This is intentionally additive: it does not modify the canonical game4 run.
It reuses cached detections/tracks, projects player foot-points with the
candidate homographies, then runs the pipeline's normal global association and
field-map export code on those projected positions.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np


REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "product_pipeline" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from product_pipeline.associate_global import associate_global_tracks, build_alignment_plan
from product_pipeline.field_map_export import (
    build_field_map_timeline,
    compute_fusion_stats,
    compute_render_coverage_stats,
    export_field_map_overlay,
    filter_field_map_timeline,
)
from product_pipeline.io_models import FieldSpec
from product_pipeline.metric_projection import (
    annotate_on_field_player_candidates,
    summarize_on_field_player_candidates,
)
from product_pipeline.overlay_export import export_review_combo_overlay
from product_pipeline.pipeline_constants import (
    FIELD_MAP_POLISHED_TRUST_STATES,
    PROJECTION_QUALITY_EXACT,
)


FIELD = FieldSpec(length_m=37.25, width_m=27.75)
FPS = 30.0
DISTANCE_THRESHOLD_M = 1.8
MIN_MATCHES = 3
ACTIVE_FILTER_MAX_CLAMP_DISTANCE_M = 0.75
ACTIVE_FILTER_MAX_TRACK_OFF_FIELD_PCT = 25.0
ACTIVE_FILTER_MIN_TRACK_FRAMES = 15

RUN_DIR = REPO / "output" / "game4_prokick_90s"
OUT_DIR = REPO / "output" / "game4_candidate_promotion_eval"
CALIB_DIR = REPO / "product_pipeline" / "calibration"

INPUTS = {
    "left_detections": RUN_DIR / "detections_left_tracks.json",
    "right_detections": RUN_DIR / "detections_right_tracks.json",
    "left_candidate_calibration": CALIB_DIR / "calibration_game4_cam0.json",
    "right_candidate_calibration": CALIB_DIR / "calibration_game4_cam1.json",
    "intrinsics": CALIB_DIR / "camera_intrinsics_fisheye_checkerboard_runtime.json",
    "run_manifest": RUN_DIR / "run_manifest.json",
    "left_video": REPO / "data" / "test_clips" / "game4_cam0_53s_to_223s.mp4",
    "right_video": REPO / "data" / "test_clips" / "game4_cam1_53s_to_223s.mp4",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def rounded(value: float | None, ndigits: int = 4) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), ndigits)


def describe(values: list[float], ndigits: int = 4) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": rounded(float(np.min(arr)), ndigits),
        "p01": rounded(float(np.percentile(arr, 1)), ndigits),
        "p05": rounded(float(np.percentile(arr, 5)), ndigits),
        "median": rounded(float(np.percentile(arr, 50)), ndigits),
        "mean": rounded(float(np.mean(arr)), ndigits),
        "p90": rounded(float(np.percentile(arr, 90)), ndigits),
        "p95": rounded(float(np.percentile(arr, 95)), ndigits),
        "p99": rounded(float(np.percentile(arr, 99)), ndigits),
        "max": rounded(float(np.max(arr)), ndigits),
    }


def load_intrinsics(path: Path, camera_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    intr = read_json(path)["cameras"][camera_key]
    k = np.asarray(intr["fisheye_K"], dtype=np.float64)
    d = np.asarray(intr["fisheye_D"], dtype=np.float64).reshape(4, 1)
    p = np.asarray(intr["newK_P"], dtype=np.float64)
    return k, d, p


def undistort_points(points_xy: np.ndarray, k: np.ndarray, d: np.ndarray, p: np.ndarray) -> np.ndarray:
    pts = points_xy.reshape(-1, 1, 2).astype(np.float64)
    return cv2.fisheye.undistortPoints(pts, k, d, P=p).reshape(-1, 2)


def apply_homography(points_xy: np.ndarray, homography: np.ndarray) -> np.ndarray:
    ones = np.ones((points_xy.shape[0], 1), dtype=np.float64)
    hp = (homography @ np.hstack([points_xy, ones]).T).T
    return hp[:, :2] / hp[:, 2:3]


def clamp_field(xy: np.ndarray) -> np.ndarray:
    out = xy.copy()
    out[:, 0] = np.clip(out[:, 0], 0.0, FIELD.length_m)
    out[:, 1] = np.clip(out[:, 1], 0.0, FIELD.width_m)
    return out


def project_detections(
    detections: dict[str, Any],
    calibration_path: Path,
    intrinsics_path: Path,
    camera_key: str,
    camera_label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    projected = copy.deepcopy(detections)
    calibration = read_json(calibration_path)
    h_img_to_field = np.asarray(calibration["homography_image_to_field"], dtype=np.float64)
    k, d, p = load_intrinsics(intrinsics_path, camera_key)

    all_x: list[float] = []
    all_y: list[float] = []
    unclamped_x: list[float] = []
    unclamped_y: list[float] = []
    clamp_distances: list[float] = []
    clamp_count = 0
    clamp_side_counts = Counter()
    clamp_by_track = Counter()
    clamp_examples: list[dict[str, Any]] = []
    person_count = 0
    nonfinite_count = 0
    depth_bands = Counter()

    batch_tracks: list[dict[str, Any]] = []
    batch_points: list[list[float]] = []
    for frame in projected.get("frames", []):
        for track in frame.get("tracks", []):
            if track.get("class_name") != "person":
                continue
            if int(track.get("local_track_id", -1)) < 0:
                continue
            bottom = track.get("bottom_center_px")
            if not bottom:
                continue
            batch_tracks.append(track)
            batch_points.append([float(bottom[0]), float(bottom[1])])

    if batch_points:
        raw = np.asarray(batch_points, dtype=np.float64)
        undistorted = undistort_points(raw, k, d, p)
        field_unclamped = apply_homography(undistorted, h_img_to_field)
        field_clamped = clamp_field(field_unclamped)

        for track, undist, xy_unclamped, xy_clamped in zip(
            batch_tracks, undistorted, field_unclamped, field_clamped
        ):
            person_count += 1
            if not np.all(np.isfinite(xy_unclamped)):
                track["field_xy_m"] = None
                track["field_xy_m_unclamped"] = None
                track["projection_quality"] = "unsupported"
                track["projection_support_score"] = 0.0
                nonfinite_count += 1
                continue

            dx = float(xy_clamped[0] - xy_unclamped[0])
            dy = float(xy_clamped[1] - xy_unclamped[1])
            clamp_distance = float((dx * dx + dy * dy) ** 0.5)
            if clamp_distance > 1e-6:
                clamp_count += 1
                clamp_distances.append(clamp_distance)
                local_id = int(track.get("local_track_id", -1))
                clamp_by_track[local_id] += 1
                sides: list[str] = []
                if float(xy_unclamped[0]) < 0.0:
                    sides.append("x_lt_0")
                if float(xy_unclamped[0]) > FIELD.length_m:
                    sides.append("x_gt_length")
                if float(xy_unclamped[1]) < 0.0:
                    sides.append("w_lt_0")
                if float(xy_unclamped[1]) > FIELD.width_m:
                    sides.append("w_gt_width")
                for side in sides:
                    clamp_side_counts[side] += 1
                if len(clamp_examples) < 20:
                    clamp_examples.append(
                        {
                            "local_track_id": local_id,
                            "bottom_center_px": track.get("bottom_center_px"),
                            "field_xy_m_unclamped": [float(xy_unclamped[0]), float(xy_unclamped[1])],
                            "field_xy_m": [float(xy_clamped[0]), float(xy_clamped[1])],
                            "sides": sides,
                        }
                    )

            x = float(xy_clamped[0])
            y = float(xy_clamped[1])
            xu = float(xy_unclamped[0])
            yu = float(xy_unclamped[1])
            all_x.append(x)
            all_y.append(y)
            unclamped_x.append(xu)
            unclamped_y.append(yu)

            if y < 5.0:
                depth_bands["W_0_5"] += 1
            elif y < 10.0:
                depth_bands["W_5_10"] += 1
            elif y < 18.0:
                depth_bands["W_10_18"] += 1
            elif y < 23.0:
                depth_bands["W_18_23"] += 1
            else:
                depth_bands["W_23_27_75"] += 1

            track["field_xy_m_unclamped"] = [xu, yu]
            track["field_xy_m"] = [x, y]
            track["projection_input_px"] = [float(track["bottom_center_px"][0]), float(track["bottom_center_px"][1])]
            track["projection_undistorted_px"] = [float(undist[0]), float(undist[1])]
            track["projection_quality"] = PROJECTION_QUALITY_EXACT
            track["projection_support_score"] = 1.0
            track["inside_anchor_hull"] = True
            track["distance_to_anchor_hull_px"] = None
            track["below_anchor_band_px"] = None
            track["candidate_projection_source"] = str(calibration_path.relative_to(REPO))

    summary = {
        "camera": camera_label,
        "person_projection_count": int(person_count),
        "nonfinite_projection_count": int(nonfinite_count),
        "clamped_count": int(clamp_count),
        "clamped_pct": rounded(100.0 * clamp_count / max(person_count, 1)),
        "clamp_side_counts": dict(sorted(clamp_side_counts.items())),
        "top_clamped_local_track_ids": [
            {"local_track_id": int(local_id), "count": int(count)}
            for local_id, count in clamp_by_track.most_common(12)
        ],
        "clamp_examples": clamp_examples,
        "clamp_distance_m": describe(clamp_distances),
        "x_distribution_m": describe(all_x),
        "y_distribution_m": describe(all_y),
        "unclamped_x_distribution_m": describe(unclamped_x),
        "unclamped_y_distribution_m": describe(unclamped_y),
        "depth_band_counts": dict(sorted(depth_bands.items())),
        "depth_band_pct": {
            key: rounded(100.0 * value / max(person_count, 1))
            for key, value in sorted(depth_bands.items())
        },
        "calibration_fit_mean_error_m": calibration.get("full_point_mean_error_m"),
        "calibration_fit_max_error_m": calibration.get("full_point_max_error_m"),
        "coordinate_space": calibration.get("coordinate_space"),
    }
    return projected, summary


def write_global_track_map_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "global_player_id",
        "left_track_id",
        "left_frames",
        "right_track_id",
        "right_frames",
        "match_count",
        "median_distance_m",
        "camera_support",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def association_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    support_counts = Counter(str(row["camera_support"]) for row in rows)
    both = [row for row in rows if row["camera_support"] == "both"]
    med_distances = [float(row["median_distance_m"]) for row in both if row.get("median_distance_m") is not None]
    match_counts = [int(row["match_count"]) for row in both]
    return {
        "global_rows": len(rows),
        "support_counts": dict(sorted(support_counts.items())),
        "both_camera_matches": len(both),
        "both_camera_match_distance_m": describe(med_distances),
        "both_camera_match_counts": describe([float(x) for x in match_counts], ndigits=2),
        "worst_both_camera_pairs_by_median_distance": sorted(
            [
                {
                    "global_player_id": int(row["global_player_id"]),
                    "left_track_id": row.get("left_track_id"),
                    "right_track_id": row.get("right_track_id"),
                    "match_count": int(row.get("match_count") or 0),
                    "median_distance_m": rounded(float(row["median_distance_m"])),
                }
                for row in both
                if row.get("median_distance_m") is not None
            ],
            key=lambda row: float(row["median_distance_m"]),
            reverse=True,
        )[:12],
    }


def collect_tracks_by_frame(detections: dict[str, Any]) -> list[list[dict[str, Any]]]:
    out: list[list[dict[str, Any]]] = []
    for frame in detections.get("frames", []):
        tracks = []
        for track in frame.get("tracks", []):
            if track.get("class_name") != "person":
                continue
            if int(track.get("local_track_id", -1)) < 0:
                continue
            xy = track.get("field_xy_m")
            if not xy:
                continue
            tracks.append(track)
        out.append(tracks)
    return out


def greedy_cross_camera_summary(
    left: dict[str, Any],
    right: dict[str, Any],
    aligned_frames: int,
    max_distance_m: float = 3.0,
) -> dict[str, Any]:
    left_by_frame = collect_tracks_by_frame(left)
    right_by_frame = collect_tracks_by_frame(right)

    distances: list[float] = []
    frame_medians: list[float] = []
    match_counts: list[int] = []
    for idx in range(aligned_frames):
        lt = left_by_frame[idx]
        rt = right_by_frame[idx]
        candidates: list[tuple[float, int, int]] = []
        for li, l in enumerate(lt):
            lxy = np.asarray(l["field_xy_m"], dtype=np.float64)
            for ri, r in enumerate(rt):
                rxy = np.asarray(r["field_xy_m"], dtype=np.float64)
                dist = float(np.linalg.norm(lxy - rxy))
                if dist <= max_distance_m:
                    candidates.append((dist, li, ri))
        candidates.sort()
        used_l: set[int] = set()
        used_r: set[int] = set()
        frame_distances: list[float] = []
        for dist, li, ri in candidates:
            if li in used_l or ri in used_r:
                continue
            used_l.add(li)
            used_r.add(ri)
            distances.append(dist)
            frame_distances.append(dist)
        match_counts.append(len(frame_distances))
        if frame_distances:
            frame_medians.append(float(np.median(frame_distances)))

    return {
        "max_distance_m": float(max_distance_m),
        "matched_observations": int(len(distances)),
        "distance_m": describe(distances),
        "pct_over_1m": rounded(100.0 * sum(1 for d in distances if d > 1.0) / max(len(distances), 1)),
        "pct_over_2m": rounded(100.0 * sum(1 for d in distances if d > 2.0) / max(len(distances), 1)),
        "frame_match_counts": describe([float(x) for x in match_counts], ndigits=2),
        "frame_median_distance_m": describe(frame_medians),
    }


def temporal_jump_summary(detections: dict[str, Any], camera: str) -> dict[str, Any]:
    by_track: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    for frame in detections.get("frames", []):
        frame_idx = int(frame.get("frame_index", len(by_track)))
        for track in frame.get("tracks", []):
            if track.get("class_name") != "person":
                continue
            local_id = int(track.get("local_track_id", -1))
            if local_id < 0:
                continue
            xy = track.get("field_xy_m")
            if not xy:
                continue
            by_track[local_id].append((frame_idx, np.asarray(xy, dtype=np.float64)))

    same_next_steps: list[float] = []
    all_steps: list[float] = []
    large_events: list[dict[str, Any]] = []
    for local_id, rows in by_track.items():
        rows.sort(key=lambda row: row[0])
        for (f0, xy0), (f1, xy1) in zip(rows, rows[1:]):
            gap = int(f1 - f0)
            if gap <= 0:
                continue
            dist = float(np.linalg.norm(xy1 - xy0))
            all_steps.append(dist)
            if gap == 1:
                same_next_steps.append(dist)
                if dist >= 1.5 and len(large_events) < 50:
                    large_events.append(
                        {
                            "camera": camera,
                            "local_track_id": int(local_id),
                            "from_frame": int(f0),
                            "to_frame": int(f1),
                            "step_m": rounded(dist),
                            "from_xy_m": [rounded(float(xy0[0])), rounded(float(xy0[1]))],
                            "to_xy_m": [rounded(float(xy1[0])), rounded(float(xy1[1]))],
                        }
                    )

    return {
        "camera": camera,
        "tracks_seen": int(len(by_track)),
        "consecutive_1frame_step_m": describe(same_next_steps),
        "all_observed_step_m": describe(all_steps),
        "consecutive_steps_over_0_6m": int(sum(1 for x in same_next_steps if x > 0.6)),
        "consecutive_steps_over_1_5m": int(sum(1 for x in same_next_steps if x > 1.5)),
        "consecutive_steps_over_5m": int(sum(1 for x in same_next_steps if x > 5.0)),
        "largest_consecutive_jump_events_sample": sorted(
            large_events,
            key=lambda row: float(row["step_m"]),
            reverse=True,
        )[:20],
    }


def l7_probe(left: dict[str, Any], frame_idx: int = 1222, local_id: int = 7) -> dict[str, Any]:
    frame = left["frames"][frame_idx]
    for track in frame.get("tracks", []):
        if track.get("class_name") == "person" and int(track.get("local_track_id", -1)) == local_id:
            return {
                "frame_index": frame_idx,
                "local_track_id": local_id,
                "bbox_xyxy": track.get("bbox_xyxy"),
                "bottom_center_px": track.get("bottom_center_px"),
                "field_xy_m": track.get("field_xy_m"),
                "field_xy_m_unclamped": track.get("field_xy_m_unclamped"),
                "expected_user_note": "User expected this player to be roughly in W=0..5 band.",
                "inside_expected_W_0_5": bool(track.get("field_xy_m") and 0.0 <= float(track["field_xy_m"][1]) <= 5.0),
            }
    return {"frame_index": frame_idx, "local_track_id": local_id, "found": False}


def extract_video_frames(video_path: Path, frame_indices: list[int], out_prefix: str) -> list[str]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    written: list[str] = []
    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        if not ok:
            continue
        out_path = OUT_DIR / f"{out_prefix}_frame_{frame_idx:04d}.png"
        cv2.imwrite(str(out_path), frame)
        written.append(str(out_path.relative_to(REPO)))
    cap.release()
    return written


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    missing = [str(path) for path in INPUTS.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))

    left_raw = read_json(INPUTS["left_detections"])
    right_raw = read_json(INPUTS["right_detections"])
    run_manifest = read_json(INPUTS["run_manifest"])

    left_projected, left_projection = project_detections(
        left_raw,
        INPUTS["left_candidate_calibration"],
        INPUTS["intrinsics"],
        "left_camera",
        "left",
    )
    right_projected, right_projection = project_detections(
        right_raw,
        INPUTS["right_candidate_calibration"],
        INPUTS["intrinsics"],
        "right_camera",
        "right",
    )
    annotate_on_field_player_candidates(
        left_projected,
        FIELD,
        max_clamp_distance_m=ACTIVE_FILTER_MAX_CLAMP_DISTANCE_M,
        max_track_off_field_pct=ACTIVE_FILTER_MAX_TRACK_OFF_FIELD_PCT,
        min_track_frames=ACTIVE_FILTER_MIN_TRACK_FRAMES,
    )
    annotate_on_field_player_candidates(
        right_projected,
        FIELD,
        max_clamp_distance_m=ACTIVE_FILTER_MAX_CLAMP_DISTANCE_M,
        max_track_off_field_pct=ACTIVE_FILTER_MAX_TRACK_OFF_FIELD_PCT,
        min_track_frames=ACTIVE_FILTER_MIN_TRACK_FRAMES,
    )
    active_filter_summary = summarize_on_field_player_candidates(
        {"left": left_projected, "right": right_projected}
    )

    write_json(OUT_DIR / "detections_left_candidate_projected.json", left_projected)
    write_json(OUT_DIR / "detections_right_candidate_projected.json", right_projected)

    alignment = build_alignment_plan(
        left_frame_count=len(left_projected["frames"]),
        right_frame_count=len(right_projected["frames"]),
        right_offset_frames=int(run_manifest.get("alignment", {}).get("right_offset_frames", 0)),
    )
    assoc = associate_global_tracks(
        left_projected,
        right_projected,
        alignment,
        distance_threshold_m=DISTANCE_THRESHOLD_M,
        min_matches=MIN_MATCHES,
    )
    write_json(OUT_DIR / "global_tracks_timeline_candidate.json", assoc["timeline"])
    write_json(OUT_DIR / "global_track_map_candidate.json", assoc["global_track_map"])
    write_global_track_map_csv(assoc["global_track_map"], OUT_DIR / "global_track_map_candidate.csv")

    camera_rmse = {
        "left": float(left_projection["calibration_fit_mean_error_m"]),
        "right": float(right_projection["calibration_fit_mean_error_m"]),
    }
    field_map = build_field_map_timeline(
        assoc["timeline"],
        camera_rmse_m=camera_rmse,
        max_exact_fuse_distance_m=2.0,
        require_on_field_player=True,
    )
    polished = filter_field_map_timeline(
        field_map,
        allowed_qualities=(PROJECTION_QUALITY_EXACT,),
        allowed_trust_states=FIELD_MAP_POLISHED_TRUST_STATES,
    )
    write_json(OUT_DIR / "field_map_timeline_candidate.json", field_map)
    write_json(OUT_DIR / "field_map_timeline_candidate_polished.json", polished)

    field_map_video = OUT_DIR / "field_map_overlay_candidate_fresh_assoc.mp4"
    polished_video = OUT_DIR / "field_map_overlay_candidate_fresh_assoc_polished.mp4"
    export_meta = export_field_map_overlay(
        field_map,
        FIELD,
        field_map_video,
        fps=FPS,
        trail_frames=30,
        pixels_per_meter=28.0,
        allowed_projection_qualities=(PROJECTION_QUALITY_EXACT,),
        debug_annotations=True,
        pitch_style="claude_dark",
    )
    polished_export_meta = export_field_map_overlay(
        polished,
        FIELD,
        polished_video,
        fps=FPS,
        trail_frames=30,
        pixels_per_meter=28.0,
        allowed_projection_qualities=(PROJECTION_QUALITY_EXACT,),
        allowed_trust_states=FIELD_MAP_POLISHED_TRUST_STATES,
        display_hold_frames=4,
        display_fade_frames=8,
        display_max_speed_mps=11.0,
        bridgeable_trust_states=FIELD_MAP_POLISHED_TRUST_STATES,
        pitch_style="claude_dark",
    )
    review_combo_video = OUT_DIR / "review_combo_overlay_candidate_fresh_assoc.mp4"
    review_combo_meta = export_review_combo_overlay(
        left_video=INPUTS["left_video"],
        right_video=INPUTS["right_video"],
        field_map_video=field_map_video,
        left_detections=left_projected,
        right_detections=right_projected,
        alignment=alignment,
        out_path=review_combo_video,
        output_width=1280,
        top_row_height=360,
        minimap_height=540,
    )

    snapshots = extract_video_frames(field_map_video, [236, 900, 1222, 1500, 2100], "candidate_fresh_assoc")
    review_snapshots = extract_video_frames(review_combo_video, [236, 1222, 1500], "candidate_review_combo")
    polished_snapshots = extract_video_frames(polished_video, [236, 900, 1222, 1500, 2100], "candidate_polished")

    fusion = compute_fusion_stats(field_map)
    polished_fusion = compute_fusion_stats(polished)
    coverage = compute_render_coverage_stats(field_map)
    polished_coverage = compute_render_coverage_stats(polished)

    summary = {
        "created_by": "scripts/evaluate_game4_candidate_promotion.py",
        "inputs": {key: str(path.relative_to(REPO)) for key, path in INPUTS.items()},
        "settings": {
            "field": FIELD.to_dict(),
            "fps": FPS,
            "assoc_distance_threshold_m": DISTANCE_THRESHOLD_M,
            "assoc_min_matches": MIN_MATCHES,
            "fusion_max_exact_fuse_distance_m": 2.0,
            "active_player_filter": {
                "enabled": True,
                "max_clamp_distance_m": ACTIVE_FILTER_MAX_CLAMP_DISTANCE_M,
                "max_track_off_field_pct": ACTIVE_FILTER_MAX_TRACK_OFF_FIELD_PCT,
                "min_track_frames": ACTIVE_FILTER_MIN_TRACK_FRAMES,
            },
        },
        "projection": {
            "left": left_projection,
            "right": right_projection,
        },
        "temporal_jumps": {
            "left": temporal_jump_summary(left_projected, "left"),
            "right": temporal_jump_summary(right_projected, "right"),
        },
        "active_player_filter_summary": active_filter_summary,
        "fresh_global_association": association_summary(assoc["global_track_map"]),
        "fresh_fusion_stats": fusion,
        "fresh_render_coverage": coverage,
        "polished_fusion_stats": polished_fusion,
        "polished_render_coverage": polished_coverage,
        "geometry_only_greedy_cross_camera": greedy_cross_camera_summary(
            left_projected,
            right_projected,
            alignment.aligned_frames,
            max_distance_m=3.0,
        ),
        "specific_probes": {
            "left_L7_frame_1222": l7_probe(left_projected, frame_idx=1222, local_id=7),
        },
        "exports": {
            "projected_left_detections": str((OUT_DIR / "detections_left_candidate_projected.json").relative_to(REPO)),
            "projected_right_detections": str((OUT_DIR / "detections_right_candidate_projected.json").relative_to(REPO)),
            "global_track_map_csv": str((OUT_DIR / "global_track_map_candidate.csv").relative_to(REPO)),
            "global_timeline": str((OUT_DIR / "global_tracks_timeline_candidate.json").relative_to(REPO)),
            "field_map_timeline": str((OUT_DIR / "field_map_timeline_candidate.json").relative_to(REPO)),
            "field_map_video": str(field_map_video.relative_to(REPO)),
            "field_map_video_export_meta": export_meta,
            "polished_field_map_video": str(polished_video.relative_to(REPO)),
            "polished_field_map_video_export_meta": polished_export_meta,
            "review_combo_video": str(review_combo_video.relative_to(REPO)),
            "review_combo_video_export_meta": review_combo_meta,
            "snapshots": snapshots,
            "review_snapshots": review_snapshots,
            "polished_snapshots": polished_snapshots,
        },
        "promotion_gate": promotion_gate(
            left_projection=left_projection,
            right_projection=right_projection,
            temporal_left=temporal_jump_summary(left_projected, "left"),
            temporal_right=temporal_jump_summary(right_projected, "right"),
            fusion=fusion,
            assoc_summary=association_summary(assoc["global_track_map"]),
        ),
        "baseline_run_manifest_stats": {
            "fusion_stats": run_manifest.get("fusion_stats"),
            "projection_support": run_manifest.get("projection_support"),
            "note": "Baseline agreement may look better because it was produced by the old calibration/global-ID stack; it is not a visual truth label.",
        },
    }
    write_json(OUT_DIR / "promotion_eval_summary.json", summary)
    write_report(summary, OUT_DIR / "promotion_eval_report.md")
    print(json.dumps(summary["promotion_gate"], indent=2))
    print(f"Wrote {OUT_DIR.relative_to(REPO)}")


def promotion_gate(
    *,
    left_projection: dict[str, Any],
    right_projection: dict[str, Any],
    temporal_left: dict[str, Any],
    temporal_right: dict[str, Any],
    fusion: dict[str, Any],
    assoc_summary: dict[str, Any],
) -> dict[str, Any]:
    failures: list[str] = []
    warnings: list[str] = []

    for side, proj in (("left", left_projection), ("right", right_projection)):
        if float(proj["calibration_fit_max_error_m"]) > 0.5:
            failures.append(f"{side} clicked-point max error exceeds 0.5 m")
        if float(proj["clamped_pct"]) > 2.0:
            failures.append(f"{side} projected detections clamp at {proj['clamped_pct']}% (>2%)")
        elif float(proj["clamped_pct"]) > 0.5:
            warnings.append(f"{side} projected detections clamp at {proj['clamped_pct']}%")

    for side, jumps in (("left", temporal_left), ("right", temporal_right)):
        over_5m = int(jumps["consecutive_steps_over_5m"])
        over_15m = int(jumps["consecutive_steps_over_1_5m"])
        if over_5m > 0:
            failures.append(f"{side} has {over_5m} same-track 1-frame jumps over 5 m")
        if over_15m > 20:
            warnings.append(f"{side} has {over_15m} same-track 1-frame jumps over 1.5 m")

    if fusion.get("median_agreement_distance_m") is None:
        failures.append("No dual-camera agreement distances were produced")
    else:
        if float(fusion["median_agreement_distance_m"]) > 0.8:
            failures.append(
                f"fresh fusion median agreement is {fusion['median_agreement_distance_m']} m (>0.8 m)"
            )
        if float(fusion["p90_agreement_distance_m"]) > 1.8:
            failures.append(
                f"fresh fusion p90 agreement is {fusion['p90_agreement_distance_m']} m (>1.8 m)"
            )
        elif float(fusion["p90_agreement_distance_m"]) > 1.2:
            warnings.append(
                f"fresh fusion p90 agreement is {fusion['p90_agreement_distance_m']} m"
            )

    support = assoc_summary.get("support_counts", {})
    both = int(support.get("both", 0))
    total = max(int(assoc_summary.get("global_rows", 0)), 1)
    if both / total < 0.25:
        warnings.append(f"Only {both}/{total} global rows have both-camera support")

    if failures:
        verdict = "do_not_promote"
    elif warnings:
        verdict = "promote_only_as_guarded_candidate"
    else:
        verdict = "promotion_candidate_passed_numeric_gate"

    return {
        "verdict": verdict,
        "failures": failures,
        "warnings": warnings,
        "critical_note": (
            "This gate evaluates player projection/global association from cached detections. "
            "Ball promotion still requires raw ball pixel caching or a fresh ball detection run; "
            "the previous ball overlay used an old-field to new-field correction map."
        ),
    }


def write_report(summary: dict[str, Any], path: Path) -> None:
    gate = summary["promotion_gate"]
    left_proj = summary["projection"]["left"]
    right_proj = summary["projection"]["right"]
    assoc = summary["fresh_global_association"]
    fusion = summary["fresh_fusion_stats"]
    greedy = summary["geometry_only_greedy_cross_camera"]
    l7 = summary["specific_probes"]["left_L7_frame_1222"]
    active_filter = summary.get("active_player_filter_summary", {})

    lines = [
        "# Game4 Candidate Promotion Evaluation",
        "",
        f"Verdict: **{gate['verdict']}**",
        "",
        "## Gate Findings",
    ]
    if gate["failures"]:
        lines.append("Failures:")
        lines.extend(f"- {item}" for item in gate["failures"])
    else:
        lines.append("Failures: none")
    if gate["warnings"]:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"- {item}" for item in gate["warnings"])
    else:
        lines.append("")
        lines.append("Warnings: none")

    lines.extend(
        [
            "",
            "## Calibration Fit And Clamp",
            f"- Left clicked-point mean/max error: {left_proj['calibration_fit_mean_error_m']:.3f} m / {left_proj['calibration_fit_max_error_m']:.3f} m",
            f"- Right clicked-point mean/max error: {right_proj['calibration_fit_mean_error_m']:.3f} m / {right_proj['calibration_fit_max_error_m']:.3f} m",
            f"- Left projected detection clamp: {left_proj['clamped_pct']}%",
            f"- Right projected detection clamp: {right_proj['clamped_pct']}%",
            f"- Left clamp sides/top IDs: {left_proj.get('clamp_side_counts')} / {left_proj.get('top_clamped_local_track_ids')}",
            f"- Right clamp sides/top IDs: {right_proj.get('clamp_side_counts')} / {right_proj.get('top_clamped_local_track_ids')}",
            f"- Left W-band pct: {left_proj['depth_band_pct']}",
            f"- Right W-band pct: {right_proj['depth_band_pct']}",
            "",
            "## Active Player Filter",
            f"- Settings: {summary['settings']['active_player_filter']}",
            f"- Summary: {active_filter}",
            "",
            "## Fresh Pipeline Association",
            f"- Global rows/support: {assoc['support_counts']}",
            f"- Both-camera match distance: {assoc['both_camera_match_distance_m']}",
            f"- Worst matched pairs: {assoc['worst_both_camera_pairs_by_median_distance'][:5]}",
            "",
            "## Fresh Fusion",
            f"- Fusion stats: median agreement {fusion.get('median_agreement_distance_m')} m, p90 {fusion.get('p90_agreement_distance_m')} m, best-by-weight disagreements {fusion.get('best_by_weight')}",
            f"- Decision counts: {fusion.get('decision_counts')}",
            "",
            "## Geometry-Only Cross-Camera Sanity",
            f"- Greedy nearest-neighbor matched observations: {greedy['matched_observations']}",
            f"- Greedy distance distribution: {greedy['distance_m']}",
            f"- Greedy >1m / >2m: {greedy['pct_over_1m']}% / {greedy['pct_over_2m']}%",
            "",
            "## L7 Probe",
            f"- Frame 1222 L7 projected field position: {l7.get('field_xy_m')}",
            f"- Inside user's expected W=0..5 band: {l7.get('inside_expected_W_0_5')}",
            "",
            "## Artifacts",
            f"- Summary JSON: `{summary['exports']['field_map_timeline']}` plus `output/game4_candidate_promotion_eval/promotion_eval_summary.json`",
            f"- Fresh field-map video: `{summary['exports']['field_map_video']}`",
            f"- Polished field-map video: `{summary['exports']['polished_field_map_video']}`",
            f"- Review combo video: `{summary['exports']['review_combo_video']}`",
            f"- Snapshots: {summary['exports']['snapshots']}",
            f"- Review snapshots: {summary['exports']['review_snapshots']}",
            "",
            f"Critical note: {gate['critical_note']}",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
