from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from .ball_tracking import annotate_ball_projection_metadata
from .calibrate_field import (
    load_calibration_points_payload,
    load_field_spec,
    solve_field_calibration,
)
from .metric_projection import (
    ImagePointTransform,
    build_projection_support_reference,
    make_image_point_transform,
    project_point_to_field,
    transform_point,
)


DEFAULT_OFFSETS = tuple(range(-5, 6))
HOTSPOT_RANGES = ((1496, 1547, 3), (2666, 2699, 3))
PRIMARY_QUOTAS = {
    "known_hotspot": 30,
    "reacquisition": 84,
    "gap_or_miss": 45,
    "geometry_risk": 48,
    "camera_disagreement": 40,
    "moderate_agreement": 32,
    "stable_normal": 40,
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _quantiles(values: Iterable[float]) -> dict[str, float | int | None]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"count": 0, "median": None, "p75": None, "p90": None, "p95": None}
    return {
        "count": int(array.size),
        "median": float(np.quantile(array, 0.50)),
        "p75": float(np.quantile(array, 0.75)),
        "p90": float(np.quantile(array, 0.90)),
        "p95": float(np.quantile(array, 0.95)),
    }


def _frame_map(frames: Sequence[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {int(frame["frame_index"]): frame for frame in frames}


def _direct_trusted(frame: dict[str, Any] | None, *, anchor: str = "center") -> bool:
    if not frame or not frame.get("ball_detected") or frame.get("source") != "detection":
        return False
    if frame.get("projection_quality") == "unsupported":
        return False
    if float(frame.get("projection_clamp_distance_m", 0.0) or 0.0) > 1e-6:
        return False
    xy = frame.get("ball_xy_m_unclamped" if anchor == "center" else "ball_xy_m_bottom_contact")
    return isinstance(xy, list) and len(xy) == 2 and all(np.isfinite(float(value)) for value in xy)


def _field_xy(frame: dict[str, Any], anchor: str) -> np.ndarray:
    key = "ball_xy_m_unclamped" if anchor == "center" else "ball_xy_m_bottom_contact"
    return np.asarray(frame[key], dtype=np.float64)


def enrich_bottom_contact_projection(
    tracks: dict[str, Any],
    homography_img_to_field: np.ndarray,
    image_transform: ImagePointTransform,
    *,
    field_length_m: float,
    field_width_m: float,
) -> dict[str, Any]:
    """Add a ground-contact proxy without replacing the canonical box-center projection."""
    homography = np.asarray(homography_img_to_field, dtype=np.float64)
    for frame in tracks.get("frames", []):
        bbox = frame.get("bbox_xyxy")
        center_field = frame.get("ball_xy_m_unclamped")
        if not frame.get("ball_detected") or not bbox or not center_field:
            continue
        x1, _, x2, y2 = [float(value) for value in bbox]
        bottom_input = transform_point(((x1 + x2) * 0.5, y2), image_transform)
        bottom_field = project_point_to_field(bottom_input, homography)
        bottom_array = np.asarray(bottom_field, dtype=np.float64)
        center_array = np.asarray(center_field, dtype=np.float64)
        frame["bottom_contact_raw_px"] = [(x1 + x2) * 0.5, y2]
        frame["bottom_contact_projection_input_px"] = [
            float(bottom_input[0]),
            float(bottom_input[1]),
        ]
        frame["ball_xy_m_bottom_contact"] = [float(bottom_field[0]), float(bottom_field[1])]
        frame["center_to_bottom_contact_delta_m"] = float(
            np.linalg.norm(bottom_array - center_array)
        )
        frame["bottom_contact_in_field"] = bool(
            0.0 <= bottom_field[0] <= float(field_length_m)
            and 0.0 <= bottom_field[1] <= float(field_width_m)
        )

        point = np.asarray(frame.get("projection_input_px"), dtype=np.float64)
        if point.shape == (2,):
            x_step = np.asarray(
                project_point_to_field((float(point[0] + 1.0), float(point[1])), homography)
            )
            y_step = np.asarray(
                project_point_to_field((float(point[0]), float(point[1] + 1.0)), homography)
            )
            frame["projection_metric_scale_m_per_px"] = float(
                max(np.linalg.norm(x_step - center_array), np.linalg.norm(y_step - center_array))
            )
    return tracks


def offset_sweep(
    left_frames: Sequence[dict[str, Any]],
    right_frames: Sequence[dict[str, Any]],
    *,
    offsets: Sequence[int] = DEFAULT_OFFSETS,
    anchor: str = "center",
) -> list[dict[str, Any]]:
    """Measure paired-camera disagreement for direct, supported ground candidates."""
    left = _frame_map(left_frames)
    right = _frame_map(right_frames)
    rows: list[dict[str, Any]] = []
    for offset in offsets:
        distances: list[float] = []
        thirds: list[list[float]] = [[], [], []]
        for frame_index, left_frame in left.items():
            right_frame = right.get(frame_index + int(offset))
            if not _direct_trusted(left_frame, anchor=anchor) or not _direct_trusted(
                right_frame, anchor=anchor
            ):
                continue
            if anchor == "bottom" and (
                not left_frame.get("bottom_contact_in_field")
                or not right_frame.get("bottom_contact_in_field")
            ):
                continue
            distance = float(
                np.linalg.norm(_field_xy(left_frame, anchor) - _field_xy(right_frame, anchor))
            )
            distances.append(distance)
            thirds[min(2, max(0, frame_index // 900))].append(distance)
        stats = _quantiles(distances)
        rows.append(
            {
                "offset_frames": int(offset),
                **stats,
                "within_0_5m_pct": float(
                    100.0 * sum(value <= 0.5 for value in distances) / max(len(distances), 1)
                ),
                "within_1_0m_pct": float(
                    100.0 * sum(value <= 1.0 for value in distances) / max(len(distances), 1)
                ),
                "within_1_5m_pct": float(
                    100.0 * sum(value <= 1.5 for value in distances) / max(len(distances), 1)
                ),
                "thirds": [_quantiles(values) for values in thirds],
            }
        )
    return rows


def player_offset_sweep(
    global_timeline: dict[str, Any], offsets: Sequence[int] = DEFAULT_OFFSETS
) -> list[dict[str, Any]]:
    by_camera: dict[str, dict[tuple[int, int], np.ndarray]] = {"left": {}, "right": {}}
    for aligned_frame in global_timeline.get("frames", []):
        for track in aligned_frame.get("tracks", []):
            camera = str(track.get("camera_id", ""))
            if camera not in by_camera:
                continue
            if track.get("projection_quality") == "unsupported":
                continue
            if float(track.get("projection_clamp_distance_m", 0.0) or 0.0) > 1e-6:
                continue
            key = (int(track.get("frame_index", -1)), int(track.get("global_player_id", -1)))
            by_camera[camera][key] = np.asarray(track["field_xy_m_unclamped"], dtype=np.float64)
    rows = []
    for offset in offsets:
        distances = []
        for (frame_index, global_id), left_xy in by_camera["left"].items():
            right_xy = by_camera["right"].get((frame_index + int(offset), global_id))
            if right_xy is not None:
                distances.append(float(np.linalg.norm(left_xy - right_xy)))
        rows.append({"offset_frames": int(offset), **_quantiles(distances)})
    return rows


def choose_diagnostic_offset(
    ball_sweep: Sequence[dict[str, Any]], player_sweep: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    usable = [
        row
        for row in ball_sweep
        if row.get("median") is not None and int(row["count"]) >= 100
    ]
    if not usable:
        return {"offset_frames": 0, "status": "insufficient_pairs"}
    best = min(
        usable,
        key=lambda row: float(row["median"]) + 0.25 * float(row.get("p90") or row["median"]),
    )
    player_best = min(
        (row for row in player_sweep if row.get("median") is not None),
        key=lambda row: float(row["median"]),
        default=None,
    )
    agrees = player_best is not None and abs(
        int(best["offset_frames"]) - int(player_best["offset_frames"])
    ) <= 1
    return {
        "offset_frames": int(best["offset_frames"]),
        "status": "diagnostic_only_external_sync_required",
        "ball_row": best,
        "player_best_offset_frames": (
            int(player_best["offset_frames"]) if player_best is not None else None
        ),
        "ball_player_offset_agreement_within_one_frame": bool(agrees),
    }


def _evenly_spaced(pool: Sequence[int], count: int, excluded: set[int]) -> list[int]:
    available = sorted(set(int(value) for value in pool) - excluded)
    if not available or count <= 0:
        return []
    take = min(int(count), len(available))
    indices = [
        min(len(available) - 1, ((2 * rank + 1) * len(available)) // (2 * take))
        for rank in range(take)
    ]
    return [available[index] for index in indices]


def _runs(values: Sequence[int]) -> list[list[int]]:
    ordered = sorted(set(int(value) for value in values))
    if not ordered:
        return []
    out = [[ordered[0]]]
    for value in ordered[1:]:
        if value == out[-1][-1] + 1:
            out[-1].append(value)
        else:
            out.append([value])
    return out


def select_stratified_frames(
    left_frames: Sequence[dict[str, Any]],
    right_frames: Sequence[dict[str, Any]],
    *,
    right_offset_frames: int,
    total_frames: int,
    target_count: int = 320,
) -> list[dict[str, Any]]:
    """Select deterministic, failure-heavy paired timestamps from raw camera tracks."""
    left = _frame_map(left_frames)
    right = _frame_map(right_frames)
    pools: dict[str, list[int]] = {name: [] for name in PRIMARY_QUOTAS}
    tags: dict[int, set[str]] = {index: set() for index in range(total_frames)}

    hotspot_frames: list[int] = []
    for start, end, step in HOTSPOT_RANGES:
        hotspot_frames.extend(range(start, min(end + 1, total_frames), step))
    pools["known_hotspot"] = hotspot_frames

    for frame_index in range(total_frames):
        left_frame = left.get(frame_index)
        right_frame = right.get(frame_index + int(right_offset_frames))
        left_detected = bool(left_frame and left_frame.get("ball_detected"))
        right_detected = bool(right_frame and right_frame.get("ball_detected"))
        left_trusted = _direct_trusted(left_frame)
        right_trusted = _direct_trusted(right_frame)

        if frame_index in hotspot_frames:
            tags[frame_index].add("known_hotspot")
        if (left_detected and not left_trusted) or (right_detected and not right_trusted):
            pools["geometry_risk"].append(frame_index)
            tags[frame_index].add("geometry_risk")
        if left_trusted and right_trusted:
            distance = float(
                np.linalg.norm(_field_xy(left_frame, "center") - _field_xy(right_frame, "center"))
            )
            if distance <= 0.5:
                pools["stable_normal"].append(frame_index)
                tags[frame_index].add("stable_normal")
            elif distance <= 1.5:
                pools["moderate_agreement"].append(frame_index)
                tags[frame_index].add("moderate_agreement")
            else:
                pools["camera_disagreement"].append(frame_index)
                tags[frame_index].add("camera_disagreement")
        if not left_detected or not right_detected:
            tags[frame_index].add("gap_or_miss")

    reacquire_anchors: list[int] = []
    for camera, frames, shift in (
        ("left", left, 0),
        ("right", right, -int(right_offset_frames)),
    ):
        del camera
        for frame_index, frame in frames.items():
            previous = frames.get(frame_index - 1)
            if (
                frame.get("ball_detected")
                and frame.get("source") == "detection"
                and previous
                and previous.get("ball_detected")
                and previous.get("source") == "prediction"
            ):
                reacquire_anchors.append(frame_index + shift)
    clustered_anchors: list[int] = []
    for anchor in sorted(set(reacquire_anchors)):
        if not clustered_anchors or anchor - clustered_anchors[-1] >= 15:
            clustered_anchors.append(anchor)
    for anchor in _evenly_spaced(clustered_anchors, 12, set()):
        for frame_index in range(max(0, anchor - 3), min(total_frames, anchor + 4)):
            pools["reacquisition"].append(frame_index)
            tags[frame_index].add("reacquisition")

    gap_states: dict[str, list[int]] = {"both_miss": [], "left_only": [], "right_only": []}
    for frame_index in range(total_frames):
        left_detected = bool(left.get(frame_index) and left[frame_index].get("ball_detected"))
        right_index = frame_index + int(right_offset_frames)
        right_detected = bool(right.get(right_index) and right[right_index].get("ball_detected"))
        if not left_detected and not right_detected:
            gap_states["both_miss"].append(frame_index)
        elif left_detected and not right_detected:
            gap_states["left_only"].append(frame_index)
        elif right_detected and not left_detected:
            gap_states["right_only"].append(frame_index)
    for state_values in gap_states.values():
        for run in sorted(_runs(state_values), key=lambda item: (-len(item), item[0]))[:3]:
            anchors = [run[0] - 1, run[0], run[len(run) // 2], run[-1], run[-1] + 1]
            for frame_index in anchors:
                if 0 <= frame_index < total_frames:
                    pools["gap_or_miss"].append(frame_index)
                    tags[frame_index].add("gap_or_miss")

    selected: list[tuple[int, str]] = []
    used: set[int] = set()
    for primary, quota in PRIMARY_QUOTAS.items():
        chosen = _evenly_spaced(pools[primary], quota, used)
        for frame_index in chosen:
            selected.append((frame_index, primary))
            used.add(frame_index)

    while len(selected) < min(target_count, total_frames):
        boundaries = [-1] + sorted(used) + [total_frames]
        gaps = [
            (
                boundaries[index + 1] - boundaries[index] - 1,
                boundaries[index],
                boundaries[index + 1],
            )
            for index in range(len(boundaries) - 1)
        ]
        length, lower, upper = max(gaps)
        if length <= 0:
            break
        frame_index = (lower + upper) // 2
        selected.append((frame_index, "temporal_backfill"))
        used.add(frame_index)

    selected.sort(key=lambda item: item[0])
    return [
        {
            "sample_id": f"game4_t{frame_index:06d}",
            "aligned_reference_frame_index": int(frame_index),
            "left_frame_index": int(frame_index),
            "right_frame_index": int(frame_index + int(right_offset_frames)),
            "primary_stratum": primary,
            "strata": sorted(tags.get(frame_index, set()) | {primary}),
        }
        for frame_index, primary in selected
    ]


def _measurement_sigma_m(frame: dict[str, Any]) -> float:
    score = float(frame.get("score", 0.0) or 0.0)
    scale = float(frame.get("projection_metric_scale_m_per_px", 0.1) or 0.1)
    pixel_sigma = 2.0 + 6.0 * max(0.0, 1.0 - score)
    sigma = max(0.08, pixel_sigma * max(scale, 0.01))
    if frame.get("projection_quality") == "degraded":
        sigma *= 1.75
    if frame.get("mode") == "reacquire":
        sigma *= 1.5
    return float(min(sigma, 10.0))


def _direct_confirmed(
    frames: dict[int, dict[str, Any]], frame_index: int, frame: dict[str, Any]
) -> bool:
    if not _direct_trusted(frame) or float(frame.get("score", 0.0) or 0.0) < 0.45:
        return False
    if frame.get("mode") != "reacquire":
        return True
    next_frame = frames.get(frame_index + 1)
    return bool(
        next_frame
        and _direct_trusted(next_frame)
        and next_frame.get("track_id") == frame.get("track_id")
    )


def _timeline_entry(
    frame_index: int,
    xy: np.ndarray,
    *,
    source: str,
    camera_id: str,
    uncertainty_m: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "aligned_frame_index": int(frame_index),
        "ball_detected": True,
        "ball_xy_m": [float(xy[0]), float(xy[1])],
        "source": source,
        "camera_id": camera_id,
    }
    if uncertainty_m is not None:
        entry["position_uncertainty_m"] = float(uncertainty_m)
    if extra:
        entry.update(extra)
    return entry


def confidence_winner_timeline(
    left_frames: Sequence[dict[str, Any]],
    right_frames: Sequence[dict[str, Any]],
    *,
    right_offset_frames: int,
    total_frames: int,
) -> list[dict[str, Any]]:
    left = _frame_map(left_frames)
    right = _frame_map(right_frames)
    timeline: list[dict[str, Any]] = []
    for frame_index in range(total_frames):
        candidates = [
            frame
            for frame in (left.get(frame_index), right.get(frame_index + right_offset_frames))
            if frame and frame.get("ball_detected")
        ]
        if not candidates:
            timeline.append({"aligned_frame_index": frame_index, "ball_detected": False})
            continue
        winner = max(candidates, key=lambda frame: float(frame.get("score", 0.0) or 0.0))
        timeline.append(
            _timeline_entry(
                frame_index,
                np.asarray(winner["ball_xy_m"], dtype=np.float64),
                source=str(winner.get("source", "detection")),
                camera_id=str(winner.get("camera_id", "unknown")),
                extra={
                    "track_id": winner.get("track_id"),
                    "projection_quality": winner.get("projection_quality"),
                    "projection_clamped": winner.get("projection_clamped"),
                },
            )
        )
    return timeline


def uncertainty_aware_timeline(
    left_frames: Sequence[dict[str, Any]],
    right_frames: Sequence[dict[str, Any]],
    *,
    right_offset_frames: int,
    total_frames: int,
    agreement_gate_m: float = 1.5,
    max_speed_mps: float = 35.0,
    fps: float = 30.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Diagnostic fusion that abstains instead of inventing an exact coordinate."""
    left = _frame_map(left_frames)
    right = _frame_map(right_frames)
    timeline: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    last_xy: np.ndarray | None = None
    last_frame_index: int | None = None

    for frame_index in range(total_frames):
        right_index = frame_index + int(right_offset_frames)
        observations = []
        for camera_id, frames, camera_frame_index in (
            ("left", left, frame_index),
            ("right", right, right_index),
        ):
            frame = frames.get(camera_frame_index)
            if frame and _direct_confirmed(frames, camera_frame_index, frame):
                observations.append(
                    {
                        "camera_id": camera_id,
                        "frame": frame,
                        "xy": _field_xy(frame, "center"),
                        "sigma": _measurement_sigma_m(frame),
                    }
                )

        chosen: dict[str, Any] | None = None
        if len(observations) == 2:
            distance = float(np.linalg.norm(observations[0]["xy"] - observations[1]["xy"]))
            if distance <= float(agreement_gate_m):
                weights = [1.0 / max(obs["sigma"] ** 2, 1e-6) for obs in observations]
                fused_xy = (
                    observations[0]["xy"] * weights[0] + observations[1]["xy"] * weights[1]
                ) / sum(weights)
                chosen = {
                    "xy": fused_xy,
                    "sigma": float(np.sqrt(1.0 / sum(weights))),
                    "camera_id": "stereo_ground_agreement",
                    "source": "uncertainty_weighted_fusion",
                    "extra": {
                        "camera_disagreement_m": distance,
                        "fusion_state": "dual_camera_agree",
                    },
                }
            else:
                reasons["ambiguous_camera_disagreement"] += 1
        elif len(observations) == 1:
            observation = observations[0]
            chosen = {
                "xy": observation["xy"],
                "sigma": observation["sigma"],
                "camera_id": observation["camera_id"],
                "source": "trusted_single_camera_detection",
                "extra": {"fusion_state": "single_camera_trusted"},
            }
        else:
            reasons["no_trusted_direct_measurement"] += 1

        if chosen is not None and last_xy is not None and last_frame_index is not None:
            elapsed_s = (frame_index - last_frame_index) / max(float(fps), 1e-6)
            speed_mps = float(np.linalg.norm(chosen["xy"] - last_xy) / max(elapsed_s, 1e-6))
            if speed_mps > float(max_speed_mps):
                reasons["rejected_temporal_innovation"] += 1
                chosen = None

        if chosen is None:
            timeline.append(
                {
                    "aligned_frame_index": frame_index,
                    "ball_detected": False,
                    "source": "position_uncertain",
                }
            )
            continue

        timeline.append(
            _timeline_entry(
                frame_index,
                chosen["xy"],
                source=chosen["source"],
                camera_id=chosen["camera_id"],
                uncertainty_m=chosen["sigma"],
                extra=chosen["extra"],
            )
        )
        last_xy = np.asarray(chosen["xy"], dtype=np.float64)
        last_frame_index = frame_index
    return timeline, dict(sorted(reasons.items()))


def timeline_summary(timeline: Sequence[dict[str, Any]], fps: float = 30.0) -> dict[str, Any]:
    detected = [frame for frame in timeline if frame.get("ball_detected")]
    adjacent_steps: list[float] = []
    reappearance_steps: list[float] = []
    previous: dict[str, Any] | None = None
    for frame in detected:
        if previous is not None:
            distance = float(
                np.linalg.norm(
                    np.asarray(frame["ball_xy_m"], dtype=np.float64)
                    - np.asarray(previous["ball_xy_m"], dtype=np.float64)
                )
            )
            gap = int(frame["aligned_frame_index"]) - int(previous["aligned_frame_index"])
            reappearance_steps.append(distance)
            if gap == 1:
                adjacent_steps.append(distance)
        previous = frame
    hotspot_counts = {}
    for start, end, _ in HOTSPOT_RANGES:
        hotspot_counts[f"frames_{start}_{end}"] = int(
            sum(
                frame.get("ball_detected", False)
                for frame in timeline[max(0, start) : min(len(timeline), end + 1)]
            )
        )
    return {
        "total_frames": int(len(timeline)),
        "detected_frames": int(len(detected)),
        "coverage_pct": float(100.0 * len(detected) / max(len(timeline), 1)),
        "source_counts": dict(Counter(str(frame.get("source")) for frame in detected)),
        "camera_counts": dict(Counter(str(frame.get("camera_id")) for frame in detected)),
        "adjacent_step_m": _quantiles(adjacent_steps),
        "reappearance_step_m": _quantiles(reappearance_steps),
        "adjacent_steps_gt_1m": int(sum(value > 1.0 for value in adjacent_steps)),
        "reappearance_steps_gt_3m": int(sum(value > 3.0 for value in reappearance_steps)),
        "hotspot_detected_frames": hotspot_counts,
        "fps": float(fps),
    }


def _tracks_to_coco(
    frames: Sequence[dict[str, Any]], selected_frame_indices: Sequence[int]
) -> dict[str, Any]:
    by_index = _frame_map(frames)
    images = []
    annotations = []
    for image_id, frame_index in enumerate(sorted(set(selected_frame_indices)), start=1):
        images.append({"id": image_id, "frame_index": int(frame_index)})
        frame = by_index.get(frame_index)
        bbox = frame.get("bbox_xyxy") if frame else None
        if not frame or not frame.get("ball_detected") or not bbox:
            continue
        x1, y1, x2, y2 = [float(value) for value in bbox]
        annotations.append(
            {
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                "score": float(frame.get("score", 0.0) or 0.0),
                "source": str(frame.get("source", "unknown")),
                "mode": str(frame.get("mode", "unknown")),
                "track_id": int(frame.get("track_id", -1)),
            }
        )
    return {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "ball"}],
    }


def _draw_prediction(frame_bgr: np.ndarray, track: dict[str, Any] | None) -> np.ndarray:
    canvas = frame_bgr.copy()
    if not track or not track.get("ball_detected") or not track.get("bbox_xyxy"):
        return canvas
    trusted = _direct_trusted(track)
    color = (60, 220, 80) if trusted else (40, 60, 240)
    if track.get("source") == "prediction":
        color = (0, 190, 255)
    x1, y1, x2, y2 = [int(round(value)) for value in track["bbox_xyxy"]]
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
    center = track.get("center_px")
    if center:
        cv2.drawMarker(
            canvas,
            (int(round(center[0])), int(round(center[1]))),
            color,
            cv2.MARKER_CROSS,
            16,
            2,
        )
    label = (
        f"{track.get('source')} {float(track.get('score', 0.0)):.2f} "
        f"{track.get('projection_quality', 'n/a')}"
    )
    cv2.putText(
        canvas,
        label,
        (max(8, x1), max(24, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )
    return canvas


def _read_video_frame(cap: cv2.VideoCapture, frame_index: int, path: Path) -> np.ndarray:
    if frame_index < 0 or not cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index)):
        raise ValueError(f"Could not seek frame {frame_index} in {path}")
    ok, frame = cap.read()
    if not ok or frame is None:
        raise ValueError(f"Could not read frame {frame_index} in {path}")
    return frame


def export_paired_review_frames(
    samples: Sequence[dict[str, Any]],
    *,
    left_video: Path,
    right_video: Path,
    left_frames: Sequence[dict[str, Any]],
    right_frames: Sequence[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    paired_dir = out_dir / "paired_frames"
    sheet_dir = out_dir / "contact_sheets"
    paired_dir.mkdir(parents=True, exist_ok=True)
    sheet_dir.mkdir(parents=True, exist_ok=True)
    left_map = _frame_map(left_frames)
    right_map = _frame_map(right_frames)
    left_cap = cv2.VideoCapture(str(left_video))
    right_cap = cv2.VideoCapture(str(right_video))
    if not left_cap.isOpened() or not right_cap.isOpened():
        raise FileNotFoundError(f"Could not open paired videos: {left_video}, {right_video}")
    exported: list[dict[str, Any]] = []
    thumbnails: dict[str, list[np.ndarray]] = {}
    try:
        for sample in samples:
            left_index = int(sample["left_frame_index"])
            right_index = int(sample["right_frame_index"])
            image_path = paired_dir / f"{sample['sample_id']}.jpg"
            stratum_thumbnails = thumbnails.setdefault(str(sample["primary_stratum"]), [])
            if image_path.exists():
                exported.append({**sample, "image_path": str(image_path)})
                if len(stratum_thumbnails) < 12:
                    existing = cv2.imread(str(image_path))
                    if existing is not None:
                        stratum_thumbnails.append(
                            cv2.resize(existing, (640, 222), interpolation=cv2.INTER_AREA)
                        )
                continue
            left_raw = _read_video_frame(left_cap, left_index, left_video)
            right_raw = _read_video_frame(right_cap, right_index, right_video)
            left_drawn = _draw_prediction(left_raw, left_map.get(left_index))
            right_drawn = _draw_prediction(right_raw, right_map.get(right_index))
            pane_size = (640, 360)
            left_pane = cv2.resize(left_drawn, pane_size, interpolation=cv2.INTER_AREA)
            right_pane = cv2.resize(right_drawn, pane_size, interpolation=cv2.INTER_AREA)
            composite = np.hstack([left_pane, right_pane])
            banner = np.full((84, composite.shape[1], 3), (24, 24, 24), dtype=np.uint8)
            lines = [
                (
                    f"{sample['sample_id']} | L{left_index} R{right_index} | "
                    f"{sample['primary_stratum']}"
                ),
                (
                    f"tags: {', '.join(sample['strata'])} | green=trusted, "
                    "red=geometry risk, amber=prediction"
                ),
            ]
            for line_index, text in enumerate(lines):
                cv2.putText(
                    banner,
                    text,
                    (14, 30 + line_index * 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.67,
                    (245, 245, 245),
                    2,
                    cv2.LINE_AA,
                )
            canvas = np.vstack([banner, composite])
            if not cv2.imwrite(str(image_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 91]):
                raise IOError(f"Could not write paired review frame: {image_path}")
            exported.append({**sample, "image_path": str(image_path)})
            if len(stratum_thumbnails) < 12:
                stratum_thumbnails.append(
                    cv2.resize(canvas, (640, 222), interpolation=cv2.INTER_AREA)
                )
    finally:
        left_cap.release()
        right_cap.release()

    sheets = {}
    for stratum, images in thumbnails.items():
        chosen = images[:12]
        blank = np.full_like(chosen[0], 24)
        while len(chosen) % 3:
            chosen.append(blank.copy())
        rows = [np.hstack(chosen[index : index + 3]) for index in range(0, len(chosen), 3)]
        sheet = np.vstack(rows)
        path = sheet_dir / f"{stratum}.jpg"
        cv2.imwrite(str(path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        sheets[stratum] = str(path)
    return {
        "paired_frame_count": int(len(exported)),
        "paired_frames_dir": str(paired_dir),
        "contact_sheets": sheets,
        "frames": exported,
    }


def bootstrap_accuracy_label_pack(
    samples: Sequence[dict[str, Any]],
    *,
    left_video: Path,
    right_video: Path,
    left_frames: Sequence[dict[str, Any]],
    right_frames: Sequence[dict[str, Any]],
    right_offset_frames: int,
    out_dir: Path,
) -> dict[str, Any]:
    labels_dir = out_dir / "gt_labels"
    adapters_dir = out_dir / "tracker_adapters"
    labels_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir.mkdir(parents=True, exist_ok=True)
    clip_payloads = []
    for camera, video, frames, index_key in (
        ("left", left_video, left_frames, "left_frame_index"),
        ("right", right_video, right_frames, "right_frame_index"),
    ):
        clip_id = f"game4_ball_accuracy_{camera}"
        frame_rows = []
        for sample in samples:
            frame_rows.append(
                {
                    "frame_index": int(sample[index_key]),
                    "sample_id": str(sample["sample_id"]),
                    "paired_reference_frame_index": int(sample["aligned_reference_frame_index"]),
                    "visibility": "todo",
                    "label_confidence": "todo",
                    "height_state": "todo",
                    "notes": f"{sample['primary_stratum']}; {', '.join(sample['strata'])}",
                }
            )
        gt_json = labels_dir / f"{clip_id}.gt.json"
        coco_json = adapters_dir / f"{clip_id}.coco.json"
        meta_json = adapters_dir / f"{clip_id}.meta.json"
        _json_dump(
            gt_json,
            {
                "clip_id": clip_id,
                "label": f"Game 4 ball accuracy {camera}",
                "video": str(video),
                "coordinate_space": "raw_video_px",
                "notes": (
                    "Label visibility and GT bbox. height_state remains todo until paired review."
                ),
                "frames": frame_rows,
            },
        )
        selected_indices = [int(sample[index_key]) for sample in samples]
        _json_dump(coco_json, _tracks_to_coco(frames, selected_indices))
        _json_dump(
            meta_json,
            {
                "input_video": str(video),
                "processed_frame_count": int(len(frames)),
                "fps": 30.0,
                "source": "integrated_game4_ball_tracks_adapter",
            },
        )
        clip_payloads.append(
            {
                "clip_id": clip_id,
                "label": f"Game 4 ball accuracy {camera}",
                "camera": camera,
                "scenario": "game4_stratified_accuracy",
                "input_video": str(video),
                "gt_json": str(gt_json),
                "coco_json": str(coco_json),
                "meta_json": str(meta_json),
            }
        )

    paired_payload = {
        "name": "game4_ball_accuracy_paired_v1",
        "coordinate_space": "raw_video_px",
        "right_offset_frames": int(right_offset_frames),
        "right_offset_status": "diagnostic_unverified",
        "height_state_values": ["todo", "grounded", "airborne", "unknown"],
        "correspondence_state_values": [
            "todo",
            "confirmed_same_ball",
            "uncertain",
            "not_applicable",
        ],
        "samples": [
            {
                **sample,
                "height_state": "todo",
                "correspondence_state": "todo",
                "surveyed_field_xy_m": None,
                "notes": "",
            }
            for sample in samples
        ],
    }
    paired_json = out_dir / "paired_samples.json"
    _json_dump(paired_json, paired_payload)
    manifest = {
        "name": "game4_ball_accuracy_v1",
        "benchmark_set": "game4_stratified_accuracy",
        "workspace_dir": str(out_dir),
        "right_offset_frames": int(right_offset_frames),
        "right_offset_status": "diagnostic_unverified",
        "paired_samples_json": str(paired_json),
        "clips": clip_payloads,
    }
    manifest_path = out_dir / "manifest.json"
    _json_dump(manifest_path, manifest)
    readme = f"""# Game 4 ball accuracy label pack

This pack contains {len(samples)} paired timestamps selected from raw per-camera tracks.

The camera offset `{right_offset_frames}` is diagnostic only. Do not promote it without an external sync event.

## Label per-camera visibility and boxes

```bash
cd /Users/adityanair/Dev/skillytics
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.serve_ball_track_v2_gt_labeler \\
  --manifest-json {manifest_path}
```

Then fill `height_state` and `correspondence_state` in `{paired_json}` during paired review.
Absolute metric accuracy still requires a surveyed static-ball validation capture.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return manifest


def _row_for_offset(rows: Sequence[dict[str, Any]], offset: int) -> dict[str, Any]:
    return next(row for row in rows if int(row["offset_frames"]) == int(offset))


def _draw_sync_dashboard(
    out_path: Path,
    *,
    center_rows: Sequence[dict[str, Any]],
    bottom_rows: Sequence[dict[str, Any]],
    player_rows: Sequence[dict[str, Any]],
    selected_offset: int,
) -> None:
    canvas = np.full((820, 1600, 3), (24, 27, 31), dtype=np.uint8)
    cv2.putText(
        canvas,
        "Game 4 synchronization diagnostic",
        (55, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.25,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    plot_x, plot_y, plot_w, plot_h = 100, 120, 900, 600
    cv2.rectangle(canvas, (plot_x, plot_y), (plot_x + plot_w, plot_y + plot_h), (70, 75, 82), 1)
    offsets = [int(row["offset_frames"]) for row in center_rows]
    max_value = max(
        float(row.get("p90") or 0.0)
        for rows in (center_rows, bottom_rows, player_rows)
        for row in rows
    )
    max_value = max(1.0, min(max_value, 4.0))

    def point(offset: int, value: float) -> tuple[int, int]:
        normalized_x = (offset - min(offsets)) / max(max(offsets) - min(offsets), 1)
        x = plot_x + int(round(normalized_x * plot_w))
        y = plot_y + plot_h - int(round(min(value, max_value) / max_value * plot_h))
        return x, y

    series = [
        ("ball center median", center_rows, "median", (80, 220, 100)),
        ("ball center p90", center_rows, "p90", (70, 170, 255)),
        ("ball bottom median", bottom_rows, "median", (230, 190, 70)),
        ("player median", player_rows, "median", (210, 100, 210)),
    ]
    for label_index, (label, rows, key, color) in enumerate(series):
        points = [
            point(int(row["offset_frames"]), float(row.get(key) or 0.0))
            for row in rows
        ]
        for first, second in zip(points, points[1:]):
            cv2.line(canvas, first, second, color, 3, cv2.LINE_AA)
        cv2.putText(
            canvas,
            label,
            (1060, 180 + label_index * 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
            cv2.LINE_AA,
        )
    for offset in offsets:
        x, _ = point(offset, 0.0)
        cv2.putText(
            canvas,
            str(offset),
            (x - 10, plot_y + plot_h + 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
    selected_x, _ = point(selected_offset, 0.0)
    cv2.line(
        canvas,
        (selected_x, plot_y),
        (selected_x, plot_y + plot_h),
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"diagnostic candidate: {selected_offset:+d} frames",
        (1050, 450),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "External sync event still required",
        (1050, 495),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (80, 190, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_path), canvas)


def run_accuracy_audit(
    *,
    run_dir: Path,
    left_video: Path,
    right_video: Path,
    calibration_points: Path,
    field_spec_path: Path,
    intrinsics_path: Path,
    global_timeline_path: Path,
    out_dir: Path,
    target_samples: int = 320,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    calibration_payload = load_calibration_points_payload(calibration_points)
    field_spec = load_field_spec(field_spec_path)
    calibration = solve_field_calibration(calibration_points, field_spec_path)
    intrinsics_payload = _load_json(intrinsics_path)
    camera_intrinsics = intrinsics_payload.get("cameras", intrinsics_payload)
    image_transforms = {
        camera_key: make_image_point_transform("fisheye", camera_intrinsics[camera_key])
        for camera_key in ("left_camera", "right_camera")
    }
    support = build_projection_support_reference(
        calibration_payload,
        undistort_mode="fisheye",
        image_point_transforms_by_camera=image_transforms,
    )

    tracks_by_camera: dict[str, dict[str, Any]] = {}
    for short, camera_key in (("left", "left_camera"), ("right", "right_camera")):
        tracks = _load_json(run_dir / f"ball_tracks_{short}.json")
        homography = np.asarray(
            calibration[camera_key]["homography_img_to_field"], dtype=np.float64
        )
        annotate_ball_projection_metadata(
            tracks,
            homography,
            field_spec,
            support.get(camera_key),
        )
        enrich_bottom_contact_projection(
            tracks,
            homography,
            image_transforms[camera_key],
            field_length_m=field_spec.length_m,
            field_width_m=field_spec.width_m,
        )
        tracks_by_camera[short] = tracks
        _json_dump(out_dir / f"ball_tracks_{short}_accuracy_enriched.json", tracks)

    left_frames = tracks_by_camera["left"]["frames"]
    right_frames = tracks_by_camera["right"]["frames"]
    total_frames = min(len(left_frames), len(right_frames))
    center_sweep = offset_sweep(left_frames, right_frames, anchor="center")
    bottom_sweep = offset_sweep(left_frames, right_frames, anchor="bottom")
    global_timeline = _load_json(global_timeline_path)
    player_sweep = player_offset_sweep(global_timeline)
    offset_decision = choose_diagnostic_offset(center_sweep, player_sweep)
    diagnostic_offset = int(offset_decision["offset_frames"])

    baseline = confidence_winner_timeline(
        left_frames,
        right_frames,
        right_offset_frames=0,
        total_frames=total_frames,
    )
    offset_only = confidence_winner_timeline(
        left_frames,
        right_frames,
        right_offset_frames=diagnostic_offset,
        total_frames=total_frames,
    )
    uncertainty_timeline, rejection_reasons = uncertainty_aware_timeline(
        left_frames,
        right_frames,
        right_offset_frames=diagnostic_offset,
        total_frames=total_frames,
    )
    timelines = {
        "confidence_winner_offset_0": baseline,
        "confidence_winner_diagnostic_offset": offset_only,
        "uncertainty_aware_abstaining": uncertainty_timeline,
    }
    for name, timeline in timelines.items():
        _json_dump(out_dir / f"ball_timeline_{name}.json", timeline)

    samples = select_stratified_frames(
        left_frames,
        right_frames,
        right_offset_frames=diagnostic_offset,
        total_frames=total_frames,
        target_count=target_samples,
    )
    label_pack_dir = out_dir / "game4_ball_accuracy_v1"
    manifest = bootstrap_accuracy_label_pack(
        samples,
        left_video=left_video,
        right_video=right_video,
        left_frames=left_frames,
        right_frames=right_frames,
        right_offset_frames=diagnostic_offset,
        out_dir=label_pack_dir,
    )
    review_exports = export_paired_review_frames(
        samples,
        left_video=left_video,
        right_video=right_video,
        left_frames=left_frames,
        right_frames=right_frames,
        out_dir=label_pack_dir,
    )

    center_row = _row_for_offset(center_sweep, diagnostic_offset)
    bottom_row = _row_for_offset(bottom_sweep, diagnostic_offset)
    center_to_bottom = {
        camera: _quantiles(
            float(frame["center_to_bottom_contact_delta_m"])
            for frame in tracks_by_camera[camera]["frames"]
            if frame.get("center_to_bottom_contact_delta_m") is not None
        )
        for camera in ("left", "right")
    }
    report = {
        "inputs": {
            "run_dir": str(run_dir),
            "left_video": str(left_video),
            "right_video": str(right_video),
            "calibration_points": str(calibration_points),
            "field_spec": str(field_spec_path),
            "intrinsics": str(intrinsics_path),
            "global_timeline": str(global_timeline_path),
        },
        "coordinate_space_contract": {
            "raw_detection_space": "raw_video_px",
            "projection_space": str(calibration_payload.get("coordinate_space")),
            "detection_transform": "fisheye",
        },
        "synchronization": {
            "ball_center_offset_sweep": center_sweep,
            "ball_bottom_contact_offset_sweep": bottom_sweep,
            "player_offset_sweep": player_sweep,
            "decision": offset_decision,
        },
        "projection_anchor": {
            "diagnostic_offset_frames": diagnostic_offset,
            "center_cross_camera": center_row,
            "bottom_contact_cross_camera": bottom_row,
            "center_to_bottom_contact_delta_m": center_to_bottom,
            "decision": "BLOCKED_GT: camera agreement cannot choose a physically correct anchor",
        },
        "fusion_ab": {
            "variants": {
                name: timeline_summary(timeline)
                for name, timeline in timelines.items()
            },
            "uncertainty_rejection_reasons": rejection_reasons,
            "decision": "EXPERIMENT_ONLY: score against completed GT before production use",
        },
        "accuracy_pack": {
            "manifest": str(label_pack_dir / "manifest.json"),
            "paired_samples": str(label_pack_dir / "paired_samples.json"),
            "sample_count": int(len(samples)),
            "primary_strata": dict(Counter(sample["primary_stratum"] for sample in samples)),
            "review_exports": review_exports,
        },
        "promotion_gates": {
            "label_pack_ready": "PASS",
            "sync_offset": "BLOCKED_EXTERNAL_SYNC_EVENT",
            "projection_anchor": "BLOCKED_GROUND_TRUTH",
            "fusion": "BLOCKED_GROUND_TRUTH",
            "absolute_metric_accuracy": "BLOCKED_SURVEYED_BALL_CAPTURE",
        },
        "label_pack_manifest": manifest,
    }
    _json_dump(out_dir / "accuracy_audit_report.json", report)
    _draw_sync_dashboard(
        out_dir / "synchronization_dashboard.png",
        center_rows=center_sweep,
        bottom_rows=bottom_sweep,
        player_rows=player_sweep,
        selected_offset=diagnostic_offset,
    )

    lines = [
        "# Game 4 ball accuracy audit",
        "",
        f"- Diagnostic right-camera offset: **{diagnostic_offset:+d} frames** (not promoted).",
        f"- Label pack: **{len(samples)} paired timestamps**.",
        (
            "- Center disagreement at candidate offset: median "
            f"{float(center_row['median']):.3f} m, p90 {float(center_row['p90']):.3f} m."
        ),
        (
            "- Bottom-contact disagreement: median "
            f"{float(bottom_row['median']):.3f} m, p90 {float(bottom_row['p90']):.3f} m."
        ),
        "",
        "## Fusion A/B",
        "",
    ]
    for name, metrics in report["fusion_ab"]["variants"].items():
        lines.append(
            f"- `{name}`: coverage {metrics['coverage_pct']:.2f}%, "
            f">3 m reappearances {metrics['reappearance_steps_gt_3m']}."
        )
    lines += [
        "",
        "## Decision",
        "",
        (
            "The adapter and diagnostic audit pass. Sync, anchor choice, fusion, and absolute "
            "metric accuracy remain blocked until the paired labels and surveyed-ball capture "
            "are complete."
        ),
        "",
        "## Label",
        "",
        "```bash",
        "cd /Users/adityanair/Dev/skillytics",
        (
            "PYTHONPATH=product_pipeline/src .vision/bin/python "
            "-m product_pipeline.serve_ball_track_v2_gt_labeler \\"
        ),
        f"  --manifest-json {label_pack_dir / 'manifest.json'}",
        "```",
    ]
    (out_dir / "accuracy_audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a label-ready Game 4 ball accuracy pack and diagnostic A/B audit."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--left-video", type=Path, required=True)
    parser.add_argument("--right-video", type=Path, required=True)
    parser.add_argument("--calibration-points", type=Path, required=True)
    parser.add_argument("--field-spec", type=Path, required=True)
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("--global-timeline", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-samples", type=int, default=320)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_accuracy_audit(
        run_dir=args.run_dir,
        left_video=args.left_video,
        right_video=args.right_video,
        calibration_points=args.calibration_points,
        field_spec_path=args.field_spec,
        intrinsics_path=args.intrinsics,
        global_timeline_path=args.global_timeline,
        out_dir=args.out_dir,
        target_samples=args.target_samples,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "report": str(args.out_dir / "accuracy_audit_report.json"),
                "promotion_gates": report["promotion_gates"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
