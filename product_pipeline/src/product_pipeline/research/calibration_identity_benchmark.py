"""Research-only calibration identity and generalization benchmarks.

This module keeps capture-channel identity, physical sensor identity, mount
position, and calibration reference identity separate.  It also provides a
small point+line calibration benchmark so alternative intrinsic assignments
can be compared by leave-one-out and holdout behaviour rather than only by
in-sample fit.

Nothing here is part of the shipped runtime calibration path.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

FIELD_LENGTH_M = 37.25
FIELD_WIDTH_M = 27.75


def _require_text(value: str, field_name: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field_name} must be non-empty")
    return text


@dataclass(frozen=True)
class CameraSessionMapping:
    """The identity and calibration roles for one capture channel."""

    capture_channel: str
    physical_sensor: str
    intrinsics_profile: str
    mount_position: str
    reference_calibration: str
    session_pose: str

    def __post_init__(self) -> None:
        for field_name in (
            "capture_channel",
            "physical_sensor",
            "intrinsics_profile",
            "mount_position",
            "reference_calibration",
            "session_pose",
        ):
            _require_text(getattr(self, field_name), field_name)

    def to_dict(self) -> dict[str, str]:
        return {
            "capture_channel": self.capture_channel,
            "physical_sensor": self.physical_sensor,
            "intrinsics_profile": self.intrinsics_profile,
            "mount_position": self.mount_position,
            "reference_calibration": self.reference_calibration,
            "session_pose": self.session_pose,
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "CameraSessionMapping":
        return cls(
            capture_channel=str(payload["capture_channel"]),
            physical_sensor=str(payload["physical_sensor"]),
            intrinsics_profile=str(payload["intrinsics_profile"]),
            mount_position=str(payload["mount_position"]),
            reference_calibration=str(payload["reference_calibration"]),
            session_pose=str(payload["session_pose"]),
        )


@dataclass(frozen=True)
class SessionMapping:
    """A validated mapping from capture channels to physical camera roles."""

    ground_id: str
    session_pose: str
    cameras: tuple[CameraSessionMapping, ...]

    def __post_init__(self) -> None:
        _require_text(self.ground_id, "ground_id")
        _require_text(self.session_pose, "session_pose")
        if not self.cameras:
            raise ValueError("cameras must contain at least one mapping")
        for attribute in ("capture_channel", "mount_position", "physical_sensor"):
            values = [getattr(camera, attribute) for camera in self.cameras]
            if len(values) != len(set(values)):
                raise ValueError(f"camera mappings must have unique {attribute} values")

    def camera(self, capture_channel: str) -> CameraSessionMapping:
        for camera in self.cameras:
            if camera.capture_channel == capture_channel:
                return camera
        raise KeyError(f"Unknown capture channel: {capture_channel}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ground_id": self.ground_id,
            "session_pose": self.session_pose,
            "cameras": [camera.to_dict() for camera in self.cameras],
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "SessionMapping":
        raw_cameras = payload.get("cameras")
        if not isinstance(raw_cameras, Sequence) or isinstance(raw_cameras, (str, bytes)):
            raise ValueError("cameras must be a sequence of mappings")
        return cls(
            ground_id=str(payload["ground_id"]),
            session_pose=str(payload["session_pose"]),
            cameras=tuple(CameraSessionMapping.from_mapping(item) for item in raw_cameras),
        )


@dataclass(frozen=True)
class ReferenceAssignmentDecision:
    """Result of the global one-to-one reference assignment search."""

    accepted: bool
    assignment: dict[str, str] | None
    reason: str
    total_score: float | None
    margin: float | None
    selected_scores: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "assignment": self.assignment,
            "reason": self.reason,
            "total_score": self.total_score,
            "margin": self.margin,
            "selected_scores": self.selected_scores,
        }


def select_reference_assignment(
    scores: Mapping[str, Mapping[str, float]],
    *,
    min_score: float = 0.5,
    min_margin: float = 0.1,
) -> ReferenceAssignmentDecision:
    """Select the best bijective reference assignment, failing closed.

    ``scores`` is keyed by capture channel and then reference identity.  The
    assignment is global: a locally strong match cannot claim a reference
    already assigned to another channel.
    """

    if not scores:
        raise ValueError("scores must contain at least one capture channel")
    channels = tuple(sorted(str(channel) for channel in scores))
    reference_sets = [set(str(reference) for reference in scores[channel]) for channel in channels]
    references = tuple(sorted(reference_sets[0]))
    if len(references) != len(channels) or any(current != set(references) for current in reference_sets):
        raise ValueError("scores must be a square matrix with the same references for every channel")
    if not 0.0 <= float(min_score):
        raise ValueError("min_score must be non-negative")
    if not 0.0 <= float(min_margin):
        raise ValueError("min_margin must be non-negative")

    candidates: list[tuple[float, dict[str, str]]] = []
    for permutation in itertools.permutations(references):
        assignment = dict(zip(channels, permutation))
        selected = [float(scores[channel][assignment[channel]]) for channel in channels]
        if not np.isfinite(selected).all():
            raise ValueError("scores must be finite")
        candidates.append((float(sum(selected)), assignment))
    candidates.sort(key=lambda item: item[0], reverse=True)
    best_total, best_assignment = candidates[0]
    second_total = candidates[1][0] if len(candidates) > 1 else None
    margin = float(best_total - second_total) if second_total is not None else float("inf")
    selected_scores = {channel: float(scores[channel][best_assignment[channel]]) for channel in channels}

    if min(selected_scores.values()) < float(min_score):
        return ReferenceAssignmentDecision(
            accepted=False,
            assignment=None,
            reason="selected_score_below_minimum",
            total_score=best_total,
            margin=margin,
            selected_scores=selected_scores,
        )
    if margin < float(min_margin):
        return ReferenceAssignmentDecision(
            accepted=False,
            assignment=None,
            reason="assignment_margin_too_small",
            total_score=best_total,
            margin=margin,
            selected_scores=selected_scores,
        )
    return ReferenceAssignmentDecision(
        accepted=True,
        assignment=best_assignment,
        reason="accepted",
        total_score=best_total,
        margin=margin,
        selected_scores=selected_scores,
    )


def _summary(values: Iterable[float], *, unit: str = "m") -> dict[str, Any]:
    data = np.asarray([float(value) for value in values], dtype=np.float64)
    if not len(data):
        return {
            "n": 0,
            f"mean_{unit}": None,
            f"median_{unit}": None,
            f"p90_{unit}": None,
            f"max_{unit}": None,
            f"rmse_{unit}": None,
        }
    return {
        "n": int(len(data)),
        f"mean_{unit}": float(np.mean(data)),
        f"median_{unit}": float(np.median(data)),
        f"p90_{unit}": float(np.percentile(data, 90)),
        f"max_{unit}": float(np.max(data)),
        f"rmse_{unit}": float(np.sqrt(np.mean(data * data))),
    }


def _normalise_homography(homography: np.ndarray) -> np.ndarray:
    matrix = np.asarray(homography, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("homography must be a finite 3x3 matrix")
    scale = float(matrix[2, 2])
    if abs(scale) < 1e-12:
        raise ValueError("homography has an unusable scale")
    return matrix / scale


def _undistort_points(points: Sequence[Sequence[float]], intrinsics: Mapping[str, Any]) -> np.ndarray:
    if not points:
        return np.zeros((0, 2), dtype=np.float64)
    required = ("fisheye_K", "fisheye_D", "newK_P")
    missing = [key for key in required if key not in intrinsics]
    if missing:
        raise ValueError(f"intrinsics missing {', '.join(missing)}")
    return cv2.fisheye.undistortPoints(
        np.asarray(points, dtype=np.float64).reshape(-1, 1, 2),
        np.asarray(intrinsics["fisheye_K"], dtype=np.float64),
        np.asarray(intrinsics["fisheye_D"], dtype=np.float64).reshape(4, 1),
        P=np.asarray(intrinsics["newK_P"], dtype=np.float64),
    ).reshape(-1, 2)


def _project(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(
        np.asarray(points, dtype=np.float32).reshape(-1, 1, 2),
        _normalise_homography(homography).astype(np.float32),
    ).reshape(-1, 2)


def _fit_line(points: np.ndarray) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if len(values) < 2:
        raise ValueError("at least two points are required to fit a line")
    centre = values.mean(axis=0)
    _, _, vt = np.linalg.svd(values - centre)
    a, b = vt[-1]
    return np.asarray([a, b, -(a * centre[0] + b * centre[1])], dtype=np.float64)


def _point_rows(
    field_x: float,
    field_y: float,
    image_x: float,
    image_y: float,
    *,
    image_width: float,
    image_height: float,
    field_length: float,
    field_width: float,
) -> list[list[float]]:
    image_scale = max(image_width, image_height) / 2.0
    world_scale = max(field_length, field_width) / 2.0
    image_norm = np.asarray(
        [
            [1.0 / image_scale, 0.0, -image_width / 2.0 / image_scale],
            [0.0, 1.0 / image_scale, -image_height / 2.0 / image_scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    world_norm = np.asarray(
        [
            [1.0 / world_scale, 0.0, -field_length / 2.0 / world_scale],
            [0.0, 1.0 / world_scale, -field_width / 2.0 / world_scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    field_point = world_norm @ np.asarray([field_x, field_y, 1.0], dtype=np.float64)
    image_point = image_norm @ np.asarray([image_x, image_y, 1.0], dtype=np.float64)
    field_point /= field_point[2]
    image_point /= image_point[2]
    x, y = field_point[:2]
    u, v = image_point[:2]
    return [
        [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v],
        [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u],
    ]


def _line_rows(
    field_line: Sequence[float],
    image_line: Sequence[float],
    *,
    image_width: float,
    image_height: float,
    field_length: float,
    field_width: float,
) -> list[list[float]]:
    image_scale = max(image_width, image_height) / 2.0
    world_scale = max(field_length, field_width) / 2.0
    image_norm = np.asarray(
        [
            [1.0 / image_scale, 0.0, -image_width / 2.0 / image_scale],
            [0.0, 1.0 / image_scale, -image_height / 2.0 / image_scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    world_norm = np.asarray(
        [
            [1.0 / world_scale, 0.0, -field_length / 2.0 / world_scale],
            [0.0, 1.0 / world_scale, -field_width / 2.0 / world_scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    image_coeff = np.linalg.inv(image_norm).T @ np.asarray(image_line, dtype=np.float64)
    field_coeff = np.linalg.inv(world_norm).T @ np.asarray(field_line, dtype=np.float64)
    a, b, c = image_coeff
    p, q, r = field_coeff
    row_a = [0.0] * 9
    row_b = [0.0] * 9
    row_a[1] += r * a
    row_a[4] += r * b
    row_a[7] += r * c
    row_a[2] -= q * a
    row_a[5] -= q * b
    row_a[8] -= q * c
    row_b[2] += p * a
    row_b[5] += p * b
    row_b[8] += p * c
    row_b[0] -= r * a
    row_b[3] -= r * b
    row_b[6] -= r * c
    return [row_a, row_b]


def solve_point_line_homography(
    clicks: Sequence[Mapping[str, Any]],
    intrinsics: Mapping[str, Any],
    *,
    excluded_indices: Iterable[int] = (),
    field_length_m: float = FIELD_LENGTH_M,
    field_width_m: float = FIELD_WIDTH_M,
) -> dict[str, Any]:
    """Solve an image-to-field homography from full points and line traces."""

    excluded = {int(index) for index in excluded_indices}
    image_size = intrinsics.get("image_size_px") or {}
    image_width = float(image_size.get("width_px", 1920.0))
    image_height = float(image_size.get("height_px", 1080.0))
    active = [
        (index, row)
        for index, row in enumerate(clicks)
        if index not in excluded and row.get("u") is not None and row.get("v") is not None
    ]
    full = [(index, row) for index, row in active if row.get("L") is not None and row.get("W") is not None]
    line_groups: dict[tuple[str, float], tuple[list[float], list[tuple[float, float]]]] = {}
    for _, row in active:
        field_x = row.get("L")
        field_y = row.get("W")
        if field_x is not None and field_y is not None:
            continue
        if field_x is not None:
            key = ("L", float(field_x))
            field_line = [1.0, 0.0, -float(field_x)]
        elif field_y is not None:
            key = ("W", float(field_y))
            field_line = [0.0, 1.0, -float(field_y)]
        else:
            continue
        if key not in line_groups:
            line_groups[key] = (field_line, [])
        line_groups[key][1].append((float(row["u"]), float(row["v"])))

    for _, row in full:
        field_x = float(row["L"])
        field_y = float(row["W"])
        if field_y in (0.0, float(field_width_m)):
            key = ("W", field_y)
            line_groups.setdefault(key, ([0.0, 1.0, -field_y], []))[1].append((float(row["u"]), float(row["v"])))
        if field_x in (0.0, float(field_length_m) / 2.0, float(field_length_m)):
            key = ("L", field_x)
            line_groups.setdefault(key, ([1.0, 0.0, -field_x], []))[1].append((float(row["u"]), float(row["v"])))

    full_raw = [(float(row["u"]), float(row["v"])) for _, row in full]
    full_undistorted = _undistort_points(full_raw, intrinsics)
    design_rows: list[list[float]] = []
    for (_, row), image_point in zip(full, full_undistorted):
        design_rows.extend(
            _point_rows(
                float(row["L"]),
                float(row["W"]),
                float(image_point[0]),
                float(image_point[1]),
                image_width=image_width,
                image_height=image_height,
                field_length=float(field_length_m),
                field_width=float(field_width_m),
            )
        )

    fitted_lines: dict[tuple[str, float], tuple[list[float], np.ndarray]] = {}
    for key, (field_line, raw_points) in line_groups.items():
        if len(raw_points) < 2:
            continue
        undistorted = _undistort_points(raw_points, intrinsics)
        image_line = _fit_line(undistorted)
        fitted_lines[key] = (field_line, undistorted)
        design_rows.extend(
            _line_rows(
                field_line,
                image_line,
                image_width=image_width,
                image_height=image_height,
                field_length=float(field_length_m),
                field_width=float(field_width_m),
            )
        )

    design = np.asarray(design_rows, dtype=np.float64)
    if len(design) < 8 or np.linalg.matrix_rank(design) < 8:
        raise ValueError("point+line observations do not constrain a homography")
    _, _, vt = np.linalg.svd(design)
    image_scale = max(image_width, image_height) / 2.0
    world_scale = max(float(field_length_m), float(field_width_m)) / 2.0
    image_norm = np.asarray(
        [
            [1.0 / image_scale, 0.0, -image_width / 2.0 / image_scale],
            [0.0, 1.0 / image_scale, -image_height / 2.0 / image_scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    world_norm = np.asarray(
        [
            [1.0 / world_scale, 0.0, -float(field_length_m) / 2.0 / world_scale],
            [0.0, 1.0 / world_scale, -float(field_width_m) / 2.0 / world_scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    field_to_image = np.linalg.inv(image_norm) @ vt[-1].reshape(3, 3) @ world_norm
    image_to_field = _normalise_homography(np.linalg.inv(field_to_image))

    full_errors: list[float] = []
    full_observations: list[dict[str, Any]] = []
    for (index, row), image_point in zip(full, full_undistorted):
        predicted = _project(np.asarray([image_point]), image_to_field)[0]
        error = float(np.hypot(predicted[0] - float(row["L"]), predicted[1] - float(row["W"])))
        full_errors.append(error)
        full_observations.append({"index": index, "error_m": error, "predicted": predicted.tolist()})

    line_errors: list[float] = []
    line_observations: list[dict[str, Any]] = []
    for (axis, value), (_, undistorted) in fitted_lines.items():
        predicted = _project(undistorted, image_to_field)
        observed = predicted[:, 0] if axis == "L" else predicted[:, 1]
        deviations = [float(abs(item - value)) for item in observed]
        line_errors.extend(deviations)
        line_observations.append({"axis": axis, "value": value, "n": len(deviations), "residuals_m": deviations})

    return {
        "homography_image_to_field": image_to_field,
        "active_click_count": len(active),
        "full_point_count": len(full),
        "line_group_count": len(fitted_lines),
        "full_observations": full_observations,
        "line_observations": line_observations,
        "in_sample": {
            "full_points": _summary(full_errors),
            "line_observations": _summary(line_errors),
        },
    }


def leave_one_out_full_point_validation(
    clicks: Sequence[Mapping[str, Any]],
    intrinsics: Mapping[str, Any],
    *,
    field_length_m: float = FIELD_LENGTH_M,
    field_width_m: float = FIELD_WIDTH_M,
) -> dict[str, Any]:
    """Refit once per full point and evaluate the held-out point."""

    full_indices = [
        index
        for index, row in enumerate(clicks)
        if row.get("u") is not None
        and row.get("v") is not None
        and row.get("L") is not None
        and row.get("W") is not None
    ]
    folds: list[dict[str, Any]] = []
    errors: list[float] = []
    for index in full_indices:
        row = clicks[index]
        try:
            result = solve_point_line_homography(
                clicks,
                intrinsics,
                excluded_indices=(index,),
                field_length_m=field_length_m,
                field_width_m=field_width_m,
            )
            undistorted = _undistort_points([(float(row["u"]), float(row["v"]))], intrinsics)
            predicted = _project(undistorted, result["homography_image_to_field"])[0]
            error = float(np.hypot(predicted[0] - float(row["L"]), predicted[1] - float(row["W"])))
            errors.append(error)
            folds.append({"held_out_index": index, "status": "success", "error_m": error})
        except (ValueError, np.linalg.LinAlgError) as exc:
            folds.append({"held_out_index": index, "status": "failed", "reason": str(exc)})
    return {
        "full_points": _summary(errors),
        "attempted": len(full_indices),
        "successful": len(errors),
        "folds": folds,
    }


def holdout_feasibility(
    clicks: Sequence[Mapping[str, Any]],
    intrinsics: Mapping[str, Any],
    *,
    holdout_sizes: Sequence[int] = (1, 2, 3, 4),
    max_combinations: int = 500,
    field_length_m: float = FIELD_LENGTH_M,
    field_width_m: float = FIELD_WIDTH_M,
) -> dict[str, Any]:
    """Measure the best and worst k-full-point holdout behaviour."""

    full_indices = [
        index
        for index, row in enumerate(clicks)
        if row.get("u") is not None
        and row.get("v") is not None
        and row.get("L") is not None
        and row.get("W") is not None
    ]
    report: dict[str, Any] = {}
    for requested_size in holdout_sizes:
        size = int(requested_size)
        if size <= 0:
            raise ValueError("holdout sizes must be positive")
        evaluation_limit = max(1, int(max_combinations))
        combinations = list(itertools.islice(itertools.combinations(full_indices, size), evaluation_limit))
        evaluations: list[dict[str, Any]] = []
        for held_out in combinations:
            try:
                result = solve_point_line_homography(
                    clicks,
                    intrinsics,
                    excluded_indices=held_out,
                    field_length_m=field_length_m,
                    field_width_m=field_width_m,
                )
                rows = [clicks[index] for index in held_out]
                undistorted = _undistort_points([(float(row["u"]), float(row["v"])) for row in rows], intrinsics)
                predicted = _project(undistorted, result["homography_image_to_field"])
                errors = [
                    float(np.hypot(point[0] - float(row["L"]), point[1] - float(row["W"])))
                    for row, point in zip(rows, predicted)
                ]
                evaluations.append(
                    {
                        "held_out_indices": list(held_out),
                        "status": "success",
                        "errors_m": errors,
                        "mean_m": float(np.mean(errors)),
                        "max_m": float(np.max(errors)),
                    }
                )
            except (ValueError, np.linalg.LinAlgError) as exc:
                evaluations.append({"held_out_indices": list(held_out), "status": "failed", "reason": str(exc)})
        successful = [item for item in evaluations if item["status"] == "success"]
        means = [float(item["mean_m"]) for item in successful]
        report[str(size)] = {
            "requested": math.comb(len(full_indices), size),
            "evaluated": len(evaluations),
            "successful": len(successful),
            "best_mean_m": float(min(means)) if means else None,
            "worst_mean_m": float(max(means)) if means else None,
            "best": min(successful, key=lambda item: item["mean_m"]) if successful else None,
            "evaluations": evaluations,
        }
    return report


def homography_projection_stability(
    homographies: Sequence[np.ndarray],
    raw_image_points: Sequence[Sequence[float]],
    intrinsics: Mapping[str, Any],
) -> dict[str, Any]:
    """Measure field-coordinate disagreement across candidate homographies."""

    if len(homographies) < 2:
        return {
            "homography_count": len(homographies),
            "probe_count": len(raw_image_points),
            "pair_count": 0,
            "pairwise_delta_m": _summary([]),
        }
    undistorted = _undistort_points(raw_image_points, intrinsics)
    projected = [_project(undistorted, homography) for homography in homographies]
    deltas: list[float] = []
    for left, right in itertools.combinations(projected, 2):
        deltas.extend(float(np.linalg.norm(a - b)) for a, b in zip(left, right))
    return {
        "homography_count": len(homographies),
        "probe_count": len(raw_image_points),
        "pair_count": len(list(itertools.combinations(homographies, 2))),
        "pairwise_delta_m": _summary(deltas),
    }


def benchmark_intrinsics_hypotheses(
    clicks: Sequence[Mapping[str, Any]],
    *,
    intrinsics_by_profile: Mapping[str, Mapping[str, Any]],
    hypotheses: Mapping[str, Mapping[str, str]],
    camera_ids: Sequence[str] | None = None,
    holdout_sizes: Sequence[int] = (1, 2, 3, 4),
    field_length_m: float = FIELD_LENGTH_M,
    field_width_m: float = FIELD_WIDTH_M,
) -> dict[str, Any]:
    """Benchmark every camera under each explicit intrinsic assignment."""

    selected_cameras = tuple(camera_ids or sorted({str(row.get("cam")) for row in clicks}))
    report: dict[str, Any] = {}
    for hypothesis_name, assignment in hypotheses.items():
        hypothesis_report: dict[str, Any] = {}
        for camera_id in selected_cameras:
            profile = assignment.get(camera_id)
            if profile is None:
                hypothesis_report[camera_id] = {"status": "missing_intrinsics_assignment"}
                continue
            if profile not in intrinsics_by_profile:
                hypothesis_report[camera_id] = {
                    "status": "missing_intrinsics_profile",
                    "intrinsics_profile": profile,
                }
                continue
            camera_clicks = [row for row in clicks if row.get("cam") == camera_id]
            try:
                solved = solve_point_line_homography(
                    camera_clicks,
                    intrinsics_by_profile[profile],
                    field_length_m=field_length_m,
                    field_width_m=field_width_m,
                )
                hypothesis_report[camera_id] = {
                    "status": "success",
                    "intrinsics_profile": profile,
                    "homography_image_to_field": solved["homography_image_to_field"],
                    "in_sample": solved["in_sample"],
                    "leave_one_out": leave_one_out_full_point_validation(
                        camera_clicks,
                        intrinsics_by_profile[profile],
                        field_length_m=field_length_m,
                        field_width_m=field_width_m,
                    ),
                    "holdout_feasibility": holdout_feasibility(
                        camera_clicks,
                        intrinsics_by_profile[profile],
                        holdout_sizes=holdout_sizes,
                        field_length_m=field_length_m,
                        field_width_m=field_width_m,
                    ),
                }
            except (ValueError, np.linalg.LinAlgError) as exc:
                hypothesis_report[camera_id] = {
                    "status": "solve_failed",
                    "intrinsics_profile": profile,
                    "reason": str(exc),
                }
        report[str(hypothesis_name)] = hypothesis_report
    return report


def write_candidate_calibrations(
    benchmark_report: Mapping[str, Any],
    output_dir: str | Path,
    *,
    clicks_path: str | Path,
    intrinsics_path: str | Path,
    hypothesis_name: str,
    provenance_status: str = "research_candidate",
) -> dict[str, str]:
    """Write explicit per-camera calibration candidates from one hypothesis."""

    hypotheses = benchmark_report.get("hypotheses")
    if not isinstance(hypotheses, Mapping) or hypothesis_name not in hypotheses:
        raise ValueError(f"benchmark report has no hypothesis: {hypothesis_name}")
    selected = hypotheses[hypothesis_name]
    if not isinstance(selected, Mapping):
        raise ValueError(f"hypothesis report is not a mapping: {hypothesis_name}")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for camera_id, camera_report in selected.items():
        if not isinstance(camera_report, Mapping) or camera_report.get("status") != "success":
            continue
        matrix = camera_report.get("homography_image_to_field")
        if matrix is None:
            raise ValueError(f"hypothesis {hypothesis_name} has no homography for {camera_id}")
        payload = {
            "camera": str(camera_id),
            "capture_channel": str(camera_id),
            "coordinate_space": "fisheye_undistorted_balance_0.000",
            "created_from_manual_clicks": str(clicks_path),
            "intrinsics_reference_path": str(intrinsics_path),
            "mapping_hypothesis": str(hypothesis_name),
            "provenance_status": provenance_status,
            "intrinsics_profile": camera_report.get("intrinsics_profile"),
            "homography_image_to_field": matrix,
            "validation": {
                "in_sample": camera_report.get("in_sample"),
                "leave_one_out": camera_report.get("leave_one_out"),
                "holdout_feasibility": camera_report.get("holdout_feasibility"),
            },
        }
        path = destination / f"calibration_{hypothesis_name.lower()}_{camera_id}.json"
        path.write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")
        paths[str(camera_id)] = str(path)
    if not paths:
        raise ValueError(f"hypothesis {hypothesis_name} produced no calibration candidates")
    return paths


def _load_intrinsics_profiles(path: Path) -> dict[str, Mapping[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cameras = payload.get("cameras", payload)
    if not isinstance(cameras, Mapping):
        raise ValueError(f"Intrinsics file does not contain a camera mapping: {path}")
    profiles: dict[str, Mapping[str, Any]] = {}
    for alias, source in (("cam0", "left_camera"), ("cam1", "right_camera")):
        candidate = cameras.get(source) or cameras.get(alias)
        if isinstance(candidate, Mapping):
            profiles[alias] = dict(candidate)
    if len(profiles) != 2:
        raise ValueError(f"Expected cam0/cam1 intrinsics profiles in {path}")
    return profiles


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clicks", required=True)
    parser.add_argument("--intrinsics", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--candidate-output-dir")
    parser.add_argument("--candidate-hypothesis", default="H2_swapped_sensor_identity")
    parser.add_argument("--provenance-status", default="research_candidate")
    parser.add_argument("--holdout-size", action="append", type=int, dest="holdout_sizes")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    clicks_payload = json.loads(Path(args.clicks).read_text(encoding="utf-8"))
    clicks = clicks_payload.get("clicks", clicks_payload) if isinstance(clicks_payload, Mapping) else clicks_payload
    if not isinstance(clicks, list):
        raise ValueError(f"Clicks file does not contain a list: {args.clicks}")
    profiles = _load_intrinsics_profiles(Path(args.intrinsics))
    report = {
        "clicks": str(Path(args.clicks)),
        "intrinsics": str(Path(args.intrinsics)),
        "hypotheses": benchmark_intrinsics_hypotheses(
            clicks,
            intrinsics_by_profile=profiles,
            hypotheses={
                "H1_same_sensor_identity": {"cam0": "cam0", "cam1": "cam1"},
                "H2_swapped_sensor_identity": {"cam0": "cam1", "cam1": "cam0"},
            },
            holdout_sizes=tuple(args.holdout_sizes or (1, 2, 3, 4)),
        ),
    }
    if args.candidate_output_dir:
        report["candidate_calibrations"] = write_candidate_calibrations(
            report,
            args.candidate_output_dir,
            clicks_path=args.clicks,
            intrinsics_path=args.intrinsics,
            hypothesis_name=args.candidate_hypothesis,
            provenance_status=args.provenance_status,
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
