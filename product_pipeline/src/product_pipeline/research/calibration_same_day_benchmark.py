"""Research-only same-day pose, drift, and cross-camera validation.

The benchmark consumes an explicit JSON manifest.  Each hypothesis names the
reference capture channel, reference intrinsic profile, target intrinsic
profile, and reference calibration independently.  This keeps a cross-camera
plane homography from being mistaken for proof of camera identity.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

from .calibration_pose_recovery import (
    DEFAULT_FIELD_LENGTH_M,
    DEFAULT_FIELD_WIDTH_M,
    RegistrationThresholds,
    _detect_features,
    _jsonable,
    _load_click_rows,
    _make_detector,
    _read_video_frames,
    _summary,
    compose_current_homography,
    evaluate_clicks,
    field_grid_projection_displacement,
    homography_identity_deviation,
    load_camera_intrinsics,
    load_field_dimensions,
    load_homography,
    register_undistorted_images,
    undistort_image,
)


@dataclass(frozen=True)
class MappingProbe:
    """The roles needed to test one target channel under one hypothesis."""

    reference_channel: str
    reference_intrinsics_profile: str
    target_intrinsics_profile: str
    reference_calibration: str

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "MappingProbe":
        required = (
            "reference_channel",
            "reference_intrinsics_profile",
            "target_intrinsics_profile",
            "reference_calibration",
        )
        missing = [field for field in required if not str(payload.get(field, "")).strip()]
        if missing:
            raise ValueError(f"mapping probe missing {', '.join(missing)}")
        return cls(**{field: str(payload[field]) for field in required})

    def to_dict(self) -> dict[str, str]:
        return {
            "reference_channel": self.reference_channel,
            "reference_intrinsics_profile": self.reference_intrinsics_profile,
            "target_intrinsics_profile": self.target_intrinsics_profile,
            "reference_calibration": self.reference_calibration,
        }

    def same_image_domain(self, target_channel: str) -> bool:
        """Whether identity and field-grid comparisons share one pixel domain."""

        return (
            self.reference_channel == str(target_channel)
            and self.reference_intrinsics_profile == self.target_intrinsics_profile
        )


def classify_no_drift(
    registration_accepted: bool,
    mean_displacement_m: float | None,
    threshold_m: float,
) -> dict[str, Any]:
    """Apply the pre-registered field-space noise-floor rule."""

    threshold = float(threshold_m)
    if threshold <= 0.0:
        raise ValueError("threshold_m must be positive")
    mean = None if mean_displacement_m is None else float(mean_displacement_m)
    if mean is None or not registration_accepted or not np.isfinite(mean):
        status = "not_testable"
    elif mean <= threshold:
        status = "no_drift"
    else:
        status = "drift"
    return {"status": status, "mean_displacement_m": mean, "threshold_m": threshold}


def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return expanded if expanded.is_absolute() else base_dir / expanded


def _calibration_noise_floor(path: Path, fallback_m: float) -> float:
    """Read a candidate's held-out mean, or use an explicit fallback."""

    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        validation = payload.get("validation") if isinstance(payload, Mapping) else None
        leave_one_out = validation.get("leave_one_out") if isinstance(validation, Mapping) else None
        full_points = leave_one_out.get("full_points") if isinstance(leave_one_out, Mapping) else None
        mean = full_points.get("mean_m") if isinstance(full_points, Mapping) else None
        if mean is not None and np.isfinite(float(mean)) and float(mean) > 0.0:
            return float(mean)
    return float(fallback_m)


def _read_selected_frames(path: Path, indices: list[int]) -> tuple[list[np.ndarray], list[int]]:
    frames: list[np.ndarray] = []
    actual_indices: list[int] = []
    for index in indices:
        selected, actual = _read_video_frames(path, frame_index=int(index), sample_count=1)
        frames.extend(selected)
        actual_indices.extend(actual)
    return frames, actual_indices


def _probe_summary(frame_reports: list[Mapping[str, Any]]) -> dict[str, Any]:
    accepted = [bool(item["registration"]["accepted"]) for item in frame_reports]
    statuses = [item["no_drift"]["status"] for item in frame_reports]
    match_counts = [float(item["registration"]["good_match_count"]) for item in frame_reports]
    inlier_counts = [float(item["registration"]["inlier_count"]) for item in frame_reports]
    field_means = [
        float(item["field_space_displacement"]["displacement_m"]["mean_m"])
        for item in frame_reports
        if item["field_space_displacement"] is not None
        and item["field_space_displacement"]["displacement_m"]["mean_m"] is not None
    ]
    return {
        "frame_count": len(frame_reports),
        "accepted_frames": int(sum(accepted)),
        "no_drift_frames": int(statuses.count("no_drift")),
        "drift_frames": int(statuses.count("drift")),
        "not_testable_frames": int(statuses.count("not_testable")),
        "good_matches": _summary(match_counts, unit="count"),
        "inliers": _summary(inlier_counts, unit="count"),
        "field_space_mean_displacement_m": _summary(field_means),
    }


def run_session_mapping_benchmark(
    manifest: Mapping[str, Any],
    *,
    manifest_path: str | Path = ".",
) -> dict[str, Any]:
    """Run all target frames and explicit mapping hypotheses in a manifest."""

    base_dir = Path(manifest_path).resolve().parent if str(manifest_path) != "." else Path.cwd()
    intrinsics_path = _resolve_path(str(manifest["intrinsics"]), base_dir)
    reference = manifest.get("reference")
    if not isinstance(reference, Mapping):
        raise ValueError("manifest.reference must be a mapping")
    reference_videos = reference.get("videos")
    reference_images = reference.get("images")
    if not isinstance(reference_videos, Mapping) and not isinstance(reference_images, Mapping):
        raise ValueError("manifest.reference needs videos or images")
    reference_frame_index = int(reference.get("frame_index", 0))
    field_length_m = float(manifest.get("field_length_m", DEFAULT_FIELD_LENGTH_M))
    field_width_m = float(manifest.get("field_width_m", DEFAULT_FIELD_WIDTH_M))
    configured_threshold = manifest.get("no_drift_threshold_m")
    fallback_threshold_m = float(manifest.get("no_drift_fallback_m", 0.28))
    detector_name = str(manifest.get("detector", "sift"))
    ratio = float(manifest.get("ratio", 0.75))
    ransac_threshold_px = float(manifest.get("ransac_threshold_px", 4.0))
    ground_y_min = manifest.get("ground_y_min")
    ground_y_min = None if ground_y_min is None else int(ground_y_min)
    identity_grid_size = int(manifest.get("identity_grid_size", 5))
    field_grid_size = int(manifest.get("field_grid_size", 5))
    thresholds = RegistrationThresholds()

    reference_raw: dict[str, np.ndarray] = {}
    if isinstance(reference_images, Mapping):
        for channel, raw_path in reference_images.items():
            image = cv2.imread(str(_resolve_path(str(raw_path), base_dir)), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"could not read reference image: {raw_path}")
            reference_raw[str(channel)] = image
    else:
        for channel, raw_path in reference_videos.items():
            frames, _ = _read_video_frames(
                _resolve_path(str(raw_path), base_dir),
                frame_index=reference_frame_index,
                sample_count=1,
            )
            reference_raw[str(channel)] = frames[0]

    targets = manifest.get("targets")
    if not isinstance(targets, list):
        raise ValueError("manifest.targets must be a list")
    dataset_reports: list[dict[str, Any]] = []
    for target in targets:
        if not isinstance(target, Mapping):
            raise ValueError("each manifest target must be a mapping")
        target_name = str(target["name"])
        videos = target.get("videos")
        hypotheses = target.get("hypotheses")
        frame_indices = [int(value) for value in target.get("frame_indices", [])]
        if not isinstance(videos, Mapping) or not isinstance(hypotheses, Mapping) or not frame_indices:
            raise ValueError(f"target {target_name} needs videos, hypotheses, and frame_indices")
        target_reference_raw = reference_raw
        target_reference_images = target.get("reference_images")
        if isinstance(target_reference_images, Mapping):
            target_reference_raw = dict(reference_raw)
            for channel, raw_path in target_reference_images.items():
                image = cv2.imread(str(_resolve_path(str(raw_path), base_dir)), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f"could not read target reference image: {raw_path}")
                target_reference_raw[str(channel)] = image
        target_reports: dict[str, Any] = {"name": target_name, "cameras": {}}
        for channel, video_value in videos.items():
            channel_name = str(channel)
            target_frames, actual_indices = _read_selected_frames(
                _resolve_path(str(video_value), base_dir), frame_indices
            )
            channel_reports: dict[str, Any] = {"hypotheses": {}}
            for hypothesis_name, raw_probe in hypotheses.items():
                probe_payload = raw_probe.get(channel_name) if isinstance(raw_probe, Mapping) else None
                if not isinstance(probe_payload, Mapping):
                    raise ValueError(f"hypothesis {hypothesis_name} has no mapping for {channel_name}")
                probe = MappingProbe.from_mapping(probe_payload)
                reference_raw_image = target_reference_raw.get(probe.reference_channel)
                if reference_raw_image is None:
                    raise ValueError(f"reference channel not found: {probe.reference_channel}")
                reference_intrinsics = load_camera_intrinsics(intrinsics_path, probe.reference_intrinsics_profile)
                target_intrinsics = load_camera_intrinsics(intrinsics_path, probe.target_intrinsics_profile)
                calibration_path = _resolve_path(probe.reference_calibration, base_dir)
                threshold_m = (
                    float(configured_threshold)
                    if configured_threshold is not None
                    else _calibration_noise_floor(calibration_path, fallback_threshold_m)
                )
                reference_to_field = load_homography(calibration_path, probe.reference_channel)
                calibration_length, calibration_width = load_field_dimensions(calibration_path)
                reference_undistorted = undistort_image(reference_raw_image, reference_intrinsics)
                detector, _ = _make_detector(detector_name)
                reference_features = _detect_features(reference_undistorted, detector, ground_y_min)
                frame_reports: list[dict[str, Any]] = []
                same_image_domain = probe.same_image_domain(channel_name)
                for frame, actual_index in zip(target_frames, actual_indices):
                    target_undistorted = undistort_image(frame, target_intrinsics)
                    registration = register_undistorted_images(
                        reference_undistorted,
                        target_undistorted,
                        detector=detector_name,
                        ratio=ratio,
                        ransac_threshold_px=ransac_threshold_px,
                        ground_y_min=ground_y_min,
                        thresholds=thresholds,
                        reference_features=reference_features,
                    )
                    registration_report = dict(registration["report"])
                    current_to_reference = registration.get("current_to_reference")
                    current_to_field = None
                    identity_report = None
                    field_report = None
                    if registration_report.get("accepted") and current_to_reference is not None:
                        current_to_field = compose_current_homography(reference_to_field, current_to_reference)
                        if same_image_domain:
                            identity_report = homography_identity_deviation(
                                current_to_reference,
                                image_size=target_undistorted.shape[:2],
                                grid_size=identity_grid_size,
                            )
                            comparison_length = field_length_m
                            comparison_width = field_width_m
                            # A candidate calibration may carry the field dimensions;
                            # only use them when the manifest left defaults in place.
                            if field_length_m == DEFAULT_FIELD_LENGTH_M and field_width_m == DEFAULT_FIELD_WIDTH_M:
                                comparison_length = calibration_length
                                comparison_width = calibration_width
                            field_report = field_grid_projection_displacement(
                                reference_to_field,
                                current_to_field,
                                field_length_m=comparison_length,
                                field_width_m=comparison_width,
                                grid_size=field_grid_size,
                            )
                    mean_displacement = None if field_report is None else field_report["displacement_m"]["mean_m"]
                    frame_report: dict[str, Any] = {
                        "frame_index": int(actual_index),
                        "mapping": probe.to_dict(),
                        "registration": registration_report,
                        "identity_deviation": identity_report,
                        "field_space_displacement": field_report,
                        "identity_comparable": same_image_domain,
                        "no_drift": classify_no_drift(
                            bool(registration_report.get("accepted")),
                            mean_displacement,
                            threshold_m,
                        ),
                        "current_homography_image_to_field": current_to_field,
                    }
                    evaluation_path = target.get("evaluation_clicks")
                    if isinstance(evaluation_path, Mapping):
                        evaluation_path = evaluation_path.get(channel_name)
                    evaluation_frame = target.get("evaluation_frame_index")
                    if evaluation_path and (evaluation_frame is None or int(evaluation_frame) == int(actual_index)):
                        clicks = _load_click_rows(_resolve_path(str(evaluation_path), base_dir), channel_name)
                        frame_report["evaluation"] = (
                            evaluate_clicks(clicks, current_to_field, target_intrinsics)
                            if current_to_field is not None
                            else None
                        )
                    frame_reports.append(frame_report)
                channel_reports["hypotheses"][str(hypothesis_name)] = {
                    "mapping": probe.to_dict(),
                    "summary": _probe_summary(frame_reports),
                    "frames": frame_reports,
                }
            target_reports["cameras"][channel_name] = channel_reports
        dataset_reports.append(target_reports)

    return {
        "protocol": {
            "reference_frame_index": reference_frame_index,
            "detector": detector_name,
            "ratio": ratio,
            "ransac_threshold_px": ransac_threshold_px,
            "ground_y_min": ground_y_min,
            "identity_grid_size": identity_grid_size,
            "field_grid_size": field_grid_size,
            "no_drift_threshold_m": configured_threshold,
            "no_drift_fallback_m": fallback_threshold_m,
            "field_space_rule": "mean displacement must be at or below the reference calibration noise floor",
        },
        "intrinsics": str(intrinsics_path),
        "reference": {
            "videos": (
                {str(key): str(_resolve_path(str(value), base_dir)) for key, value in reference_videos.items()}
                if isinstance(reference_videos, Mapping)
                else None
            ),
            "images": (
                {str(key): str(_resolve_path(str(value), base_dir)) for key, value in reference_images.items()}
                if isinstance(reference_images, Mapping)
                else None
            ),
            "frame_index": reference_frame_index,
        },
        "datasets": dataset_reports,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ValueError("manifest must contain a JSON object")
    report = run_session_mapping_benchmark(manifest, manifest_path=manifest_path)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
