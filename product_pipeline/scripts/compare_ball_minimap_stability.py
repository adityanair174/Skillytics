#!/usr/bin/env python3
"""Compare raw and display ball timelines for minimap stability.

The baseline is the sanitized measurement timeline used by analytics.  The
candidate is the display-only timeline, whose trusted trail points carry
``display_trail_eligible`` and ``display_segment_id`` metadata.  Kinematics are
calculated only inside each timeline's valid contiguous segments, so the
report never invents motion across an occlusion or an explicit trail break.
The report separates end-to-end presentation improvement (which includes
trust filtering) from a smoothing-only comparison over identical trusted
samples and segment boundaries.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


Timeline = list[dict[str, Any]]
Point = tuple[int, float, float]


def _finite_position(row: Mapping[str, Any], key: str = "ball_xy_m") -> tuple[float, float] | None:
    value = row.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) < 2:
        return None
    try:
        x_m = float(value[0])
        y_m = float(value[1])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x_m) or not math.isfinite(y_m):
        return None
    return x_m, y_m


def _frame_index(row: Mapping[str, Any], fallback: int) -> int:
    for key in ("aligned_frame_index", "frame_index"):
        value = row.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return int(fallback)


def load_timeline(path: str | Path) -> Timeline:
    """Load a timeline list, also accepting a ``{"frames": [...]}`` wrapper."""
    input_path = Path(path)
    payload = json.loads(input_path.read_text())
    if isinstance(payload, Mapping):
        payload = payload.get("frames")
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON timeline list in {input_path}")
    if any(not isinstance(row, Mapping) for row in payload):
        raise ValueError(f"Every timeline row must be an object in {input_path}")
    return [dict(row) for row in payload]


def _category(value: Any, *, missing: str = "<missing>") -> str:
    if value is None or value == "":
        return missing
    return str(value)


def _sorted_counts(counter: Counter[str]) -> dict[str, int]:
    return {key: int(counter[key]) for key in sorted(counter)}


def _timeline_counts(rows: Timeline) -> dict[str, Any]:
    by_source: Counter[str] = Counter()
    by_display_trust: Counter[str] = Counter()
    by_rejection_reason: Counter[str] = Counter()
    by_reset_reason: Counter[str] = Counter()
    by_fusion_decision: Counter[str] = Counter()
    detected_frames = 0
    trail_eligible_frames = 0
    reset_frames = 0

    for row in rows:
        by_source[_category(row.get("source"))] += 1
        by_display_trust[_category(row.get("display_trust"))] += 1
        by_fusion_decision[_category(row.get("fusion_decision"))] += 1

        if bool(row.get("ball_detected")):
            detected_frames += 1
        if row.get("display_trail_eligible") is True:
            trail_eligible_frames += 1

        rejection_reason = row.get("display_rejection_reason")
        source = str(row.get("source", ""))
        if rejection_reason is not None:
            by_rejection_reason[str(rejection_reason)] += 1
        elif source.startswith("rejected_"):
            by_rejection_reason[source] += 1

        if bool(row.get("display_trail_reset")):
            reset_frames += 1
            by_reset_reason[_category(row.get("display_trail_reset_reason"), missing="<unspecified>")] += 1

    return {
        "rows": len(rows),
        "detected_frames": detected_frames,
        "trail_eligible_frames": trail_eligible_frames,
        "reset_frames": reset_frames,
        "by_source": _sorted_counts(by_source),
        "by_display_trust": _sorted_counts(by_display_trust),
        "by_rejection_reason": _sorted_counts(by_rejection_reason),
        "by_reset_reason": _sorted_counts(by_reset_reason),
        "by_fusion_decision": _sorted_counts(by_fusion_decision),
    }


def _motion_segments(
    rows: Timeline,
    *,
    candidate: bool,
    position_key: str = "ball_xy_m",
) -> list[list[Point]]:
    """Build metric segments without bridging an untrusted or missing frame."""
    segments: list[list[Point]] = []
    current: list[Point] = []
    previous_frame: int | None = None
    previous_segment_id: Any = None

    def flush() -> None:
        nonlocal current
        if current:
            segments.append(current)
            current = []

    for ordinal, row in enumerate(rows):
        position = _finite_position(row, position_key)
        qualifies = bool(row.get("ball_detected")) and position is not None
        if candidate:
            qualifies = qualifies and row.get("display_trail_eligible") is True

        if not qualifies:
            flush()
            previous_frame = None
            previous_segment_id = None
            continue

        frame_index = _frame_index(row, ordinal)
        segment_id = row.get("display_segment_id") if candidate else None
        consecutive = previous_frame is not None and frame_index == previous_frame + 1
        if candidate:
            consecutive = (
                consecutive
                and segment_id is not None
                and previous_segment_id is not None
                and segment_id == previous_segment_id
            )

        if current and not consecutive:
            flush()

        assert position is not None
        current.append((frame_index, position[0], position[1]))
        previous_frame = frame_index
        previous_segment_id = segment_id

    flush()
    return segments


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * float(percentile) / 100.0
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _distribution(values: Iterable[float]) -> dict[str, int | float | None]:
    samples = [float(value) for value in values if math.isfinite(float(value))]
    return {
        "count": len(samples),
        "p50": _percentile(samples, 50.0),
        "p95": _percentile(samples, 95.0),
        "max": max(samples) if samples else None,
    }


def _kinematics(segments: list[list[Point]], fps: float) -> dict[str, Any]:
    speeds: list[float] = []
    accelerations: list[float] = []

    for segment in segments:
        velocities: list[tuple[float, float]] = []
        for previous, current in zip(segment, segment[1:]):
            delta_frames = current[0] - previous[0]
            if delta_frames <= 0:
                continue
            delta_seconds = delta_frames / fps
            velocity = (
                (current[1] - previous[1]) / delta_seconds,
                (current[2] - previous[2]) / delta_seconds,
            )
            velocities.append(velocity)
            speeds.append(math.hypot(*velocity))

        for previous_velocity, current_velocity in zip(velocities, velocities[1:]):
            accelerations.append(
                math.hypot(
                    current_velocity[0] - previous_velocity[0],
                    current_velocity[1] - previous_velocity[1],
                )
                * fps
            )

    return {
        "segment_count": len(segments),
        "speed_mps": _distribution(speeds),
        "acceleration_mps2": _distribution(accelerations),
    }


def _smoothing_displacements(rows: Timeline) -> dict[str, int | float | None]:
    displacements: list[float] = []
    for row in rows:
        if not bool(row.get("ball_detected")) or row.get("display_trail_eligible") is not True:
            continue
        raw_position = _finite_position(row, "ball_xy_m_raw")
        display_position = _finite_position(row)
        if raw_position is not None and display_position is not None:
            displacements.append(
                math.hypot(
                    display_position[0] - raw_position[0],
                    display_position[1] - raw_position[1],
                )
            )
            continue
        recorded = row.get("display_smoothing_displacement_m")
        try:
            value = float(recorded)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value >= 0.0:
            displacements.append(value)
    return _distribution(displacements)


def _reduction_pct(before: float | None, after: float | None) -> float | None:
    if before is None or after is None or float(before) <= 0.0:
        return None
    return (float(before) - float(after)) / float(before) * 100.0


def _segment_key(value: Any) -> tuple[str, str] | None:
    if value is None:
        return None
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return None
    return type(value).__name__, str(value)


def _trail_integrity(rows: Timeline) -> dict[str, Any]:
    violation_counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    max_examples = 25

    def add(kind: str, ordinal: int, frame_index: int, **details: Any) -> None:
        violation_counts[kind] += 1
        if len(examples) < max_examples:
            example = {
                "type": kind,
                "row_index": ordinal,
                "frame_index": frame_index,
            }
            example.update(details)
            examples.append(example)

    seen_frames: set[int] = set()
    previous_timeline_frame: int | None = None
    previous_eligible: tuple[int, int, tuple[str, str]] | None = None
    closed_segments: set[tuple[str, str]] = set()
    active_segment: tuple[str, str] | None = None
    eligible_rows = 0

    for ordinal, row in enumerate(rows):
        frame_index = _frame_index(row, ordinal)
        if frame_index in seen_frames:
            add("duplicate_frame_index", ordinal, frame_index)
        seen_frames.add(frame_index)
        if previous_timeline_frame is not None and frame_index <= previous_timeline_frame:
            add(
                "non_increasing_frame_index",
                ordinal,
                frame_index,
                previous_frame_index=previous_timeline_frame,
            )
        previous_timeline_frame = frame_index

        explicitly_eligible = row.get("display_trail_eligible") is True
        if not explicitly_eligible:
            if row.get("display_trail_eligible") is False and row.get("display_segment_id") is not None:
                add("ineligible_row_has_segment_id", ordinal, frame_index)
            continue

        eligible_rows += 1
        detected = bool(row.get("ball_detected"))
        position = _finite_position(row)
        segment_key = _segment_key(row.get("display_segment_id"))
        reset = bool(row.get("display_trail_reset"))

        if not detected:
            add("eligible_without_detection", ordinal, frame_index)
        if position is None:
            add("eligible_without_position", ordinal, frame_index)
        if segment_key is None:
            add("eligible_without_valid_segment_id", ordinal, frame_index)

        if not detected or position is None or segment_key is None:
            previous_eligible = None
            active_segment = None
            continue

        if previous_eligible is None:
            if not reset:
                add("trail_start_without_reset", ordinal, frame_index)
        else:
            previous_ordinal, previous_frame, previous_segment = previous_eligible
            adjacent = ordinal == previous_ordinal + 1 and frame_index == previous_frame + 1
            same_segment = segment_key == previous_segment
            if adjacent and same_segment and reset:
                add("reset_inside_contiguous_segment", ordinal, frame_index)
            elif adjacent and not same_segment and not reset:
                add("segment_change_without_reset", ordinal, frame_index)
            elif not adjacent:
                if same_segment:
                    add("segment_continues_across_break", ordinal, frame_index)
                if not reset:
                    add("trail_restart_without_reset", ordinal, frame_index)

        if reset and row.get("display_trail_reset_reason") in (None, ""):
            add("eligible_reset_without_reason", ordinal, frame_index)

        if active_segment is not None and segment_key != active_segment:
            closed_segments.add(active_segment)
        if segment_key != active_segment and segment_key in closed_segments:
            add("segment_id_reused", ordinal, frame_index)
        active_segment = segment_key
        previous_eligible = (ordinal, frame_index, segment_key)

    return {
        "checked_rows": len(rows),
        "eligible_rows": eligible_rows,
        "violation_count": int(sum(violation_counts.values())),
        "violations_by_type": _sorted_counts(violation_counts),
        "examples": examples,
        "examples_truncated": int(sum(violation_counts.values())) > len(examples),
    }


def compare_timelines(
    baseline: Timeline,
    candidate: Timeline,
    *,
    fps: float = 30.0,
) -> dict[str, Any]:
    """Return a JSON-serializable stability and trail-integrity report."""
    fps = float(fps)
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError("fps must be a finite number greater than zero")

    baseline_kinematics = _kinematics(
        _motion_segments(baseline, candidate=False),
        fps,
    )
    candidate_raw_kinematics = _kinematics(
        _motion_segments(
            candidate,
            candidate=True,
            position_key="ball_xy_m_raw",
        ),
        fps,
    )
    candidate_kinematics = _kinematics(
        _motion_segments(candidate, candidate=True),
        fps,
    )
    displacement = _smoothing_displacements(candidate)
    trail_integrity = _trail_integrity(candidate)

    baseline_accel_p95 = baseline_kinematics["acceleration_mps2"]["p95"]
    candidate_accel_p95 = candidate_kinematics["acceleration_mps2"]["p95"]
    presentation_acceleration_reduction_pct = _reduction_pct(
        baseline_accel_p95,
        candidate_accel_p95,
    )
    same_sample_acceleration_reduction_pct = _reduction_pct(
        candidate_raw_kinematics["acceleration_mps2"]["p95"],
        candidate_accel_p95,
    )

    displacement_p95 = displacement["p95"]
    acceleration_pass = (
        same_sample_acceleration_reduction_pct is not None
        and same_sample_acceleration_reduction_pct >= 50.0
    )
    displacement_pass = displacement_p95 is not None and float(displacement_p95) <= 0.5
    integrity_pass = trail_integrity["violation_count"] == 0

    acceptance = {
        "same_sample_acceleration_p95_reduction_gte_50_pct": acceleration_pass,
        # Compatibility alias for the original schema-v1 field name.
        "acceleration_p95_reduction_gte_50_pct": acceleration_pass,
        "smoothing_displacement_p95_lte_0_5_m": displacement_pass,
        "zero_trail_integrity_violations": integrity_pass,
        "passed": acceleration_pass and displacement_pass and integrity_pass,
    }

    return {
        "schema_version": 2,
        "fps": fps,
        "counts": {
            "baseline": _timeline_counts(baseline),
            "candidate": _timeline_counts(candidate),
        },
        "kinematics": {
            "baseline": baseline_kinematics,
            "candidate_raw_trusted": candidate_raw_kinematics,
            "candidate": candidate_kinematics,
            # Kept as a compatibility alias. This is an end-to-end presentation
            # comparison and includes both trust filtering and smoothing.
            "acceleration_p95_reduction_pct": presentation_acceleration_reduction_pct,
            "presentation_acceleration_p95_reduction_pct": (
                presentation_acceleration_reduction_pct
            ),
            # This is the smoothing-only comparison: identical trusted samples
            # and segment boundaries, raw coordinates versus display coordinates.
            "same_sample_acceleration_p95_reduction_pct": (
                same_sample_acceleration_reduction_pct
            ),
        },
        "candidate_smoothing_displacement_m": displacement,
        "trail_integrity": trail_integrity,
        "acceptance": acceptance,
    }


def compare_files(
    baseline_path: str | Path,
    candidate_path: str | Path,
    *,
    fps: float = 30.0,
) -> dict[str, Any]:
    report = compare_timelines(
        load_timeline(baseline_path),
        load_timeline(candidate_path),
        fps=fps,
    )
    report["inputs"] = {
        "baseline": str(Path(baseline_path).resolve()),
        "candidate": str(Path(candidate_path).resolve()),
    }
    return report


def _positive_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare raw and display ball timelines for minimap stability."
    )
    parser.add_argument("--baseline", required=True, type=Path, help="Baseline ball_timeline.json")
    parser.add_argument(
        "--candidate",
        required=True,
        type=Path,
        help="Candidate ball_timeline_display.json",
    )
    parser.add_argument("--fps", type=_positive_float, default=30.0)
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = compare_files(args.baseline, args.candidate, fps=args.fps)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
