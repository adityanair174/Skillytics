from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np


def _median_filter_xy(points: List[np.ndarray]) -> List[np.ndarray]:
    if len(points) < 3:
        return points

    arr = np.stack(points, axis=0)
    padded = np.vstack([arr[0:1], arr, arr[-1:]])
    out: List[np.ndarray] = []
    for i in range(len(points)):
        window = padded[i : i + 3]
        out.append(np.median(window, axis=0))
    return out


def _smooth_positions(points: List[np.ndarray], window: int = 5) -> List[np.ndarray]:
    """Apply moving-average smoothing to position sequence.

    Uses a centered window with edge-padding so the output length matches
    the input.  This removes high-frequency jitter that causes noisy speed
    and acceleration estimates while preserving the overall trajectory shape.
    """
    if len(points) < window:
        return points

    arr = np.stack(points, axis=0)  # (N, 2)
    half = window // 2
    padded = np.vstack([
        np.repeat(arr[0:1], half, axis=0),
        arr,
        np.repeat(arr[-1:], half, axis=0),
    ])
    kernel = np.ones(window) / window
    smoothed_x = np.convolve(padded[:, 0], kernel, mode="valid")
    smoothed_y = np.convolve(padded[:, 1], kernel, mode="valid")
    return [np.array([smoothed_x[i], smoothed_y[i]]) for i in range(len(points))]


def _smooth_speeds(speeds: List[float], window: int = 5) -> List[float]:
    """Apply moving-average smoothing to speed signal before acceleration."""
    if len(speeds) < window:
        return speeds
    arr = np.array(speeds)
    half = window // 2
    padded = np.concatenate([
        np.repeat(arr[0], half).reshape(-1),
        arr,
        np.repeat(arr[-1], half).reshape(-1),
    ])
    kernel = np.ones(window) / window
    return list(np.convolve(padded, kernel, mode="valid"))


def _fuse_observations_by_frame(
    timeline: Dict[str, Any],
    fusion_mode: str,
    camera_rmse_m: Dict[str, float],
) -> Dict[int, List[Tuple[int, np.ndarray, bool]]]:
    by_gid: Dict[int, Dict[int, List[Tuple[np.ndarray, str, float]]]] = defaultdict(lambda: defaultdict(list))

    for frame in timeline.get("frames", []):
        aligned_idx = int(frame["aligned_frame_index"])
        for track in frame.get("tracks", []):
            gid = track.get("global_player_id")
            xy = track.get("field_xy_m")
            if gid is None or not xy:
                continue
            score = float(track.get("score", 0.0))
            by_gid[int(gid)][aligned_idx].append(
                (np.asarray(xy, dtype=np.float64), str(track["camera_id"]), score)
            )

    fused: Dict[int, List[Tuple[int, np.ndarray, bool]]] = {}
    for gid, frame_map in by_gid.items():
        seq: List[Tuple[int, np.ndarray, bool]] = []
        for frame_idx in sorted(frame_map.keys()):
            observations = frame_map[frame_idx]
            if len(observations) == 1:
                seq.append((frame_idx, observations[0][0], True))
                continue

            if fusion_mode == "confidence_weighted":
                weighted_sum = np.zeros(2, dtype=np.float64)
                total_w = 0.0
                for xy, cam_id, score in observations:
                    rmse = float(camera_rmse_m.get(cam_id, 0.5))
                    cam_w = 1.0 / max(rmse, 0.05)
                    conf_w = max(float(score), 0.05)
                    w = cam_w * conf_w
                    weighted_sum += w * xy
                    total_w += w
                fused_xy = weighted_sum / total_w if total_w > 0 else np.mean(
                    np.stack([o[0] for o in observations]), axis=0
                )
            else:
                fused_xy = np.mean(np.stack([o[0] for o in observations]), axis=0)
            seq.append((frame_idx, np.asarray(fused_xy, dtype=np.float64), True))
        fused[gid] = seq

    return fused


def _interpolate_and_segment(
    seq: List[Tuple[int, np.ndarray, bool]],
    gap_fill_max_frames: int,
) -> Tuple[List[List[Tuple[int, np.ndarray, bool]]], int, int]:
    if not seq:
        return [], 0, 0

    segments: List[List[Tuple[int, np.ndarray, bool]]] = []
    current: List[Tuple[int, np.ndarray, bool]] = [seq[0]]
    interpolated_total = 0
    split_count = 0

    for i in range(1, len(seq)):
        prev_frame, prev_xy, _ = current[-1]
        curr_frame, curr_xy, _ = seq[i]
        gap = curr_frame - prev_frame - 1

        if gap <= 0:
            current.append((curr_frame, curr_xy, True))
            continue

        if gap <= gap_fill_max_frames:
            for missing in range(1, gap + 1):
                alpha = missing / float(gap + 1)
                interp_xy = (1.0 - alpha) * prev_xy + alpha * curr_xy
                current.append((prev_frame + missing, interp_xy, False))
                interpolated_total += 1
            current.append((curr_frame, curr_xy, True))
            continue

        segments.append(current)
        current = [(curr_frame, curr_xy, True)]
        split_count += 1

    segments.append(current)
    return segments, interpolated_total, split_count


def compute_player_metrics_with_quality(
    timeline: Dict[str, Any],
    global_track_map: List[Dict[str, Any]],
    fps: float,
    min_step_m: float,
    max_speed_mps: float,
    gap_fill_max_frames: int = 45,
    fusion_mode: str = "confidence_weighted",
    camera_rmse_m: Dict[str, float] | None = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    if fps <= 0:
        raise ValueError("fps must be positive for distance metrics")
    if gap_fill_max_frames < 0:
        raise ValueError("gap_fill_max_frames must be non-negative")

    camera_rmse = camera_rmse_m or {}
    support_by_gid = {
        int(row["global_player_id"]): str(row.get("camera_support", "unknown"))
        for row in global_track_map
    }

    fused = _fuse_observations_by_frame(
        timeline=timeline,
        fusion_mode=fusion_mode,
        camera_rmse_m=camera_rmse,
    )

    rows: List[Dict[str, Any]] = []
    quality = {
        "interpolated_points_total": 0,
        "segments_split_count": 0,
        "distance_clamp_events_total": 0,
    }

    for gid in sorted(fused.keys()):
        observed_seq = fused[gid]
        if not observed_seq:
            continue

        segments, interpolated_total, split_count = _interpolate_and_segment(
            observed_seq, gap_fill_max_frames=gap_fill_max_frames
        )
        quality["interpolated_points_total"] += int(interpolated_total)
        quality["segments_split_count"] += int(split_count)

        distance_m = 0.0
        speeds: List[float] = []
        accelerations: List[float] = []
        clamp_events = 0

        # Speed zone accumulators (distance in each zone)
        walk_m = 0.0    # < 2 m/s
        jog_m = 0.0     # 2-4 m/s
        run_m = 0.0     # 4-6 m/s
        sprint_m = 0.0  # > 6 m/s

        for segment in segments:
            points = [item[1] for item in segment]
            # Two-stage smoothing: median filter removes outlier spikes,
            # then moving-average suppresses the jitter that causes noisy
            # speed and acceleration.
            stage1 = _median_filter_xy(points)
            smoothed = _smooth_positions(stage1, window=5)
            smoothed_segment = [
                (segment[idx][0], smoothed[idx], segment[idx][2]) for idx in range(len(segment))
            ]

            seg_speeds: List[float] = []
            seg_steps: List[float] = []
            seg_dts: List[float] = []

            for i in range(1, len(smoothed_segment)):
                prev_frame, prev_xy, _ = smoothed_segment[i - 1]
                curr_frame, curr_xy, _ = smoothed_segment[i]

                frame_delta = curr_frame - prev_frame
                if frame_delta <= 0:
                    continue

                dt = frame_delta / fps
                step = float(np.linalg.norm(curr_xy - prev_xy))
                if step < min_step_m:
                    step = 0.0

                speed = step / dt if dt > 0 else 0.0
                if speed > max_speed_mps and dt > 0:
                    speed = float(max_speed_mps)
                    step = speed * dt
                    clamp_events += 1

                distance_m += step
                seg_speeds.append(speed)
                seg_steps.append(step)
                seg_dts.append(dt)

            speeds.extend(seg_speeds)

            # Smooth the speed signal before computing acceleration to
            # prevent single-frame jitter from producing 300+ m/s² spikes.
            smooth_spd = _smooth_speeds(seg_speeds, window=5)
            for j in range(1, len(smooth_spd)):
                dt_j = seg_dts[j] if j < len(seg_dts) else seg_dts[-1]
                if dt_j > 0:
                    accel = (smooth_spd[j] - smooth_spd[j - 1]) / dt_j
                    accelerations.append(accel)

            # Speed zone classification from per-step data
            for spd, stp in zip(seg_speeds, seg_steps):
                if spd < 2.0:
                    walk_m += stp
                elif spd < 4.0:
                    jog_m += stp
                elif spd < 6.0:
                    run_m += stp
                else:
                    sprint_m += stp

        quality["distance_clamp_events_total"] += int(clamp_events)

        observed_frames = [int(frame_idx) for frame_idx, _xy, is_observed in observed_seq if is_observed]
        if observed_frames:
            first_frame = min(observed_frames)
            last_frame = max(observed_frames)
            duration_s = ((last_frame - first_frame) + 1) / fps
        else:
            duration_s = 0.0

        rows.append(
            {
                "global_player_id": int(gid),
                "frames_seen": int(len(observed_frames)),
                "duration_s": float(duration_s),
                "distance_m": float(distance_m),
                "avg_speed_mps": float(distance_m / duration_s) if duration_s > 0 else 0.0,
                "max_speed_mps": float(max(speeds)) if speeds else 0.0,
                "max_accel_mps2": float(max(accelerations)) if accelerations else 0.0,
                "max_decel_mps2": float(min(accelerations)) if accelerations else 0.0,
                "walk_distance_m": float(walk_m),
                "jog_distance_m": float(jog_m),
                "run_distance_m": float(run_m),
                "sprint_distance_m": float(sprint_m),
                "camera_support": support_by_gid.get(gid, "unknown"),
            }
        )

    return rows, quality


def compute_player_metrics(
    timeline: Dict[str, Any],
    global_track_map: List[Dict[str, Any]],
    fps: float,
    min_step_m: float,
    max_speed_mps: float,
) -> List[Dict[str, Any]]:
    rows, _quality = compute_player_metrics_with_quality(
        timeline=timeline,
        global_track_map=global_track_map,
        fps=fps,
        min_step_m=min_step_m,
        max_speed_mps=max_speed_mps,
        gap_fill_max_frames=45,
        fusion_mode="confidence_weighted",
        camera_rmse_m=None,
    )
    return rows
