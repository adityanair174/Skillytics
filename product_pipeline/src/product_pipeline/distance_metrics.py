from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np

# Consumer-facing speed/acceleration policy. Instantaneous per-step maxima are
# dominated by projection jitter and identity switches, so the reported top
# speed is the best fully-observed rolling-window average, capped at a
# physically plausible amateur ceiling. Acceleration is derived from a
# rolling-mean speed signal and bounded the same way.
SUSTAINED_SPEED_WINDOW_S = 1.0
REPORT_SPEED_CAP_MPS = 9.5
ACCEL_SIGNAL_WINDOW_S = 0.5
REPORT_ACCEL_CAP_MPS2 = 10.0
ACCEL_EFFORT_THRESHOLD_MPS2 = 2.5
ACCEL_EFFORT_MIN_DURATION_S = 0.4


def _count_effort_runs(mask: np.ndarray, min_len: int) -> int:
    runs = 0
    current = 0
    for hit in mask:
        if hit:
            current += 1
            continue
        if current >= min_len:
            runs += 1
        current = 0
    if current >= min_len:
        runs += 1
    return runs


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
    report_speed_cap_mps: float = REPORT_SPEED_CAP_MPS,
    report_accel_cap_mps2: float = REPORT_ACCEL_CAP_MPS2,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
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
    quality: Dict[str, Any] = {
        "interpolated_points_total": 0,
        "segments_split_count": 0,
        "distance_clamp_events_total": 0,
        "sustained_speed_window_s": float(SUSTAINED_SPEED_WINDOW_S),
        "accel_signal_window_s": float(ACCEL_SIGNAL_WINDOW_S),
        "report_speed_cap_mps": float(report_speed_cap_mps),
        "report_accel_cap_mps2": float(report_accel_cap_mps2),
        "top_speed_capped_players_total": 0,
        "accel_capped_players_total": 0,
    }

    sustained_win = max(1, int(round(fps * SUSTAINED_SPEED_WINDOW_S)))
    accel_win = max(1, int(round(fps * ACCEL_SIGNAL_WINDOW_S)))
    effort_min_samples = max(1, int(round(fps * ACCEL_EFFORT_MIN_DURATION_S)))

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
        clamp_events = 0
        sustained_top_raw = 0.0
        sustained_valid_windows = 0
        robust_accel_max = 0.0
        robust_decel_min = 0.0
        accel_raw_max = 0.0
        decel_raw_min = 0.0
        accel_efforts = 0
        decel_efforts = 0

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
            seg_observed: List[bool] = []

            for i in range(1, len(smoothed_segment)):
                prev_frame, prev_xy, prev_observed = smoothed_segment[i - 1]
                curr_frame, curr_xy, curr_observed = smoothed_segment[i]

                frame_delta = curr_frame - prev_frame
                if frame_delta <= 0:
                    continue

                dt = frame_delta / fps
                step = float(np.linalg.norm(curr_xy - prev_xy))
                if step < min_step_m:
                    step = 0.0

                speed = step / dt if dt > 0 else 0.0
                # A step is "trusted" when both endpoints were truly observed
                # (not gap-fill interpolation) and the motion was physically
                # possible; clamped steps are identity switches, not running.
                step_trusted = bool(prev_observed and curr_observed)
                if speed > max_speed_mps and dt > 0:
                    speed = float(max_speed_mps)
                    step = speed * dt
                    clamp_events += 1
                    step_trusted = False

                distance_m += step
                seg_speeds.append(speed)
                seg_steps.append(step)
                seg_observed.append(step_trusted)

            speeds.extend(seg_speeds)

            n_steps = len(seg_steps)
            if n_steps == 0:
                continue
            pts_arr = np.stack(smoothed, axis=0)
            n_pts = pts_arr.shape[0]
            obs_arr = np.asarray(seg_observed, dtype=np.float64)

            # Sustained top speed = best net-displacement rate over a full
            # window of trusted steps. Chord displacement is immune to jitter
            # (a stationary player's window displacement is ~0 no matter how
            # noisy the per-frame steps are), and windows touching
            # interpolated or clamped steps are excluded so identity-switch
            # teleports cannot register as sprints.
            if n_steps >= sustained_win:
                disp = np.linalg.norm(pts_arr[sustained_win:] - pts_arr[:-sustained_win], axis=1)
                window_speeds = disp * fps / sustained_win
                trusted_counts = np.convolve(obs_arr, np.ones(sustained_win), mode="valid")
                fully_trusted = trusted_counts >= sustained_win - 0.5
                sustained_valid_windows += int(np.count_nonzero(fully_trusted))
                if np.any(fully_trusted):
                    sustained_top_raw = max(sustained_top_raw, float(np.max(window_speeds[fully_trusted])))

            # Acceleration from the chord-speed signal: the derivative of a
            # windowed displacement rate reflects real speed change, not
            # frame-to-frame jitter.
            if n_steps >= accel_win + 1:
                chord = np.linalg.norm(pts_arr[accel_win:] - pts_arr[:-accel_win], axis=1)
                chord_speed = chord * fps / accel_win
                chord_counts = np.convolve(obs_arr, np.ones(accel_win), mode="valid")
                chord_trusted = chord_counts >= accel_win - 0.5
                accel_sig = np.diff(chord_speed) * fps
                accel_valid = chord_trusted[:-1] & chord_trusted[1:]
                if np.any(accel_valid):
                    valid_accels = accel_sig[accel_valid]
                    accel_raw_max = max(accel_raw_max, float(np.max(valid_accels)))
                    decel_raw_min = min(decel_raw_min, float(np.min(valid_accels)))
                accel_efforts += _count_effort_runs(
                    accel_valid & (accel_sig >= ACCEL_EFFORT_THRESHOLD_MPS2), effort_min_samples
                )
                decel_efforts += _count_effort_runs(
                    accel_valid & (accel_sig <= -ACCEL_EFFORT_THRESHOLD_MPS2), effort_min_samples
                )

            # Speed zones classified by centered chord speed so a one-frame
            # spike cannot bank distance into the sprint band; the banked
            # distance itself is unchanged (bands still sum to distance_m).
            half = max(1, accel_win // 2)
            idx = np.arange(n_steps)
            lo = np.maximum(0, idx - half)
            hi = np.minimum(n_pts - 1, idx + 1 + half)
            zone_disp = np.linalg.norm(pts_arr[hi] - pts_arr[lo], axis=1)
            zone_speeds = zone_disp * fps / (hi - lo)
            for spd, stp in zip(zone_speeds, seg_steps):
                if spd < 2.0:
                    walk_m += stp
                elif spd < 4.0:
                    jog_m += stp
                elif spd < 6.0:
                    run_m += stp
                else:
                    sprint_m += stp

        robust_accel_max = min(accel_raw_max, float(report_accel_cap_mps2))
        robust_decel_min = max(decel_raw_min, -float(report_accel_cap_mps2))
        accel_capped = accel_raw_max > report_accel_cap_mps2 or decel_raw_min < -report_accel_cap_mps2
        sustained_top = min(sustained_top_raw, float(report_speed_cap_mps))
        top_speed_capped = sustained_top_raw > report_speed_cap_mps

        quality["distance_clamp_events_total"] += int(clamp_events)
        quality["top_speed_capped_players_total"] += int(top_speed_capped)
        quality["accel_capped_players_total"] += int(accel_capped)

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
                "observed_time_s": float(len(observed_frames) / fps),
                "distance_m": float(distance_m),
                "distance_per_min_m": float(distance_m / duration_s * 60.0) if duration_s > 0 else 0.0,
                "avg_speed_mps": float(distance_m / duration_s) if duration_s > 0 else 0.0,
                "max_speed_mps": float(max(speeds)) if speeds else 0.0,
                "sustained_top_speed_mps": float(sustained_top),
                "sustained_top_speed_raw_mps": float(sustained_top_raw),
                "sustained_speed_valid_window_s": float(sustained_valid_windows / fps),
                "top_speed_capped": bool(top_speed_capped),
                "max_accel_mps2": float(robust_accel_max),
                "max_decel_mps2": float(robust_decel_min),
                "accel_capped": bool(accel_capped),
                "accel_efforts_count": int(accel_efforts),
                "decel_efforts_count": int(decel_efforts),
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
