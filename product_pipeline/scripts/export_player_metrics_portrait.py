#!/usr/bin/env python3
"""Export a per-player metrics portrait from a pipeline run.

For every core player this renders, into one self-contained HTML dashboard:
an occupancy heatmap in team colours, run/sprint bursts drawn where they
happened on the pitch (the "work-rate map"), and the player's stat line
(distance, speeds, zone split, touches/passes).

Speed zones match distance_metrics.py: walk < 2, jog 2-4, run 4-6,
sprint > 6 m/s.

Usage:
    python3 product_pipeline/scripts/export_player_metrics_portrait.py \
        --run-dir output/game4_prokick_90s_production_v4
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path

import numpy as np

TEAM_A = "team_a"
TEAM_B = "team_b"
TEAM_COLORS = {TEAM_A: "#3C78FF", TEAM_B: "#FF5A3C"}

GRID_CELL_M = 0.4
HEAT_SIGMA_M = 1.6
SEGMENT_GAP_FRAMES = 10
BURST_MIN_STEPS = 3
RUN_SPEED_MPS = 4.0
SPRINT_SPEED_MPS = 6.0
# Small-sided pitch: sustained speeds above this are ID-swap/jitter artifacts.
MAX_PLAUSIBLE_SPEED_MPS = 9.5
# An effort = acceleration sustained over a window (sports-science convention),
# not a single inter-frame step, which is jitter-dominated. Speeds get an extra
# smoothing pass first: tracking jitter at 30 fps swamps per-step acceleration.
ACCEL_EFFORT_MPS2 = 2.5
ACCEL_WINDOW_S = 0.5
ACCEL_SPEED_SMOOTH_S = 0.5
# A grid cell counts as visited once its accumulated occupancy kernel ~= one
# pass within a sigma of the cell.
COVERAGE_HEAT_THRESHOLD = 1.0


def _load_json(path: Path):
    with path.open() as fh:
        return json.load(fh)


def _median3(points: np.ndarray) -> np.ndarray:
    if len(points) < 3:
        return points
    padded = np.concatenate([points[:1], points, points[-1:]])
    return np.array([np.median(padded[i : i + 3], axis=0) for i in range(len(points))])


def _mean_window(values: np.ndarray, window: int = 5) -> np.ndarray:
    if len(values) < window:
        return values
    half = window // 2
    padded = np.concatenate([values[:1].repeat(half, axis=0), values, values[-1:].repeat(half, axis=0)])
    kernel = np.ones(window) / window
    if padded.ndim == 1:
        return np.convolve(padded, kernel, mode="valid")
    return np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(padded.shape[1])], axis=1)


def _player_samples(frames, gid: int):
    """Sorted (aligned_frame_index, x_m, y_m) for one global player id."""
    samples = []
    for frame in frames:
        for player in frame.get("players", []):
            if player.get("global_player_id") == gid:
                x_m, y_m = player.get("x_m"), player.get("y_m")
                if x_m is not None and y_m is not None:
                    samples.append((int(frame["aligned_frame_index"]), float(x_m), float(y_m)))
    samples.sort()
    return samples


def _segments(samples):
    """Split samples into contiguous segments at tracking gaps."""
    segs, cur = [], []
    for sample in samples:
        if cur and sample[0] - cur[-1][0] > SEGMENT_GAP_FRAMES:
            segs.append(cur)
            cur = []
        cur.append(sample)
    if cur:
        segs.append(cur)
    return [s for s in segs if len(s) >= 3]


def _count_efforts(mask: np.ndarray) -> int:
    """Number of maximal True runs (overlapping windows merge into one effort)."""
    count, i = 0, 0
    while i < len(mask):
        if not mask[i]:
            i += 1
            continue
        while i < len(mask) and mask[i]:
            i += 1
        count += 1
    return count


def _analyze_player(samples, fps: float, grid_shape, grid_x, grid_y):
    """Heat grid (0..1), bursts, smoothed top speed, effort counts, coverage."""
    heat = np.zeros(grid_shape, dtype=np.float64)
    bursts = []
    top_speed = 0.0
    accel_efforts = 0
    decel_efforts = 0
    inv_two_sigma_sq = 1.0 / (2.0 * HEAT_SIGMA_M**2)

    for seg in _segments(samples):
        seg_frames = np.array([s[0] for s in seg], dtype=np.float64)
        pos = _mean_window(_median3(np.array([[s[1], s[2]] for s in seg])))
        for x_m, y_m in pos[:: max(1, int(fps // 10))]:
            heat += np.exp(-((grid_x - x_m) ** 2 + (grid_y - y_m) ** 2) * inv_two_sigma_sq)

        steps = np.diff(pos, axis=0)
        dts = np.diff(seg_frames) / fps
        speeds = np.linalg.norm(steps, axis=1) / np.maximum(dts, 1e-6)
        speeds = np.where(speeds > MAX_PLAUSIBLE_SPEED_MPS, 0.0, speeds)
        speeds = _mean_window(speeds)
        if len(speeds):
            top_speed = max(top_speed, float(speeds.max()))
        k = max(3, int(round(ACCEL_WINDOW_S * fps)))
        if len(speeds) > k:
            speeds_acc = _mean_window(speeds, max(3, int(round(ACCEL_SPEED_SMOOTH_S * fps))))
            t = np.cumsum(np.concatenate([[0.0], dts]))[: len(speeds_acc)]
            span = np.maximum(t[k:] - t[:-k], 1e-6)
            accel_w = (speeds_acc[k:] - speeds_acc[:-k]) / span
            accel_efforts += _count_efforts(accel_w >= ACCEL_EFFORT_MPS2)
            decel_efforts += _count_efforts(accel_w <= -ACCEL_EFFORT_MPS2)

        fast = speeds >= RUN_SPEED_MPS
        i = 0
        while i < len(fast):
            if not fast[i]:
                i += 1
                continue
            j = i
            while j < len(fast) and fast[j]:
                j += 1
            if j - i >= BURST_MIN_STEPS:
                peak = float(speeds[i:j].max())
                poly = [[round(float(x), 2), round(float(y), 2)] for x, y in pos[i : j + 1 : 2]]
                if len(poly) >= 2:
                    bursts.append(
                        {
                            "zone": "sprint" if peak >= SPRINT_SPEED_MPS else "run",
                            "peak_mps": round(peak, 2),
                            "path": poly,
                        }
                    )
            i = j

    coverage = float(np.sum(heat >= COVERAGE_HEAT_THRESHOLD)) / heat.size
    peak_heat = heat.max()
    if peak_heat > 0:
        heat = heat / peak_heat
    return heat, bursts, top_speed, accel_efforts, decel_efforts, coverage


def _avg_position(samples) -> dict:
    """Mean position with 1-sigma covariance ellipse (radii + rotation)."""
    pts = np.array([[s[1], s[2]] for s in samples])
    mean = pts.mean(axis=0)
    if len(pts) < 3:
        return {"x": round(float(mean[0]), 2), "y": round(float(mean[1]), 2), "rx": 1.0, "ry": 1.0, "deg": 0.0}
    evals, evecs = np.linalg.eigh(np.cov(pts.T))
    return {
        "x": round(float(mean[0]), 2),
        "y": round(float(mean[1]), 2),
        "rx": round(float(np.sqrt(max(evals[1], 1e-6))), 2),
        "ry": round(float(np.sqrt(max(evals[0], 1e-6))), 2),
        "deg": round(float(np.degrees(np.arctan2(evecs[1, 1], evecs[0, 1]))), 1),
    }


def build_portrait(run_dir: Path) -> dict:
    manifest = _load_json(run_dir / "run_manifest.json")
    field = manifest.get("field") or {}
    length_m = float(field.get("length_m", 37.25))
    width_m = float(field.get("width_m", 27.75))
    fps = float(((manifest.get("settings") or {}).get("identity") or {}).get("fps", 30.0))

    timeline = _load_json(run_dir / "field_map_timeline_polished.json")
    frames = timeline.get("frames", [])
    metrics_rows = _load_json(run_dir / "player_metrics.json")

    core = [
        row
        for row in metrics_rows
        if row.get("is_core_player") and str(row.get("team_id")) in (TEAM_A, TEAM_B)
    ]
    core.sort(key=lambda r: (str(r["team_id"]), -float(r.get("distance_m", 0.0))))

    nx = int(math.ceil(length_m / GRID_CELL_M))
    ny = int(math.ceil(width_m / GRID_CELL_M))
    cell_xs = (np.arange(nx) + 0.5) * GRID_CELL_M
    cell_ys = (np.arange(ny) + 0.5) * GRID_CELL_M
    grid_x, grid_y = np.meshgrid(cell_xs, cell_ys)

    players_out = []
    for row in core:
        gid = int(row["global_player_id"])
        samples = _player_samples(frames, gid)
        if len(samples) < 10:
            continue
        heat, bursts, top_speed, accel_efforts, decel_efforts, coverage = _analyze_player(
            samples, fps, (ny, nx), grid_x, grid_y
        )
        players_out.append(
            {
                "gid": gid,
                "team": str(row["team_id"]),
                "avg_pos": _avg_position(samples),
                "heat_b64": base64.b64encode(
                    np.clip(np.round(heat * 255.0), 0, 255).astype(np.uint8).tobytes()
                ).decode("ascii"),
                "bursts": bursts,
                "metrics": {
                    "distance_m": round(float(row.get("distance_m", 0.0)), 1),
                    "avg_speed_mps": round(float(row.get("avg_speed_mps", 0.0)), 2),
                    # Raw pipeline max is jitter-prone; display the smoothed one.
                    "max_speed_mps": round(float(row.get("max_speed_mps", 0.0)), 2),
                    "top_speed_smoothed_mps": round(top_speed, 2),
                    "accel_efforts": accel_efforts,
                    "decel_efforts": decel_efforts,
                    "coverage_pct": round(coverage * 100.0, 1),
                    "walk_m": round(float(row.get("walk_distance_m", 0.0)), 1),
                    "jog_m": round(float(row.get("jog_distance_m", 0.0)), 1),
                    "run_m": round(float(row.get("run_distance_m", 0.0)), 1),
                    "sprint_m": round(float(row.get("sprint_distance_m", 0.0)), 1),
                    "duration_s": round(float(row.get("duration_s", 0.0)), 1),
                    "touches": int(row.get("touches", 0)),
                    "passes_attempted": int(row.get("passes_attempted", 0)),
                    "passes_completed": int(row.get("passes_completed", 0)),
                },
            }
        )

    return {
        "meta": {
            "run": run_dir.name,
            "field": {"length_m": length_m, "width_m": width_m},
            "grid": {"nx": nx, "ny": ny, "cell_m": GRID_CELL_M},
            "teams": {
                "team_a": {"label": "Team A", "color": TEAM_COLORS[TEAM_A]},
                "team_b": {"label": "Team B", "color": TEAM_COLORS[TEAM_B]},
            },
            "zones_mps": {"walk": [0, 2], "jog": [2, 4], "run": [4, 6], "sprint": [6, None]},
            "source": "continuous player tracking (fused dual-camera field positions)",
        },
        "players": players_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="Output HTML path")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write raw portrait JSON here (no HTML) — e.g. for the website",
    )
    args = parser.parse_args()

    portrait = build_portrait(args.run_dir)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(portrait, separators=(",", ":")))
        print(
            f"Player metrics JSON: {args.json_out} "
            f"({len(portrait['players'])} players, {args.json_out.stat().st_size / 1e3:.0f} KB)"
        )
        return

    template_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "product_pipeline"
        / "assets"
        / "player_metrics_portrait_template.html"
    )
    html = template_path.read_text().replace(
        "/*__PORTRAIT_DATA__*/", json.dumps(portrait, separators=(",", ":"))
    )
    out_path = args.out or (args.run_dir / "player_metrics_portrait.html")
    out_path.write_text(html)
    print(
        f"Player metrics portrait: {out_path} "
        f"({len(portrait['players'])} players, {out_path.stat().st_size / 1e6:.1f} MB)"
    )


if __name__ == "__main__":
    main()
