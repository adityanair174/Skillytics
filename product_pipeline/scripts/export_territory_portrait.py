#!/usr/bin/env python3
"""Export an animated "territory portrait" from a pipeline run.

Reads the fused field map timeline (continuous player positions in metres)
plus the ball timeline and produces a single self-contained HTML file:
two team-coloured territory blankets computed from actual player influence,
a possession-front seam, player/ball motion, and a momentum pulse.

Unlike event-data portraits (touch/pass proxies), territory here is computed
directly from where players are, every frame.

Usage:
    python3 product_pipeline/scripts/export_territory_portrait.py \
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
GOALKEEPER = "goalkeeper"

# Matches color_for_player_assignment (BGR (255,120,60)/(60,90,255)) as RGB hex.
TEAM_COLORS = {TEAM_A: "#3C78FF", TEAM_B: "#FF5A3C", GOALKEEPER: "#FFD700"}

KEYFRAME_HZ = 4.0
GRID_CELL_M = 0.75
INFLUENCE_SIGMA_M = 3.2
# Density scale: one player standing on a cell contributes kernel weight 1.0.
DENSITY_FULL_ALPHA = 0.9
TEMPORAL_SIGMA_S = 0.7
MOMENTUM_SIGMA_S = 2.5
BALL_GAP_BRIDGE_S = 1.0


def _load_json(path: Path):
    with path.open() as fh:
        return json.load(fh)


def _gaussian_smooth_time(values: np.ndarray, sigma_frames: float) -> np.ndarray:
    """Zero-phase Gaussian smoothing along axis 0 (offline, non-causal)."""
    if sigma_frames <= 0.0 or values.shape[0] < 2:
        return values
    radius = max(1, int(round(3.0 * sigma_frames)))
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (xs / sigma_frames) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate(
        [values[:1].repeat(radius, axis=0), values, values[-1:].repeat(radius, axis=0)],
        axis=0,
    )
    flat = padded.reshape(padded.shape[0], -1)
    out = np.empty((values.shape[0], flat.shape[1]), dtype=np.float64)
    for col in range(flat.shape[1]):
        out[:, col] = np.convolve(flat[:, col], kernel, mode="valid")
    return out.reshape(values.shape)


def _collect_keyframe_players(frames, frame_indices):
    """Per keyframe: list of (gid, team_id, x_m, y_m) for blanket-relevant roles."""
    by_aligned = {int(f.get("aligned_frame_index", -1)): f for f in frames}
    keyframes = []
    for frame_idx in frame_indices:
        frame = by_aligned.get(frame_idx)
        rows = []
        if frame:
            for player in frame.get("players", []):
                team_id = str(player.get("team_id"))
                if team_id not in (TEAM_A, TEAM_B, GOALKEEPER):
                    continue
                x_m, y_m = player.get("x_m"), player.get("y_m")
                gid = player.get("global_player_id")
                if x_m is None or y_m is None or gid is None:
                    continue
                rows.append((int(gid), team_id, float(x_m), float(y_m)))
        keyframes.append(rows)
    return keyframes


def _team_influence(points_xy: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    field = np.zeros(grid_x.shape, dtype=np.float64)
    inv_two_sigma_sq = 1.0 / (2.0 * INFLUENCE_SIGMA_M**2)
    for x_m, y_m in points_xy:
        d_sq = (grid_x - x_m) ** 2 + (grid_y - y_m) ** 2
        field += np.exp(-d_sq * inv_two_sigma_sq)
    return field


def _interpolate_ball(ball_rows, frame_indices, fps: float):
    """Ball xy per keyframe; linear across gaps up to BALL_GAP_BRIDGE_S, else None."""
    detected = [
        (int(r["aligned_frame_index"]), float(r["ball_xy_m"][0]), float(r["ball_xy_m"][1]))
        for r in ball_rows
        if r.get("ball_detected") and r.get("ball_xy_m") is not None
    ]
    if not detected:
        return [None] * len(frame_indices)
    det_frames = np.array([d[0] for d in detected], dtype=np.float64)
    max_gap = BALL_GAP_BRIDGE_S * fps
    out = []
    for frame_idx in frame_indices:
        pos = np.searchsorted(det_frames, frame_idx)
        lo = detected[pos - 1] if pos > 0 else None
        hi = detected[pos] if pos < len(detected) else None
        if lo and lo[0] == frame_idx:
            out.append((lo[1], lo[2]))
        elif lo and hi and (hi[0] - lo[0]) <= max_gap:
            t = (frame_idx - lo[0]) / (hi[0] - lo[0])
            out.append((lo[1] + t * (hi[1] - lo[1]), lo[2] + t * (hi[2] - lo[2])))
        elif lo and (frame_idx - lo[0]) <= max_gap / 2:
            out.append((lo[1], lo[2]))
        elif hi and (hi[0] - frame_idx) <= max_gap / 2:
            out.append((hi[1], hi[2]))
        else:
            out.append(None)
    return out


def build_portrait(
    run_dir: Path,
    *,
    kf_hz: float = KEYFRAME_HZ,
    grid_cell_m: float = GRID_CELL_M,
) -> dict:
    manifest = _load_json(run_dir / "run_manifest.json")
    field = manifest.get("field") or {}
    length_m = float(field.get("length_m", 37.25))
    width_m = float(field.get("width_m", 27.75))
    fps = float(
        ((manifest.get("settings") or {}).get("identity") or {}).get("fps", 30.0)
    )

    timeline = _load_json(run_dir / "field_map_timeline_polished.json")
    frames = timeline.get("frames", [])
    if not frames:
        raise SystemExit(f"No frames in {run_dir}/field_map_timeline_polished.json")
    ball_rows = _load_json(run_dir / "ball_timeline.json")

    n_frames = max(int(f.get("aligned_frame_index", 0)) for f in frames) + 1
    duration_s = n_frames / fps
    n_kf = max(2, int(math.floor(duration_s * kf_hz)))
    frame_indices = [
        min(n_frames - 1, int(round(i / kf_hz * fps))) for i in range(n_kf)
    ]

    nx = int(math.ceil(length_m / grid_cell_m))
    ny = int(math.ceil(width_m / grid_cell_m))
    cell_xs = (np.arange(nx) + 0.5) * grid_cell_m
    cell_ys = (np.arange(ny) + 0.5) * grid_cell_m
    grid_x, grid_y = np.meshgrid(cell_xs, cell_ys)  # shape (ny, nx)

    kf_players = _collect_keyframe_players(frames, frame_indices)

    control = np.zeros((n_kf, ny, nx), dtype=np.float64)
    density = np.zeros((n_kf, ny, nx), dtype=np.float64)
    for i, rows in enumerate(kf_players):
        pts_a = np.array([(x, y) for _, t, x, y in rows if t == TEAM_A], dtype=np.float64).reshape(-1, 2)
        pts_b = np.array([(x, y) for _, t, x, y in rows if t == TEAM_B], dtype=np.float64).reshape(-1, 2)
        infl_a = _team_influence(pts_a, grid_x, grid_y)
        infl_b = _team_influence(pts_b, grid_x, grid_y)
        total = infl_a + infl_b
        control[i] = (infl_a - infl_b) / (total + 1e-6)
        density[i] = np.clip(total / DENSITY_FULL_ALPHA, 0.0, 1.0)

    sigma_kf = TEMPORAL_SIGMA_S * kf_hz
    control = _gaussian_smooth_time(control, sigma_kf)
    density = _gaussian_smooth_time(density, sigma_kf)

    ball_kf = _interpolate_ball(ball_rows, frame_indices, fps)

    # Attack direction: the team defending the lower-x half attacks toward high x.
    mean_x = {TEAM_A: [], TEAM_B: []}
    for rows in kf_players:
        for _, team_id, x_m, _y in rows:
            if team_id in mean_x:
                mean_x[team_id].append(x_m)
    a_attacks_right = float(np.mean(mean_x[TEAM_A] or [length_m / 2])) <= float(
        np.mean(mean_x[TEAM_B] or [length_m / 2])
    )
    dir_a = 1.0 if a_attacks_right else -1.0

    territory_term = control.reshape(n_kf, -1).mean(axis=1)
    ball_term = np.zeros(n_kf)
    last = 0.0
    for i, ball in enumerate(ball_kf):
        if ball is not None:
            last = (2.0 * ball[0] / length_m - 1.0) * dir_a
        ball_term[i] = last
    momentum = 0.65 * territory_term / (np.abs(territory_term).max() + 1e-9) + 0.35 * ball_term
    momentum = _gaussian_smooth_time(
        momentum.reshape(-1, 1), MOMENTUM_SIGMA_S * kf_hz
    ).reshape(-1)
    momentum = np.clip(momentum / (np.abs(momentum).max() + 1e-9), -1.0, 1.0)

    # Territory share: fraction of influenced cells each team controls.
    territory_a = np.full(n_kf, 0.5)
    for i in range(n_kf):
        occupied = density[i] > 0.05
        a_cells = int(np.sum(occupied & (control[i] > 0.08)))
        b_cells = int(np.sum(occupied & (control[i] < -0.08)))
        if a_cells + b_cells:
            territory_a[i] = a_cells / (a_cells + b_cells)
    territory_a = _gaussian_smooth_time(territory_a.reshape(-1, 1), sigma_kf).reshape(-1)

    def _shape_series(team_id: str) -> np.ndarray:
        """Per keyframe [depth, width, cx, cy, spread]; gaps carry last value."""
        rows_out = np.full((n_kf, 5), np.nan)
        for i, rows in enumerate(kf_players):
            pts = np.array([(x, y) for _, t, x, y in rows if t == team_id])
            if len(pts) < 3:
                continue
            diffs = pts[:, None, :] - pts[None, :, :]
            spread = float(
                np.sqrt((diffs**2).sum(-1)).sum() / (len(pts) * (len(pts) - 1))
            )
            rows_out[i] = [
                pts[:, 0].max() - pts[:, 0].min(),
                pts[:, 1].max() - pts[:, 1].min(),
                pts[:, 0].mean(),
                pts[:, 1].mean(),
                spread,
            ]
        valid = [i for i in range(n_kf) if not np.isnan(rows_out[i, 0])]
        if not valid:
            return np.zeros((n_kf, 5))
        rows_out[: valid[0]] = rows_out[valid[0]]
        for i in range(valid[0] + 1, n_kf):
            if np.isnan(rows_out[i, 0]):
                rows_out[i] = rows_out[i - 1]
        return _gaussian_smooth_time(rows_out, sigma_kf)

    shape_a = _shape_series(TEAM_A)
    shape_b = _shape_series(TEAM_B)

    def _encode_grid(arr01: np.ndarray) -> str:
        return base64.b64encode(
            np.clip(np.round(arr01 * 255.0), 0, 255).astype(np.uint8).tobytes()
        ).decode("ascii")

    team_codes = {TEAM_A: 0, TEAM_B: 1, GOALKEEPER: 2}
    players_out = [
        [[gid, team_codes[t], round(x, 2), round(y, 2)] for gid, t, x, y in rows]
        for rows in kf_players
    ]
    ball_out = [
        [round(b[0], 2), round(b[1], 2)] if b is not None else None for b in ball_kf
    ]

    return {
        "meta": {
            "run": run_dir.name,
            "field": {"length_m": length_m, "width_m": width_m},
            "kf_hz": kf_hz,
            "n_kf": n_kf,
            "duration_s": round(duration_s, 2),
            "grid": {"nx": nx, "ny": ny, "cell_m": grid_cell_m},
            "teams": {
                "team_a": {"label": "Team A", "color": TEAM_COLORS[TEAM_A]},
                "team_b": {"label": "Team B", "color": TEAM_COLORS[TEAM_B]},
                "goalkeeper": {"label": "Keepers", "color": TEAM_COLORS[GOALKEEPER]},
            },
            "team_a_attacks_right": a_attacks_right,
            "source": "continuous player tracking (fused dual-camera field positions)",
        },
        "control_b64": [_encode_grid((control[i] + 1.0) / 2.0) for i in range(n_kf)],
        "density_b64": [_encode_grid(density[i]) for i in range(n_kf)],
        "momentum": [round(float(v), 3) for v in momentum],
        "territory_a": [round(float(v), 3) for v in territory_a],
        "shape": {
            "team_a": [[round(float(v), 2) for v in row] for row in shape_a],
            "team_b": [[round(float(v), 2) for v in row] for row in shape_b],
        },
        "players": players_out,
        "ball": ball_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="Output HTML path")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write raw portrait JSON here (no HTML) — e.g. for the website hero",
    )
    parser.add_argument("--kf-hz", type=float, default=KEYFRAME_HZ)
    parser.add_argument("--grid-cell-m", type=float, default=GRID_CELL_M)
    args = parser.parse_args()

    portrait = build_portrait(
        args.run_dir, kf_hz=args.kf_hz, grid_cell_m=args.grid_cell_m
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(portrait, separators=(",", ":")))
        print(
            f"Territory portrait JSON: {args.json_out} "
            f"({portrait['meta']['n_kf']} keyframes, {args.json_out.stat().st_size / 1e3:.0f} KB)"
        )
        return

    template_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "product_pipeline"
        / "assets"
        / "territory_portrait_template.html"
    )
    template = template_path.read_text()
    html = template.replace(
        "/*__PORTRAIT_DATA__*/", json.dumps(portrait, separators=(",", ":"))
    )

    out_path = args.out or (args.run_dir / "territory_portrait.html")
    out_path.write_text(html)
    print(
        f"Territory portrait: {out_path} "
        f"({portrait['meta']['n_kf']} keyframes, {out_path.stat().st_size / 1e6:.1f} MB)"
    )


if __name__ == "__main__":
    main()
