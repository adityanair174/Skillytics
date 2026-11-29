from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np

from .dead_ball_filter import counted
from .io_models import FieldSpec
from .team_detection import TEAM_ANALYTICS_IDS, color_for_player_assignment

# Leaderboards are a product surface for PLAYERS: rows must belong to a
# trusted team identity and carry enough truly-observed time to rank fairly
# against fully-tracked players. Gates are a share of the analyzed period so
# a 31-second fragment cannot rank in a 60-minute match; the absolute-seconds
# threshold survives only as a fallback when the analyzed duration is unknown.
LEADERBOARD_COVERAGE_GATE_PCT = {
    "distance": 70.0,
    "work_rate": 60.0,
    "speed": 40.0,
    "speed_zones": 70.0,
}
MIN_RATE_DURATION_S = 30.0

PITCH_BG = (30, 36, 32)
PITCH_LINE = (80, 205, 95)
PITCH_LINE_SOFT = (65, 150, 75)
TEXT = (238, 238, 238)
TEXT_MUTED = (165, 172, 168)
GRID = (62, 70, 64)
DEAD_BALL_TOUCH = (105, 110, 107)  # touches while the ball was dead: shown, not counted


def _field_to_pixel(
    x_m: float,
    y_m: float,
    field_spec: FieldSpec,
    margin_px: int,
    pixels_per_meter: float,
) -> Tuple[int, int]:
    x = min(max(float(x_m), 0.0), float(field_spec.length_m))
    y = min(max(float(y_m), 0.0), float(field_spec.width_m))
    return (
        int(round(margin_px + x * pixels_per_meter)),
        int(round(margin_px + y * pixels_per_meter)),
    )


def _pitch_canvas(
    field_spec: FieldSpec,
    *,
    pixels_per_meter: float = 24.0,
    margin_px: int = 44,
    extra_top_px: int = 42,
    extra_bottom_px: int = 18,
) -> np.ndarray:
    width_px = int(round(field_spec.length_m * pixels_per_meter)) + 2 * margin_px
    height_px = (
        int(round(field_spec.width_m * pixels_per_meter)) + 2 * margin_px + int(extra_top_px) + int(extra_bottom_px)
    )
    canvas = np.full((height_px, width_px, 3), PITCH_BG, dtype=np.uint8)
    field_tl = (margin_px, margin_px + extra_top_px)
    field_br = (
        margin_px + int(round(field_spec.length_m * pixels_per_meter)),
        margin_px + extra_top_px + int(round(field_spec.width_m * pixels_per_meter)),
    )
    cv2.rectangle(canvas, field_tl, field_br, PITCH_LINE, 2)

    center_x = margin_px + int(round((field_spec.length_m / 2.0) * pixels_per_meter))
    center_y = margin_px + extra_top_px + int(round((field_spec.width_m / 2.0) * pixels_per_meter))
    cv2.line(canvas, (center_x, field_tl[1]), (center_x, field_br[1]), PITCH_LINE_SOFT, 1)
    cv2.circle(canvas, (center_x, center_y), max(2, int(round(3.0 * pixels_per_meter))), PITCH_LINE_SOFT, 1)
    cv2.circle(canvas, (center_x, center_y), 2, PITCH_LINE, -1)

    goal_depth_px = max(4, int(round(0.55 * pixels_per_meter)))
    goal_width_px = max(14, int(round(3.7 * pixels_per_meter)))
    cv2.rectangle(
        canvas,
        (field_tl[0] - goal_depth_px, center_y - goal_width_px // 2),
        (field_tl[0], center_y + goal_width_px // 2),
        PITCH_LINE_SOFT,
        1,
    )
    cv2.rectangle(
        canvas,
        (field_br[0], center_y - goal_width_px // 2),
        (field_br[0] + goal_depth_px, center_y + goal_width_px // 2),
        PITCH_LINE_SOFT,
        1,
    )
    return canvas


def _draw_title(canvas: np.ndarray, title: str, subtitle: str | None = None) -> None:
    cv2.putText(canvas, title, (24, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, TEXT, 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(canvas, subtitle, (24, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.46, TEXT_MUTED, 1, cv2.LINE_AA)


def _write_placeholder(path: Path, title: str, message: str, size: Tuple[int, int] = (960, 360)) -> None:
    width, height = size
    canvas = np.full((height, width, 3), PITCH_BG, dtype=np.uint8)
    cv2.putText(canvas, title, (28, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.85, TEXT, 2, cv2.LINE_AA)
    cv2.putText(canvas, message, (28, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.52, TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def _metric_rows_by_gid(player_metrics: Sequence[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    rows: Dict[int, Dict[str, Any]] = {}
    for row in player_metrics:
        gid = row.get("global_player_id")
        if gid is not None:
            rows[int(gid)] = dict(row)
    return rows


def _player_label(gid: int, metrics_by_gid: Dict[int, Dict[str, Any]]) -> str:
    team_id = metrics_by_gid.get(int(gid), {}).get("team_id")
    if team_id:
        return f"G:{gid} {team_id}"
    return f"G:{gid}"


def _collect_player_points(
    field_map_timeline: Dict[str, Any] | None,
    *,
    allowed_team_ids: Iterable[str] | None = None,
    allowed_player_ids: Iterable[int] | None = None,
) -> List[Dict[str, Any]]:
    if not field_map_timeline:
        return []
    teams = {str(value) for value in allowed_team_ids} if allowed_team_ids is not None else None
    players = {int(value) for value in allowed_player_ids} if allowed_player_ids is not None else None
    points: List[Dict[str, Any]] = []
    for frame in field_map_timeline.get("frames", []):
        frame_idx = int(frame.get("aligned_frame_index", -1))
        for player in frame.get("players", []):
            gid = player.get("global_player_id")
            if gid is None:
                continue
            gid = int(gid)
            if players is not None and gid not in players:
                continue
            team_id = player.get("team_id")
            if teams is not None and str(team_id) not in teams:
                continue
            x_m = player.get("x_m")
            y_m = player.get("y_m")
            if x_m is None or y_m is None:
                continue
            points.append(
                {
                    "aligned_frame_index": frame_idx,
                    "global_player_id": gid,
                    "team_id": team_id,
                    "x_m": float(x_m),
                    "y_m": float(y_m),
                }
            )
    return points


def _write_heatmap(
    path: Path,
    field_spec: FieldSpec,
    points: Sequence[Dict[str, Any]],
    *,
    title: str,
    subtitle: str,
    pixels_per_meter: float = 24.0,
    margin_px: int = 44,
    extra_top_px: int = 64,
) -> Dict[str, Any]:
    canvas = _pitch_canvas(
        field_spec,
        pixels_per_meter=pixels_per_meter,
        margin_px=margin_px,
        extra_top_px=extra_top_px,
    )
    if not points:
        _draw_title(canvas, title, "No trusted field positions available.")
        cv2.imwrite(str(path), canvas)
        return {"point_count": 0, "peak_density": 0.0}

    heat = np.zeros(canvas.shape[:2], dtype=np.float32)
    for point in points:
        px, py = _field_to_pixel(
            point["x_m"],
            point["y_m"],
            field_spec,
            margin_px=margin_px,
            pixels_per_meter=pixels_per_meter,
        )
        py += extra_top_px
        if 0 <= py < heat.shape[0] and 0 <= px < heat.shape[1]:
            heat[py, px] += 1.0

    heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=18, sigmaY=18)
    peak = float(np.max(heat)) if heat.size else 0.0
    if peak > 0.0:
        norm = np.clip(heat / peak, 0.0, 1.0)
        color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        mask = norm > 0.035
        canvas[mask] = (0.42 * canvas[mask] + 0.58 * color[mask]).astype(np.uint8)
        canvas = cv2.addWeighted(
            canvas,
            0.92,
            _pitch_canvas(
                field_spec,
                pixels_per_meter=pixels_per_meter,
                margin_px=margin_px,
                extra_top_px=extra_top_px,
            ),
            0.08,
            0,
        )

    _draw_title(canvas, title, subtitle)
    cv2.imwrite(str(path), canvas)
    return {"point_count": int(len(points)), "peak_density": round(float(peak), 4)}


def _format_metric(value: Any, unit: str = "") -> str:
    if value is None:
        return "n/a"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(numeric) >= 100:
        text = f"{numeric:.0f}"
    elif abs(numeric) >= 10:
        text = f"{numeric:.1f}"
    else:
        text = f"{numeric:.2f}"
    return f"{text}{unit}"


def _write_bar_chart(
    path: Path,
    rows: Sequence[Dict[str, Any]],
    *,
    title: str,
    value_key: str,
    unit: str,
    metrics_by_gid: Dict[int, Dict[str, Any]],
    max_rows: int = 12,
    subtitle: str | None = None,
) -> None:
    rows = [row for row in rows if row.get(value_key) is not None]
    rows = sorted(rows, key=lambda row: float(row.get(value_key, 0.0)), reverse=True)[:max_rows]
    if not rows:
        _write_placeholder(path, title, f"No rows with {value_key}.")
        return

    width = 1120
    row_h = 44
    height = 110 + row_h * len(rows)
    canvas = np.full((height, width, 3), PITCH_BG, dtype=np.uint8)
    _draw_title(canvas, title, subtitle)
    left = 265
    right = width - 135
    max_value = max(float(row.get(value_key, 0.0)) for row in rows) or 1.0
    for i, row in enumerate(rows):
        y = 106 + i * row_h
        gid = int(row["global_player_id"])
        team_id = metrics_by_gid.get(gid, {}).get("team_id")
        color = color_for_player_assignment(gid, str(team_id) if team_id is not None else None)
        label = _player_label(gid, metrics_by_gid)
        value = float(row.get(value_key, 0.0))
        bar_w = int(round((right - left) * value / max_value))
        cv2.putText(canvas, label[:28], (26, y + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (left, y - 15), (right, y + 15), GRID, 1)
        cv2.rectangle(canvas, (left, y - 15), (left + bar_w, y + 15), color, -1)
        cv2.putText(
            canvas,
            _format_metric(value, unit),
            (right + 18, y + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            TEXT,
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(path), canvas)


def _write_speed_zone_chart(
    path: Path,
    rows: Sequence[Dict[str, Any]],
    *,
    metrics_by_gid: Dict[int, Dict[str, Any]],
    max_rows: int = 10,
) -> None:
    keys = [
        ("walk_distance_m", (85, 170, 95), "walk"),
        ("jog_distance_m", (60, 190, 230), "jog"),
        ("run_distance_m", (70, 125, 255), "run"),
        ("sprint_distance_m", (80, 80, 255), "sprint"),
    ]
    rows = sorted(rows, key=lambda row: float(row.get("distance_m", 0.0)), reverse=True)[:max_rows]
    if not rows:
        _write_placeholder(path, "Speed Zone Split", "No distance rows available.")
        return

    width = 1180
    row_h = 44
    height = 120 + row_h * len(rows)
    canvas = np.full((height, width, 3), PITCH_BG, dtype=np.uint8)
    _draw_title(canvas, "Speed Zone Split", "Distance bands: walk <2 m/s, jog 2-4, run 4-6, sprint >6")
    x = 28
    for _key, color, label in keys:
        cv2.rectangle(canvas, (x, 72), (x + 22, 92), color, -1)
        cv2.putText(canvas, label, (x + 30, 89), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)
        x += 135

    left = 265
    right = width - 120
    for i, row in enumerate(rows):
        y = 122 + i * row_h
        gid = int(row["global_player_id"])
        label = _player_label(gid, metrics_by_gid)
        total = sum(float(row.get(key, 0.0) or 0.0) for key, _color, _label in keys)
        total = total or 1.0
        cv2.putText(canvas, label[:28], (26, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT, 1, cv2.LINE_AA)
        cursor = left
        for key, color, _label in keys:
            value = float(row.get(key, 0.0) or 0.0)
            seg_w = int(round((right - left) * value / total))
            if seg_w > 0:
                cv2.rectangle(canvas, (cursor, y - 15), (cursor + seg_w, y + 15), color, -1)
            cursor += seg_w
        cv2.rectangle(canvas, (left, y - 15), (right, y + 15), GRID, 1)
        cv2.putText(
            canvas,
            _format_metric(row.get("distance_m"), "m"),
            (right + 18, y + 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            TEXT,
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(path), canvas)


def _team_color(team_id: Any, fallback_gid: int = 0) -> Tuple[int, int, int]:
    return color_for_player_assignment(fallback_gid, str(team_id) if team_id is not None else None)


def _write_possession_chart(path: Path, game_analytics: Dict[str, Any] | None) -> None:
    title = "Possession Summary"
    if not game_analytics:
        _write_placeholder(path, title, "Ball tracking and game analytics were not available for this run.")
        return
    team_stats = game_analytics.get("team_stats") or game_analytics.get("team_stats_raw") or {}
    if not team_stats:
        _write_placeholder(path, title, "No trusted team possession stats were produced.")
        return

    rows = sorted(team_stats.items(), key=lambda item: str(item[0]))
    width = 980
    height = 250 + 64 * len(rows)
    canvas = np.full((height, width, 3), PITCH_BG, dtype=np.uint8)
    summary = game_analytics.get("summary") or {}
    subtitle = (
        f"Touches {summary.get('total_touches', 0)} | passes {summary.get('total_passes', 0)} | "
        f"ball frames {summary.get('ball_detected_frames', 0)}"
    )
    _draw_title(canvas, title, subtitle)
    left = 230
    right = width - 160
    for i, (team_id, stats) in enumerate(rows):
        y = 104 + i * 64
        pct = float(stats.get("possession_pct", 0.0))
        bar_w = int(round((right - left) * min(max(pct, 0.0), 100.0) / 100.0))
        color = _team_color(team_id)
        cv2.putText(canvas, str(team_id), (32, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.58, TEXT, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (left, y - 18), (right, y + 18), GRID, 1)
        cv2.rectangle(canvas, (left, y - 18), (left + bar_w, y + 18), color, -1)
        cv2.putText(canvas, f"{pct:.1f}%", (right + 22, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT, 1, cv2.LINE_AA)

    quality = game_analytics.get("quality") or {}
    warnings = ", ".join(str(w) for w in quality.get("warnings", [])) or "none"
    cv2.putText(
        canvas,
        f"quality warnings: {warnings[:95]}",
        (32, height - 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(path), canvas)


def _write_touch_sequence(
    path: Path,
    game_analytics: Dict[str, Any] | None,
    metrics_by_gid: Dict[int, Dict[str, Any]],
) -> None:
    title = "Touch Sequence"
    events = list((game_analytics or {}).get("touch_events") or [])
    if not events:
        _write_placeholder(path, title, "No trusted touch events were produced.")
        return

    gids = sorted({int(event["player_id"]) for event in events})
    lanes = {gid: i for i, gid in enumerate(gids)}
    max_frame = max(int(event.get("segment_end_frame", event.get("aligned_frame_index", 0))) for event in events)
    min_frame = min(int(event.get("aligned_frame_index", 0)) for event in events)
    span = max(1, max_frame - min_frame)
    width = 1200
    lane_h = 42
    height = 104 + lane_h * len(gids)
    canvas = np.full((height, width, 3), PITCH_BG, dtype=np.uint8)
    dead = sum(1 for event in events if event.get("dead_ball"))
    subtitle = f"{len(events) - dead} touches from frame {min_frame} to {max_frame}"
    _draw_title(canvas, title, subtitle + (f"; {dead} more while the ball was dead (grey)" if dead else ""))
    left = 230
    right = width - 52
    for gid in gids:
        y = 90 + lanes[gid] * lane_h
        cv2.line(canvas, (left, y), (right, y), GRID, 1)
        cv2.putText(
            canvas,
            _player_label(gid, metrics_by_gid)[:24],
            (28, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            TEXT,
            1,
            cv2.LINE_AA,
        )
    for event in events:
        gid = int(event["player_id"])
        frame = int(event.get("aligned_frame_index", 0))
        end_frame = int(event.get("segment_end_frame", frame))
        x0 = left + int(round((frame - min_frame) / span * (right - left)))
        x1 = left + int(round((end_frame - min_frame) / span * (right - left)))
        y = 90 + lanes[gid] * lane_h
        team_id = metrics_by_gid.get(gid, {}).get("team_id")
        color = (
            DEAD_BALL_TOUCH
            if event.get("dead_ball")
            else color_for_player_assignment(gid, str(team_id) if team_id is not None else None)
        )
        cv2.line(canvas, (x0, y), (max(x1, x0 + 2), y), color, 5)
        cv2.circle(canvas, (x0, y), 6, color, -1)
    cv2.imwrite(str(path), canvas)


def _pass_xy(event: Dict[str, Any]) -> Tuple[List[float] | None, List[float] | None]:
    start = event.get("from_ball_xy_m") or event.get("from_xy_m")
    end = event.get("to_ball_xy_m") or event.get("to_xy_m")
    if start is None or end is None:
        return None, None
    return [float(start[0]), float(start[1])], [float(end[0]), float(end[1])]


def _write_pass_map(
    path: Path,
    field_spec: FieldSpec,
    game_analytics: Dict[str, Any] | None,
    metrics_by_gid: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    events = list((game_analytics or {}).get("pass_events") or [])
    canvas = _pitch_canvas(field_spec, pixels_per_meter=24.0, margin_px=44, extra_top_px=64)
    drawable = 0
    for event in events:
        start, end = _pass_xy(event)
        if start is None or end is None:
            continue
        drawable += 1
        from_player = int(event.get("from_player", 0))
        team_id = metrics_by_gid.get(from_player, {}).get("team_id") or event.get("from_team")
        if event.get("success") is False:
            color = (80, 80, 255)
        elif event.get("success") is None:
            color = (80, 185, 255)
        else:
            color = _team_color(team_id, from_player)
        x0, y0 = _field_to_pixel(start[0], start[1], field_spec, 44, 24.0)
        x1, y1 = _field_to_pixel(end[0], end[1], field_spec, 44, 24.0)
        y0 += 64
        y1 += 64
        cv2.arrowedLine(canvas, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA, tipLength=0.18)
        cv2.circle(canvas, (x0, y0), 3, color, -1)
    subtitle = f"{drawable}/{len(events)} passes with field coordinates"
    _draw_title(canvas, "Pass Map", subtitle)
    if not events:
        cv2.putText(
            canvas,
            "No trusted pass events were produced.",
            (28, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )
    elif drawable == 0:
        cv2.putText(
            canvas,
            "Pass events exist, but this run lacks pass coordinate fields.",
            (28, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(path), canvas)
    return {"pass_count": int(len(events)), "drawable_pass_count": int(drawable)}


def _write_passing_network(
    path: Path,
    field_spec: FieldSpec,
    game_analytics: Dict[str, Any] | None,
    metrics_by_gid: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    touches = counted((game_analytics or {}).get("touch_events") or [])  # where each player plays the ball
    passes = list((game_analytics or {}).get("pass_events") or [])
    canvas = _pitch_canvas(field_spec, pixels_per_meter=24.0, margin_px=44, extra_top_px=64)
    if not touches:
        _draw_title(canvas, "Passing Network", "No touch events available.")
        cv2.imwrite(str(path), canvas)
        return {"node_count": 0, "edge_count": 0}

    positions: Dict[int, List[np.ndarray]] = defaultdict(list)
    for event in touches:
        gid = int(event["player_id"])
        xy = event.get("player_xy_m") or event.get("ball_xy_m")
        if xy is not None:
            positions[gid].append(np.asarray(xy, dtype=np.float64))
    avg_pos = {gid: np.mean(np.stack(vals), axis=0) for gid, vals in positions.items() if vals}
    edges: Counter[Tuple[int, int]] = Counter()
    for event in passes:
        edges[(int(event.get("from_player", -1)), int(event.get("to_player", -1)))] += 1

    for (src, dst), count in edges.items():
        if src not in avg_pos or dst not in avg_pos:
            continue
        p0 = avg_pos[src]
        p1 = avg_pos[dst]
        x0, y0 = _field_to_pixel(float(p0[0]), float(p0[1]), field_spec, 44, 24.0)
        x1, y1 = _field_to_pixel(float(p1[0]), float(p1[1]), field_spec, 44, 24.0)
        y0 += 64
        y1 += 64
        thickness = max(1, min(8, int(count)))
        cv2.line(canvas, (x0, y0), (x1, y1), (150, 185, 230), thickness, cv2.LINE_AA)

    touch_counts = Counter(int(event["player_id"]) for event in touches)
    for gid, pos in avg_pos.items():
        x, y = _field_to_pixel(float(pos[0]), float(pos[1]), field_spec, 44, 24.0)
        y += 64
        team_id = metrics_by_gid.get(gid, {}).get("team_id")
        color = color_for_player_assignment(gid, str(team_id) if team_id is not None else None)
        radius = max(7, min(19, 6 + touch_counts[gid]))
        cv2.circle(canvas, (x, y), radius, color, -1)
        cv2.circle(canvas, (x, y), radius + 2, TEXT, 1)
        cv2.putText(canvas, f"G{gid}", (x + radius + 4, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT, 1, cv2.LINE_AA)

    _draw_title(canvas, "Passing Network", f"{len(avg_pos)} players with touches | {sum(edges.values())} pass links")
    cv2.imwrite(str(path), canvas)
    return {"node_count": int(len(avg_pos)), "edge_count": int(len(edges))}


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], preferred: Sequence[str]) -> None:
    keys = list(preferred)
    seen = set(keys)
    for row in rows:
        for key in row.keys():
            if key not in seen:
                keys.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in keys})


def _is_trusted_player(row: Dict[str, Any]) -> bool:
    """A confirmed team player, or in a practice session (no sides) a confirmed core player."""
    if str(row.get("team_id")) in TEAM_ANALYTICS_IDS:
        return True
    return row.get("team_assignment_source") == "practice_session" and row.get("is_core_player") is True


def _trusted_metric_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rows eligible for consumer leaderboards: confirmed players only.

    Referees/staff (non_player), goalkeepers, identities the team classifier
    could not assign, and practice spectators or passers-by rank high on raw
    movement metrics but must not appear on player-facing charts.
    """
    return [row for row in rows if _is_trusted_player(row)]


def _coverage_time_s(row: Dict[str, Any]) -> float:
    observed = row.get("observed_time_s")
    if observed is not None:
        return float(observed)
    return float(row.get("duration_s", 0.0) or 0.0)


def _rows_passing_coverage_gate(
    rows: Sequence[Dict[str, Any]],
    analyzed_duration_s: float | None,
    gate_pct: float,
) -> List[Dict[str, Any]]:
    if analyzed_duration_s is not None and analyzed_duration_s > 0:
        return [row for row in rows if 100.0 * _coverage_time_s(row) / analyzed_duration_s >= gate_pct]
    return [row for row in rows if _coverage_time_s(row) >= MIN_RATE_DURATION_S]


def _coverage_gate_label(analyzed_duration_s: float | None, gate_pct: float) -> str:
    if analyzed_duration_s is not None and analyzed_duration_s > 0:
        return f">={gate_pct:.0f}% coverage"
    return f">={MIN_RATE_DURATION_S:.0f}s observed"


def _excluded_identity_counts(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        if _is_trusted_player(row):
            continue
        if row.get("team_assignment_source") == "practice_session":
            counts[str(row.get("practice_filtered_reason") or "not_core_player")] += 1
            continue
        team_id = row.get("team_id")
        counts[str(team_id) if team_id is not None else "unassigned"] += 1
    return {key: int(value) for key, value in sorted(counts.items())}


def _leaderboard(rows: Sequence[Dict[str, Any]], key: str, limit: int = 10) -> List[Dict[str, Any]]:
    out = []
    for row in sorted(rows, key=lambda item: float(item.get(key, 0.0) or 0.0), reverse=True)[:limit]:
        out.append(
            {
                "global_player_id": int(row["global_player_id"]),
                "team_id": row.get("team_id"),
                key: float(row.get(key, 0.0) or 0.0),
            }
        )
    return out


def export_analytics_visuals(
    output_dir: Path,
    *,
    field_spec: FieldSpec,
    field_map_timeline: Dict[str, Any] | None,
    player_metrics: Sequence[Dict[str, Any]],
    game_analytics: Dict[str, Any] | None = None,
    ball_timeline: Sequence[Dict[str, Any]] | None = None,
    max_player_heatmaps: int | None = None,
    analyzed_duration_s: float | None = None,
) -> Dict[str, Any]:
    out_dir = output_dir / "analytics_visuals"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_rows = [dict(row) for row in player_metrics]
    metrics_by_gid = _metric_rows_by_gid(metrics_rows)
    files: Dict[str, str] = {}
    summaries: Dict[str, Any] = {}

    all_points = _collect_player_points(field_map_timeline)
    heatmap_path = out_dir / "all_players_heatmap.png"
    summaries["all_players_heatmap"] = _write_heatmap(
        heatmap_path,
        field_spec,
        all_points,
        title="All Players Heatmap",
        subtitle=f"{len(all_points)} trusted player positions",
    )
    files["all_players_heatmap_png"] = str(heatmap_path)

    team_counts = Counter(str(point.get("team_id")) for point in all_points if point.get("team_id") is not None)
    for team_id in sorted(team_counts):
        if team_id not in TEAM_ANALYTICS_IDS:
            continue
        path = out_dir / f"{team_id}_heatmap.png"
        summaries[f"{team_id}_heatmap"] = _write_heatmap(
            path,
            field_spec,
            _collect_player_points(field_map_timeline, allowed_team_ids={team_id}),
            title=f"{team_id.replace('_', ' ').title()} Heatmap",
            subtitle=f"{team_counts[team_id]} trusted positions",
        )
        files[f"{team_id}_heatmap_png"] = str(path)

    # Individual heatmaps are a product surface for PLAYERS: refs, keepers and
    # unlabeled fragments rank high on raw distance but do not belong here.
    # Every confirmed player gets one, because the post-game report links each
    # player's heatmap by id (a cap left later players "available" with no image).
    for stale in out_dir.glob("player_*_heatmap.png"):
        stale.unlink()
    practice = any(row.get("team_assignment_source") == "practice_session" for row in metrics_rows)
    top_players = [
        int(row["global_player_id"])
        for row in sorted(metrics_rows, key=lambda item: float(item.get("distance_m", 0.0) or 0.0), reverse=True)
        if row.get("global_player_id") is not None and _is_trusted_player(row)
    ][:max_player_heatmaps]
    for gid in top_players:
        path = out_dir / f"player_{gid}_heatmap.png"
        points = _collect_player_points(field_map_timeline, allowed_player_ids={gid})
        team_id = str(metrics_by_gid.get(gid, {}).get("team_id") or "").replace("_", " ").title()
        summaries[f"player_{gid}_heatmap"] = _write_heatmap(
            path,
            field_spec,
            points,
            title=f"Player G:{gid} Heatmap",
            subtitle=f"{team_id or 'Practice'} - {len(points)} trusted positions",
        )
        files[f"player_{gid}_heatmap_png"] = str(path)

    trusted_rows = _trusted_metric_rows(metrics_rows)
    excluded_counts = _excluded_identity_counts(metrics_rows)
    excluded_total = sum(excluded_counts.values())
    distance_rows = _rows_passing_coverage_gate(
        trusted_rows, analyzed_duration_s, LEADERBOARD_COVERAGE_GATE_PCT["distance"]
    )
    low_coverage_total = len(trusted_rows) - len(distance_rows)
    distance_gate_label = _coverage_gate_label(analyzed_duration_s, LEADERBOARD_COVERAGE_GATE_PCT["distance"])
    players_label = "Practice players" if practice else "Team players"
    hidden_label = "spectators/passers-by" if practice else "refs/keepers/unassigned"
    trust_subtitle = (
        f"{players_label} {distance_gate_label} - "
        f"{excluded_total} untrusted identities hidden ({hidden_label})"
        + (f", {low_coverage_total} low-coverage" if low_coverage_total else "")
    )

    distance_path = out_dir / "distance_leaderboard.png"
    _write_bar_chart(
        distance_path,
        distance_rows,
        title="Distance Leaderboard",
        value_key="distance_m",
        unit="m",
        metrics_by_gid=metrics_by_gid,
        subtitle=trust_subtitle,
    )
    files["distance_leaderboard_png"] = str(distance_path)

    speed_rows = _rows_passing_coverage_gate(trusted_rows, analyzed_duration_s, LEADERBOARD_COVERAGE_GATE_PCT["speed"])
    has_sustained = any("sustained_top_speed_mps" in row for row in speed_rows)
    if has_sustained:
        # A capped sustained value is a recorded event, never a chartable
        # performance number.
        speed_rows = [row for row in speed_rows if row.get("top_speed_capped") is not True]
    speed_key = "sustained_top_speed_mps" if has_sustained else "max_speed_mps"
    speed_title = "Top Speed (1s sustained)" if has_sustained else "Max Speed Leaderboard"
    speed_gate_label = _coverage_gate_label(analyzed_duration_s, LEADERBOARD_COVERAGE_GATE_PCT["speed"])
    speed_path = out_dir / "max_speed_leaderboard.png"
    _write_bar_chart(
        speed_path,
        speed_rows,
        title=speed_title,
        value_key=speed_key,
        unit="m/s",
        metrics_by_gid=metrics_by_gid,
        subtitle=(
            f"{players_label} {speed_gate_label}, capped values withheld - {excluded_total} untrusted identities hidden"
        ),
    )
    files["max_speed_leaderboard_png"] = str(speed_path)

    rate_rows = [
        row
        for row in _rows_passing_coverage_gate(
            trusted_rows, analyzed_duration_s, LEADERBOARD_COVERAGE_GATE_PCT["work_rate"]
        )
        if row.get("distance_per_min_m") is not None
    ]
    rate_gate_label = _coverage_gate_label(analyzed_duration_s, LEADERBOARD_COVERAGE_GATE_PCT["work_rate"])
    work_rate_path = out_dir / "work_rate_leaderboard.png"
    _write_bar_chart(
        work_rate_path,
        rate_rows,
        title="Work Rate Leaderboard",
        value_key="distance_per_min_m",
        unit="m/min",
        metrics_by_gid=metrics_by_gid,
        subtitle=f"Distance per observed minute - players {rate_gate_label} only",
    )
    files["work_rate_leaderboard_png"] = str(work_rate_path)

    zone_rows = _rows_passing_coverage_gate(
        trusted_rows, analyzed_duration_s, LEADERBOARD_COVERAGE_GATE_PCT["speed_zones"]
    )
    zones_path = out_dir / "speed_zone_split.png"
    _write_speed_zone_chart(zones_path, zone_rows, metrics_by_gid=metrics_by_gid)
    files["speed_zone_split_png"] = str(zones_path)

    possession_path = out_dir / "possession_summary.png"
    _write_possession_chart(possession_path, game_analytics)
    files["possession_summary_png"] = str(possession_path)

    touch_path = out_dir / "touch_sequence.png"
    _write_touch_sequence(touch_path, game_analytics, metrics_by_gid)
    files["touch_sequence_png"] = str(touch_path)

    pass_map_path = out_dir / "pass_map.png"
    summaries["pass_map"] = _write_pass_map(pass_map_path, field_spec, game_analytics, metrics_by_gid)
    files["pass_map_png"] = str(pass_map_path)

    network_path = out_dir / "passing_network.png"
    summaries["passing_network"] = _write_passing_network(network_path, field_spec, game_analytics, metrics_by_gid)
    files["passing_network_png"] = str(network_path)

    touch_rows = list((game_analytics or {}).get("touch_events") or [])
    pass_rows = list((game_analytics or {}).get("pass_events") or [])
    touch_csv = out_dir / "touch_events.csv"
    pass_csv = out_dir / "pass_events.csv"
    _write_csv(
        touch_csv,
        touch_rows,
        [
            "aligned_frame_index",
            "segment_end_frame",
            "segment_length_frames",
            "player_id",
            "ball_xy_m",
            "player_xy_m",
            "distance_m",
        ],
    )
    _write_csv(
        pass_csv,
        pass_rows,
        [
            "from_frame",
            "to_frame",
            "frame_gap_frames",
            "from_player",
            "to_player",
            "from_team",
            "to_team",
            "same_team",
            "distance_m",
            "pass_type",
            "success",
            "from_ball_xy_m",
            "to_ball_xy_m",
        ],
    )
    files["touch_events_csv"] = str(touch_csv)
    files["pass_events_csv"] = str(pass_csv)

    summary = {
        "player_count": int(len(metrics_rows)),
        "trusted_player_count": int(len(trusted_rows)),
        "charted_player_count": int(len(distance_rows)),
        "coverage_gates": {
            "analyzed_duration_s": analyzed_duration_s,
            "gates_pct": dict(LEADERBOARD_COVERAGE_GATE_PCT),
            "fallback_min_observed_s": (None if analyzed_duration_s else MIN_RATE_DURATION_S),
        },
        "excluded_identity_counts": excluded_counts,
        "trusted_position_count": int(len(all_points)),
        "team_position_counts": {team: int(count) for team, count in sorted(team_counts.items())},
        "distance_leaderboard": _leaderboard(distance_rows, "distance_m"),
        "max_speed_leaderboard": _leaderboard(speed_rows, speed_key),
        "work_rate_leaderboard": _leaderboard(rate_rows, "distance_per_min_m"),
        "game_analytics_summary": dict((game_analytics or {}).get("summary") or {}),
        "game_analytics_quality": dict((game_analytics or {}).get("quality") or {}),
        "ball_detected_frames": int(sum(1 for row in (ball_timeline or []) if row.get("ball_detected"))),
        "visual_summaries": summaries,
    }

    artifact_scope = {
        "audience": "operator_debug",
        "contains_raw_projection_values": True,
        "customer_publishable": False,
    }
    manifest = {
        "version": "analytics_visuals_v1",
        "directory": str(out_dir),
        "artifact_scope": artifact_scope,
        "files": files,
        "summary": summary,
    }
    manifest_path = out_dir / "analytics_visuals_manifest.json"
    files["analytics_visuals_manifest_json"] = str(manifest_path)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "version": "analytics_visuals_v1",
        "directory": str(out_dir),
        "manifest_path": str(manifest_path),
        "artifact_scope": artifact_scope,
        "files": files,
        "summary": summary,
    }
