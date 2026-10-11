from __future__ import annotations

from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

import cv2
import numpy as np

from .io_models import FieldSpec
from .pipeline_constants import (
    FIELD_MAP_FUSION_MODE_DUAL_CAMERA_CONFIDENCE_WEIGHTED,
    FIELD_MAP_FUSION_MODE_SINGLE_CAMERA_FILTERED,
    FIELD_MAP_TRUST_STATE_BEST_BY_WEIGHT_DISAGREEMENT,
    FIELD_MAP_TRUST_STATE_SINGLE_CAMERA_EXACT,
    FUSION_DECISION_BEST_BY_WEIGHT,
    FUSION_DECISION_FUSED_AGREE,
    FUSION_DECISION_LEFT_ONLY,
    FUSION_DECISION_RIGHT_ONLY,
    FUSION_DECISION_UNSUPPORTED,
    PROJECTION_QUALITY_DEGRADED,
    PROJECTION_QUALITY_EXACT,
    PROJECTION_QUALITY_UNSUPPORTED,
    camera_degraded_fusion_decision,
    camera_only_fusion_decision,
    classify_field_map_trust_state,
)
from .team_detection import (
    GOALKEEPER,
    TEAM_A,
    TEAM_B,
    UNASSIGNED,
    color_for_player_assignment,
)

_TEAM_LEGEND_LABELS = (
    (TEAM_A, "Team A"),
    (TEAM_B, "Team B"),
    (GOALKEEPER, "Goalkeeper"),
    (UNASSIGNED, "Unassigned"),
)


def validate_product_team_render_info(info: Mapping[str, Any]) -> None:
    if str(info.get("render_style")) != "product":
        raise RuntimeError("Seeded team render did not use render_style='product'")
    legend = info.get("team_legend")
    if not isinstance(legend, Mapping) or not bool(legend.get("requested")) or not bool(legend.get("enabled")):
        raise RuntimeError("Seeded team render did not emit an enabled product team legend")
    roles = legend.get("roles")
    if not isinstance(roles, list):
        raise RuntimeError("Seeded team render returned invalid team legend metadata")
    role_map = {
        str(row.get("team_id")): row for row in roles if isinstance(row, Mapping) and row.get("team_id") is not None
    }
    expected_labels = {team_id: label for team_id, label in _TEAM_LEGEND_LABELS}
    missing = {TEAM_A, TEAM_B} - set(role_map)
    if missing:
        raise RuntimeError("Seeded team render legend is missing: " + ", ".join(sorted(missing)))
    for team_id in (TEAM_A, TEAM_B):
        actual_label = str(role_map[team_id].get("label"))
        if actual_label != expected_labels[team_id]:
            raise RuntimeError(
                f"Seeded team render legend has the wrong {team_id} label: "
                f"{actual_label!r} != {expected_labels[team_id]!r}"
            )
        actual_color = [int(value) for value in role_map[team_id].get("color_bgr", [])]
        expected_color = list(color_for_player_assignment(0, team_id))
        if actual_color != expected_color:
            raise RuntimeError(
                f"Seeded team render legend has the wrong {team_id} color: {actual_color!r} != {expected_color!r}"
            )


def _color_for_player(global_id: int, team_id: str | None) -> Tuple[int, int, int]:
    return color_for_player_assignment(int(global_id), str(team_id) if team_id is not None else None)


def _team_legend_entries(
    frames: Iterable[Dict[str, Any]],
    *,
    allowed_projection_qualities: set[str],
    allowed_trust_states: set[str] | None,
) -> List[Dict[str, Any]]:
    """Return canonical legend entries for roles that can appear in the render."""
    present_roles: set[str] = set()
    supported_roles = {team_id for team_id, _label in _TEAM_LEGEND_LABELS}
    for frame in frames:
        for player in frame.get("players", []):
            projection_quality = str(player.get("projection_quality") or PROJECTION_QUALITY_EXACT)
            if projection_quality not in allowed_projection_qualities:
                continue
            trust_state = str(
                player.get("trust_state")
                or classify_field_map_trust_state(
                    player.get("projection_quality"),
                    player.get("fusion_decision"),
                )
            )
            if allowed_trust_states is not None and trust_state not in allowed_trust_states:
                continue
            team_id = str(player.get("team_id") or "")
            if team_id in supported_roles:
                present_roles.add(team_id)

    return [
        {
            "team_id": team_id,
            "label": label,
            "color_bgr": color_for_player_assignment(0, team_id),
        }
        for team_id, label in _TEAM_LEGEND_LABELS
        if team_id in present_roles
    ]


def _draw_team_legend(canvas: np.ndarray, entries: List[Dict[str, Any]]) -> None:
    """Draw a compact, wrapping role legend inside the bottom field margin."""
    if not entries:
        return

    height_px, width_px = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.42
    text_thickness = 1
    dot_radius = 4
    dot_text_gap = 5
    item_gap = 12
    side_padding = 8
    row_step = 17
    max_row_width = max(1, width_px - (2 * side_padding))

    measured: List[Tuple[Dict[str, Any], int, int]] = []
    for entry in entries:
        (text_width, text_height), _baseline = cv2.getTextSize(
            str(entry["label"]),
            font,
            font_scale,
            text_thickness,
        )
        item_width = (2 * dot_radius) + dot_text_gap + int(text_width)
        measured.append((entry, item_width, int(text_height)))

    rows: List[List[Tuple[Dict[str, Any], int, int]]] = [[]]
    row_widths = [0]
    for item in measured:
        proposed_width = row_widths[-1] + (item_gap if rows[-1] else 0) + item[1]
        if rows[-1] and proposed_width > max_row_width:
            rows.append([item])
            row_widths.append(item[1])
        else:
            rows[-1].append(item)
            row_widths[-1] = proposed_width

    final_baseline_y = height_px - 12
    first_baseline_y = final_baseline_y - (len(rows) - 1) * row_step
    panel_left = width_px - side_padding - max(row_widths) - 6
    panel_top = first_baseline_y - max(item[2] for item in measured) - 5
    cv2.rectangle(
        canvas,
        (max(2, panel_left), max(2, panel_top)),
        (width_px - 2, min(height_px - 2, final_baseline_y + 5)),
        (28, 31, 29),
        -1,
    )

    for row_index, (row, row_width) in enumerate(zip(rows, row_widths)):
        baseline_y = first_baseline_y + row_index * row_step
        x = max(side_padding, width_px - side_padding - row_width)
        for entry, item_width, text_height in row:
            dot_center = (x + dot_radius, baseline_y - max(2, text_height // 2))
            color = tuple(int(channel) for channel in entry["color_bgr"])
            cv2.circle(canvas, dot_center, dot_radius, color, -1)
            cv2.putText(
                canvas,
                str(entry["label"]),
                (x + (2 * dot_radius) + dot_text_gap, baseline_y),
                font,
                font_scale,
                (245, 245, 245),
                text_thickness,
                cv2.LINE_AA,
            )
            x += item_width + item_gap


def _camera_weight(camera_id: str, camera_rmse_m: Dict[str, float] | None) -> float:
    if not camera_rmse_m:
        return 1.0
    rmse = float(camera_rmse_m.get(camera_id, 0.25))
    return 1.0 / max(rmse, 0.05)


def _projection_quality_rank(value: str | None) -> int:
    quality = str(value or PROJECTION_QUALITY_EXACT)
    if quality == PROJECTION_QUALITY_EXACT:
        return 2
    if quality == PROJECTION_QUALITY_DEGRADED:
        return 1
    return 0


def _observation_weight(row: Dict[str, Any], camera_rmse_m: Dict[str, float] | None) -> float:
    cam = str(row.get("camera_id", "unknown"))
    score = max(float(row.get("score", 0.0)), 0.05)
    support_score = max(float(row.get("projection_support_score", 1.0)), 0.05)
    return _camera_weight(cam, camera_rmse_m) * score * support_score


def _fuse_frame_tracks(
    tracks: List[Dict[str, Any]],
    camera_rmse_m: Dict[str, float] | None = None,
    max_exact_fuse_distance_m: float = 2.0,
    camera_filter: str | None = None,
    require_on_field_player: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    filtered_off_field = 0
    for track in tracks:
        if camera_filter and str(track.get("camera_id", "")) != camera_filter:
            continue
        if require_on_field_player and track.get("on_field_player_candidate") is False:
            filtered_off_field += 1
            continue
        gid = track.get("global_player_id")
        xy = track.get("field_xy_m")
        if gid is None or not xy:
            continue
        if int(gid) < 0:
            continue
        grouped.setdefault(int(gid), []).append(track)

    players: List[Dict[str, Any]] = []
    exact_count = 0
    degraded_count = 0
    unsupported_count = 0
    for gid in sorted(grouped.keys()):
        obs = grouped[gid]
        exact_obs = [
            row
            for row in obs
            if str(row.get("projection_quality") or PROJECTION_QUALITY_EXACT) == PROJECTION_QUALITY_EXACT
        ]
        degraded_obs = [row for row in obs if str(row.get("projection_quality")) == PROJECTION_QUALITY_DEGRADED]

        if len(exact_obs) > 1:
            exact_obs.sort(key=lambda row: str(row.get("camera_id", "")))
        if len(degraded_obs) > 1:
            degraded_obs.sort(key=lambda row: str(row.get("camera_id", "")))

        chosen_obs: List[Dict[str, Any]] = []
        projection_quality = PROJECTION_QUALITY_UNSUPPORTED
        fusion_decision = FUSION_DECISION_UNSUPPORTED
        agreement_distance_m: float | None = None

        if len(exact_obs) >= 2:
            xy0 = np.asarray(exact_obs[0]["field_xy_m"], dtype=np.float64)
            xy1 = np.asarray(exact_obs[1]["field_xy_m"], dtype=np.float64)
            dist = float(np.linalg.norm(xy0 - xy1))
            agreement_distance_m = dist
            if dist <= float(max_exact_fuse_distance_m):
                chosen_obs = exact_obs
                fusion_decision = FUSION_DECISION_FUSED_AGREE
            else:
                chosen_obs = [max(exact_obs, key=lambda row: _observation_weight(row, camera_rmse_m))]
                fusion_decision = FUSION_DECISION_BEST_BY_WEIGHT
            projection_quality = PROJECTION_QUALITY_EXACT
        elif len(exact_obs) == 1:
            chosen_obs = exact_obs
            projection_quality = PROJECTION_QUALITY_EXACT
            cam = str(exact_obs[0].get("camera_id", "unknown"))
            fusion_decision = camera_only_fusion_decision(cam)
        elif len(degraded_obs) >= 1:
            chosen_obs = [max(degraded_obs, key=lambda row: _observation_weight(row, camera_rmse_m))]
            projection_quality = PROJECTION_QUALITY_DEGRADED
            cam = str(chosen_obs[0].get("camera_id", "unknown"))
            fusion_decision = camera_degraded_fusion_decision(cam)

        if not chosen_obs:
            unsupported_count += 1
            continue

        weights: List[float] = []
        xs: List[float] = []
        ys: List[float] = []
        camera_ids: List[str] = []
        support_scores: List[float] = []
        for row in chosen_obs:
            w = _observation_weight(row, camera_rmse_m)
            x_m = float(row["field_xy_m"][0])
            y_m = float(row["field_xy_m"][1])
            weights.append(w)
            xs.append(x_m)
            ys.append(y_m)
            camera_ids.append(str(row.get("camera_id", "unknown")))
            support_scores.append(float(row.get("projection_support_score", 1.0)))

        total_w = float(sum(weights))
        if total_w <= 0.0:
            unsupported_count += 1
            continue
        x_fused = float(sum(w * x for w, x in zip(weights, xs)) / total_w)
        y_fused = float(sum(w * y for w, y in zip(weights, ys)) / total_w)
        camera_ids = sorted(set(camera_ids))
        camera_support = "both" if len(camera_ids) > 1 else camera_ids[0]
        fused_support_score = float(sum(w * s for w, s in zip(weights, support_scores)) / total_w)

        if projection_quality == PROJECTION_QUALITY_EXACT:
            exact_count += 1
        else:
            degraded_count += 1
        trust_state = classify_field_map_trust_state(projection_quality, fusion_decision)

        players.append(
            {
                "global_player_id": int(gid),
                "x_m": x_fused,
                "y_m": y_fused,
                "projection_quality": projection_quality,
                "support_score": fused_support_score,
                "camera_ids": camera_ids,
                "camera_support": camera_support,
                "observation_count": len(obs),
                "fusion_decision": fusion_decision,
                "agreement_distance_m": agreement_distance_m,
                "trust_state": trust_state,
                "on_field_player_candidate": all(
                    row.get("on_field_player_candidate") is not False for row in chosen_obs
                ),
                "field_role": "on_field_player",
                "field_role_reasons": sorted(
                    {
                        str(row.get("field_role_reason"))
                        for row in chosen_obs
                        if row.get("field_role_reason") is not None
                    }
                ),
            }
        )

    counts = {
        "exact": int(exact_count),
        "degraded": int(degraded_count),
        "unsupported": int(unsupported_count),
        "total_groups": int(len(grouped)),
    }
    if filtered_off_field:
        counts["filtered_off_field_observations"] = int(filtered_off_field)
    return players, counts


def build_field_map_timeline(
    global_timeline: Dict[str, Any],
    camera_rmse_m: Dict[str, float] | None = None,
    max_exact_fuse_distance_m: float = 2.0,
    camera_filter: str | None = None,
    require_on_field_player: bool = False,
) -> Dict[str, Any]:
    frames_out: List[Dict[str, Any]] = []
    for frame in global_timeline.get("frames", []):
        players, player_counts = _fuse_frame_tracks(
            tracks=frame.get("tracks", []),
            camera_rmse_m=camera_rmse_m,
            max_exact_fuse_distance_m=float(max_exact_fuse_distance_m),
            camera_filter=camera_filter,
            require_on_field_player=bool(require_on_field_player),
        )
        frames_out.append(
            {
                "aligned_frame_index": int(frame.get("aligned_frame_index", -1)),
                "left_frame_index": int(frame.get("left_frame_index", -1)),
                "right_frame_index": int(frame.get("right_frame_index", -1)),
                "players": players,
                "player_counts": player_counts,
            }
        )

    active_cameras = 1 if camera_filter else 2
    mode = (
        FIELD_MAP_FUSION_MODE_SINGLE_CAMERA_FILTERED
        if camera_filter
        else FIELD_MAP_FUSION_MODE_DUAL_CAMERA_CONFIDENCE_WEIGHTED
    )
    return {
        "alignment": global_timeline.get("alignment", {}),
        "frames": frames_out,
        "fusion": {
            "mode": mode,
            "active_cameras": active_cameras,
            "camera_filter": camera_filter,
            "camera_rmse_m": dict(camera_rmse_m or {}),
            "max_exact_fuse_distance_m": float(max_exact_fuse_distance_m),
            "require_on_field_player": bool(require_on_field_player),
        },
    }


def compute_fusion_stats(field_map_timeline: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregate per-frame fusion decisions across the entire timeline."""
    decision_counts: Counter[str] = Counter()
    trust_state_counts: Counter[str] = Counter()
    agreement_distances: List[float] = []
    disagreement_distances: List[float] = []
    total_player_frames = 0

    for frame in field_map_timeline.get("frames", []):
        for player in frame.get("players", []):
            decision = str(player.get("fusion_decision", "unknown"))
            decision_counts[decision] += 1
            trust_state = str(
                player.get("trust_state")
                or classify_field_map_trust_state(
                    player.get("projection_quality"),
                    player.get("fusion_decision"),
                )
            )
            trust_state_counts[trust_state] += 1
            total_player_frames += 1
            dist = player.get("agreement_distance_m")
            if dist is not None:
                agreement_distances.append(float(dist))
                if decision == FUSION_DECISION_BEST_BY_WEIGHT:
                    disagreement_distances.append(float(dist))

    left_only = decision_counts.get(FUSION_DECISION_LEFT_ONLY, 0)
    right_only = decision_counts.get(FUSION_DECISION_RIGHT_ONLY, 0)
    fused_agree = decision_counts.get(FUSION_DECISION_FUSED_AGREE, 0)
    best_by_weight = decision_counts.get(FUSION_DECISION_BEST_BY_WEIGHT, 0)
    degraded = sum(v for k, v in decision_counts.items() if k.endswith("_degraded"))
    unsupported = decision_counts.get(FUSION_DECISION_UNSUPPORTED, 0)

    median_agreement_m: float | None = None
    p90_agreement_m: float | None = None
    median_disagreement_m: float | None = None
    p90_disagreement_m: float | None = None
    if agreement_distances:
        percentiles = np.percentile(np.asarray(agreement_distances, dtype=np.float64), [50, 90])
        median_agreement_m = round(float(percentiles[0]), 4)
        p90_agreement_m = round(float(percentiles[1]), 4)
    if disagreement_distances:
        disagreement_percentiles = np.percentile(np.asarray(disagreement_distances, dtype=np.float64), [50, 90])
        median_disagreement_m = round(float(disagreement_percentiles[0]), 4)
        p90_disagreement_m = round(float(disagreement_percentiles[1]), 4)

    return {
        "total_player_frames": int(total_player_frames),
        "left_only": int(left_only),
        "right_only": int(right_only),
        "fused_agree": int(fused_agree),
        "best_by_weight": int(best_by_weight),
        "disagreement_count": int(best_by_weight),
        "degraded": int(degraded),
        "unsupported": int(unsupported),
        "median_agreement_distance_m": median_agreement_m,
        "p90_agreement_distance_m": p90_agreement_m,
        "median_disagreement_distance_m": median_disagreement_m,
        "p90_disagreement_distance_m": p90_disagreement_m,
        "decision_counts": {k: int(v) for k, v in sorted(decision_counts.items())},
        "trust_state_counts": {k: int(v) for k, v in sorted(trust_state_counts.items())},
    }


def filter_field_map_timeline(
    field_map_timeline: Dict[str, Any],
    allowed_qualities: Iterable[str],
    allowed_trust_states: Iterable[str] | None = None,
) -> Dict[str, Any]:
    allowed = {str(value) for value in allowed_qualities}
    allowed_trust = {str(value) for value in allowed_trust_states} if allowed_trust_states is not None else None
    frames_out: List[Dict[str, Any]] = []
    for frame in field_map_timeline.get("frames", []):
        players: List[Dict[str, Any]] = []
        counts = {
            PROJECTION_QUALITY_EXACT: 0,
            PROJECTION_QUALITY_DEGRADED: 0,
            PROJECTION_QUALITY_UNSUPPORTED: int(frame.get("player_counts", {}).get("unsupported", 0)),
            "total_groups": int(frame.get("player_counts", {}).get("total_groups", 0)),
        }
        for player in frame.get("players", []):
            quality = str(player.get("projection_quality") or PROJECTION_QUALITY_EXACT)
            if quality not in allowed:
                continue
            trust_state = str(
                player.get("trust_state")
                or classify_field_map_trust_state(player.get("projection_quality"), player.get("fusion_decision"))
            )
            if allowed_trust is not None and trust_state not in allowed_trust:
                continue
            players.append(dict(player))
            counts[quality] = counts.get(quality, 0) + 1
        frames_out.append(
            {
                "aligned_frame_index": int(frame.get("aligned_frame_index", -1)),
                "left_frame_index": int(frame.get("left_frame_index", -1)),
                "right_frame_index": int(frame.get("right_frame_index", -1)),
                "players": players,
                "player_counts": counts,
            }
        )
    return {
        "alignment": field_map_timeline.get("alignment", {}),
        "frames": frames_out,
        "fusion": {
            **dict(field_map_timeline.get("fusion", {})),
            "allowed_projection_qualities": sorted(allowed),
            "allowed_trust_states": sorted(allowed_trust) if allowed_trust is not None else None,
        },
    }


def bridge_field_map_timeline(
    field_map_timeline: Dict[str, Any],
    *,
    max_gap_frames: int,
    fps: float = 30.0,
    max_bridge_speed_mps: float = 12.5,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fill per-identity gaps with interpolated positions so players never blink out.

    A player who exists must stay on the product minimap. For each global id,
    gaps of up to ``max_gap_frames`` between two real observations are filled
    with linearly interpolated entries (marked ``"bridged": true``). A gap
    whose implied speed exceeds ``max_bridge_speed_mps`` is NOT bridged: that
    is an identity switch or teleport, and painting it as a sprint would
    fabricate motion. Returns (bridged_timeline, stats).
    """
    frames = field_map_timeline.get("frames", [])
    observations: Dict[int, List[Tuple[int, int, Dict[str, Any]]]] = {}
    for position, frame in enumerate(frames):
        for player in frame.get("players", []):
            gid = int(player["global_player_id"])
            observations.setdefault(gid, []).append((position, int(frame.get("aligned_frame_index", position)), player))

    inserts: Dict[int, List[Dict[str, Any]]] = {}
    bridged_entries = 0
    bridged_gaps = 0
    skipped_speed_gaps = 0
    for gid, rows in observations.items():
        for (pos_a, _fa, player_a), (pos_b, _fb, player_b) in zip(rows, rows[1:]):
            gap = pos_b - pos_a
            if gap <= 1 or gap > int(max_gap_frames):
                continue
            ax, ay = float(player_a["x_m"]), float(player_a["y_m"])
            bx, by = float(player_b["x_m"]), float(player_b["y_m"])
            dt_s = gap / max(float(fps), 1e-6)
            speed = float(np.hypot(bx - ax, by - ay)) / dt_s if dt_s > 0 else 0.0
            if speed > float(max_bridge_speed_mps):
                skipped_speed_gaps += 1
                continue
            bridged_gaps += 1
            for step in range(1, gap):
                t = step / gap
                entry = dict(player_a)
                entry["x_m"] = ax + t * (bx - ax)
                entry["y_m"] = ay + t * (by - ay)
                entry["bridged"] = True
                inserts.setdefault(pos_a + step, []).append(entry)
                bridged_entries += 1

    frames_out: List[Dict[str, Any]] = []
    for position, frame in enumerate(frames):
        new_frame = dict(frame)
        extra = inserts.get(position)
        if extra:
            new_frame["players"] = list(frame.get("players", [])) + extra
        frames_out.append(new_frame)

    stats = {
        "max_gap_frames": int(max_gap_frames),
        "max_bridge_speed_mps": float(max_bridge_speed_mps),
        "bridged_gap_count": int(bridged_gaps),
        "bridged_entry_count": int(bridged_entries),
        "gaps_skipped_speed": int(skipped_speed_gaps),
    }
    return (
        {
            "alignment": field_map_timeline.get("alignment", {}),
            "frames": frames_out,
            "fusion": dict(field_map_timeline.get("fusion", {})),
        },
        stats,
    )


def compute_production_readiness(
    field_map_timeline: Dict[str, Any],
    *,
    fps: float = 30.0,
    min_identity_frames: int = 45,
    min_presence_ratio: float = 0.99,
    max_gap_s: float = 1.0,
    teleport_distance_m: float = 8.0,
    teleport_window_s: float = 1.0,
    identity_filter: Iterable[int] | None = None,
    calibration_validated: bool = False,
    calibration_validation_status: str = "unvalidated",
    continuity_gates: bool = True,
) -> Dict[str, Any]:
    """Score the render timeline against the production-minimap gates.

    ``continuity_gates=False`` (practice sessions) leaves presence and longest
    gap unenforced: people step off and come back, distance already splits at
    gaps, and the teleport and calibration gates still apply.

    Evaluated on sustained identities (>= min_identity_frames) over each
    identity's own active span (first to last observation): presence ratio,
    longest gap, and teleport count. These are the objective versions of
    "players never disappear and never jump".
    """
    frames = field_map_timeline.get("frames", [])
    total = len(frames)
    seen: Dict[int, List[Tuple[int, float, float]]] = {}
    for position, frame in enumerate(frames):
        for player in frame.get("players", []):
            gid = int(player["global_player_id"])
            seen.setdefault(gid, []).append((position, float(player["x_m"]), float(player["y_m"])))

    allowed_ids = {int(v) for v in identity_filter} if identity_filter is not None else None
    per_identity: List[Dict[str, Any]] = []
    teleports = 0
    for gid, rows in sorted(seen.items()):
        if allowed_ids is not None and gid not in allowed_ids:
            continue
        if len(rows) < int(min_identity_frames):
            continue
        span = rows[-1][0] - rows[0][0] + 1
        presence = len(rows) / span if span > 0 else 0.0
        longest_gap = 0
        for (pos_a, ax, ay), (pos_b, bx, by) in zip(rows, rows[1:]):
            gap = pos_b - pos_a
            longest_gap = max(longest_gap, gap - 1)
            if gap <= int(teleport_window_s * fps):
                if float(np.hypot(bx - ax, by - ay)) > float(teleport_distance_m):
                    teleports += 1
        per_identity.append(
            {
                "global_player_id": int(gid),
                "presence_ratio": round(float(presence), 4),
                "longest_gap_frames": int(longest_gap),
            }
        )

    presence_values = [row["presence_ratio"] for row in per_identity]
    worst_presence = min(presence_values) if presence_values else None
    longest_gap = max((row["longest_gap_frames"] for row in per_identity), default=0)
    gates = {
        "presence": (worst_presence is not None and worst_presence >= float(min_presence_ratio))
        if continuity_gates
        else None,
        "max_gap": longest_gap <= int(max_gap_s * fps) if continuity_gates else None,
        "teleports": teleports == 0,
        # Identity continuity says nothing about whether the metres those
        # identities are placed at are correct. Without held-out calibration
        # evidence the positions are unvalidated, so readiness is withheld
        # rather than inferred from tracking quality alone.
        "calibration_validated": bool(calibration_validated),
    }
    return {
        "frames_evaluated": int(total),
        "sustained_identity_count": len(per_identity),
        "mean_presence_ratio": round(float(np.mean(presence_values)), 4) if presence_values else None,
        "worst_presence_ratio": worst_presence,
        "longest_gap_frames": int(longest_gap),
        "teleport_count": int(teleports),
        "thresholds": {
            "min_identity_frames": int(min_identity_frames),
            "min_presence_ratio": float(min_presence_ratio),
            "max_gap_s": float(max_gap_s),
            "teleport_distance_m": float(teleport_distance_m),
        },
        "gates": gates,
        "continuity_gates": "enforced" if continuity_gates else "not_applicable_practice_session",
        "calibration_validation": str(calibration_validation_status),
        "passes": all(value for value in gates.values() if value is not None),
        "per_identity": per_identity,
    }


def compute_render_coverage_stats(field_map_timeline: Dict[str, Any]) -> Dict[str, Any]:
    rendered_counts: List[int] = []
    total_group_counts: List[int] = []
    rendered_fractions: List[float] = []

    for frame in field_map_timeline.get("frames", []):
        rendered = len(frame.get("players", []))
        total_groups = int(frame.get("player_counts", {}).get("total_groups", rendered))
        rendered_counts.append(rendered)
        total_group_counts.append(total_groups)
        if total_groups > 0:
            rendered_fractions.append(float(rendered / total_groups))

    mean_rendered_players = float(np.mean(rendered_counts)) if rendered_counts else 0.0
    mean_total_groups = float(np.mean(total_group_counts)) if total_group_counts else 0.0
    mean_rendered_fraction = float(np.mean(rendered_fractions)) if rendered_fractions else 0.0

    return {
        "frames": int(len(rendered_counts)),
        "mean_rendered_players_per_frame": round(mean_rendered_players, 4),
        "mean_total_groups_per_frame": round(mean_total_groups, 4),
        "mean_rendered_fraction": round(mean_rendered_fraction, 4),
        "frames_below_half_rendered_fraction": int(sum(1 for value in rendered_fractions if value < 0.5)),
        "frames_below_two_thirds_rendered_fraction": int(sum(1 for value in rendered_fractions if value < (2.0 / 3.0))),
    }


def field_map_timeline_to_track_timeline(field_map_timeline: Dict[str, Any]) -> Dict[str, Any]:
    frames_out: List[Dict[str, Any]] = []
    for frame in field_map_timeline.get("frames", []):
        tracks: List[Dict[str, Any]] = []
        for player in frame.get("players", []):
            tracks.append(
                {
                    "camera_id": str(player.get("camera_support", "fused")),
                    "frame_index": int(frame.get("aligned_frame_index", -1)),
                    "aligned_frame_index": int(frame.get("aligned_frame_index", -1)),
                    "global_player_id": int(player["global_player_id"]),
                    "field_xy_m": [float(player["x_m"]), float(player["y_m"])],
                    "score": float(player.get("support_score", 1.0)),
                    "projection_quality": str(player.get("projection_quality") or PROJECTION_QUALITY_EXACT),
                    "fusion_decision": str(player.get("fusion_decision") or FUSION_DECISION_UNSUPPORTED),
                    "trust_state": str(
                        player.get("trust_state")
                        or classify_field_map_trust_state(
                            player.get("projection_quality"), player.get("fusion_decision")
                        )
                    ),
                    "team_id": player.get("team_id"),
                    "team_assignment_source": player.get("team_assignment_source"),
                    "team_assignment_margin": player.get("team_assignment_margin"),
                    "is_core_player": player.get("is_core_player"),
                }
            )
        frames_out.append(
            {
                "aligned_frame_index": int(frame.get("aligned_frame_index", -1)),
                "left_frame_index": int(frame.get("left_frame_index", -1)),
                "right_frame_index": int(frame.get("right_frame_index", -1)),
                "tracks": tracks,
            }
        )
    return {
        "alignment": field_map_timeline.get("alignment", {}),
        "frames": frames_out,
    }


def _field_to_pixel(
    x_m: float,
    y_m: float,
    field_spec: FieldSpec,
    margin_px: int,
    pixels_per_meter: float,
) -> Tuple[int, int]:
    x_clamped = min(max(float(x_m), 0.0), field_spec.length_m)
    y_clamped = min(max(float(y_m), 0.0), field_spec.width_m)
    px = int(round(margin_px + x_clamped * pixels_per_meter))
    py = int(round(margin_px + y_clamped * pixels_per_meter))
    return px, py


def _display_persist_alpha(
    gap_frames: int,
    display_hold_frames: int,
    display_fade_frames: int,
) -> float:
    if gap_frames <= 0:
        return 1.0
    if gap_frames <= int(display_hold_frames):
        return 1.0
    fade_index = gap_frames - int(display_hold_frames)
    if int(display_fade_frames) <= 0 or fade_index > int(display_fade_frames):
        return 0.0
    return max(0.0, 1.0 - (float(fade_index) / float(display_fade_frames)))


def _is_display_bridgeable(
    projection_quality: str,
    trust_state: str,
    bridgeable_trust_states: set[str] | None,
) -> bool:
    if projection_quality != PROJECTION_QUALITY_EXACT:
        return False
    if bridgeable_trust_states is None:
        return True
    return trust_state in bridgeable_trust_states


def _build_field_canvas(
    field_spec: FieldSpec,
    pixels_per_meter: float,
    margin_px: int,
    pitch_style: str = "pipeline",
) -> np.ndarray:
    width_px = int(round(field_spec.length_m * pixels_per_meter)) + 2 * margin_px
    height_px = int(round(field_spec.width_m * pixels_per_meter)) + 2 * margin_px
    style = str(pitch_style or "pipeline").strip().lower()

    if style in {"claude", "claude_dark", "dark_pitch"}:
        canvas = np.full((height_px, width_px, 3), (28, 31, 29), dtype=np.uint8)
        line_color = (70, 190, 80)
        soft_line = (60, 150, 70)
        field_tl = (margin_px, margin_px)
        field_br = (
            margin_px + int(round(field_spec.length_m * pixels_per_meter)),
            margin_px + int(round(field_spec.width_m * pixels_per_meter)),
        )
        cv2.rectangle(canvas, field_tl, field_br, line_color, 2)

        center_x = margin_px + int(round((field_spec.length_m / 2.0) * pixels_per_meter))
        center_y = margin_px + int(round((field_spec.width_m / 2.0) * pixels_per_meter))
        cv2.line(canvas, (center_x, field_tl[1]), (center_x, field_br[1]), soft_line, 1)
        cv2.circle(canvas, (center_x, center_y), max(2, int(round(3.0 * pixels_per_meter))), soft_line, 1)
        cv2.circle(canvas, (center_x, center_y), 2, line_color, -1)

        goal_depth_px = max(4, int(round(0.55 * pixels_per_meter)))
        goal_width_px = max(16, int(round(3.7 * pixels_per_meter)))
        cv2.rectangle(
            canvas,
            (field_tl[0] - goal_depth_px, center_y - goal_width_px // 2),
            (field_tl[0], center_y + goal_width_px // 2),
            soft_line,
            1,
        )
        cv2.rectangle(
            canvas,
            (field_br[0], center_y - goal_width_px // 2),
            (field_br[0] + goal_depth_px, center_y + goal_width_px // 2),
            soft_line,
            1,
        )
        return canvas

    canvas = np.full((height_px, width_px, 3), (20, 80, 35), dtype=np.uint8)

    # Subtle horizontal striping to improve motion readability.
    stripe_h = max(14, int(round(1.5 * pixels_per_meter)))
    for y in range(0, height_px, stripe_h * 2):
        y2 = min(y + stripe_h, height_px)
        canvas[y:y2, :] = (24, 94, 42)

    field_tl = (margin_px, margin_px)
    field_br = (
        margin_px + int(round(field_spec.length_m * pixels_per_meter)),
        margin_px + int(round(field_spec.width_m * pixels_per_meter)),
    )
    cv2.rectangle(canvas, field_tl, field_br, (235, 235, 235), 2)

    # Center line and center spot.
    center_x = margin_px + int(round((field_spec.length_m / 2.0) * pixels_per_meter))
    cv2.line(canvas, (center_x, field_tl[1]), (center_x, field_br[1]), (220, 220, 220), 1)
    center_y = margin_px + int(round((field_spec.width_m / 2.0) * pixels_per_meter))
    cv2.circle(canvas, (center_x, center_y), 3, (235, 235, 235), -1)

    return canvas


def _ema_positions(
    frames: List[Dict[str, Any]],
    *,
    fps: float,
    max_speed_mps: float,
    alpha: float,
    reset_gap_frames: int,
) -> Dict[Tuple[int, int], Tuple[float, float]]:
    """One velocity-limited EMA pass; keyed by (aligned_frame_index, gid)."""
    state: Dict[int, Tuple[float, float, int]] = {}
    out: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for frame in frames:
        idx = int(frame.get("aligned_frame_index", -1))
        for player in frame.get("players", []):
            gid = int(player["global_player_id"])
            x, y = float(player["x_m"]), float(player["y_m"])
            prev = state.get(gid)
            if prev is None or abs(idx - prev[2]) > reset_gap_frames:
                sx, sy = x, y
            else:
                dt_s = max(1, abs(idx - prev[2])) / float(fps)
                max_step = float(max_speed_mps) * dt_s
                dx, dy = x - prev[0], y - prev[1]
                dist = (dx * dx + dy * dy) ** 0.5
                if dist > max_step > 0.0 and dist > 1e-9:
                    scale = max_step / dist
                    x_lim, y_lim = prev[0] + dx * scale, prev[1] + dy * scale
                else:
                    x_lim, y_lim = x, y
                sx = alpha * x_lim + (1.0 - alpha) * prev[0]
                sy = alpha * y_lim + (1.0 - alpha) * prev[1]
            state[gid] = (sx, sy, idx)
            out[(idx, gid)] = (sx, sy)
    return out


def smooth_field_map_timeline(
    field_map_timeline: Dict[str, Any],
    *,
    fps: float = 30.0,
    max_speed_mps: float = 10.0,
    alpha: float = 0.5,
    reset_gap_frames: int = 8,
    zero_lag: bool = False,
) -> Dict[str, Any]:
    """Velocity-limited EMA smoothing of rendered player positions, per global id.

    Two effects, both targeting minimap jumpiness without changing which players
    are present:
      * velocity limit: caps per-frame displacement to ``max_speed_mps`` so the
        2-3 m snaps caused by fusion switching the source camera (left<->right)
        are removed (a real player cannot move 2.8 m in 1/30 s).
      * EMA: blends toward the (clamped) new position to suppress sub-metre jitter
        from two-camera disagreement.

    Intended for the RENDER path only. Distance/speed metrics keep their own raw,
    separately-validated smoothing, so this does not double-smooth analytics.
    Original positions are preserved as ``x_m_raw`` / ``y_m_raw``.

    ``zero_lag`` runs the EMA forward AND backward over the (offline) timeline
    and averages the two passes — a zero-phase low-pass. Motion calms without
    dots trailing behind the play, which a stronger causal EMA would cause.
    """
    frames = list(field_map_timeline.get("frames", []))
    forward = _ema_positions(
        frames, fps=fps, max_speed_mps=max_speed_mps, alpha=alpha, reset_gap_frames=reset_gap_frames
    )
    backward = (
        _ema_positions(
            list(reversed(frames)), fps=fps, max_speed_mps=max_speed_mps, alpha=alpha, reset_gap_frames=reset_gap_frames
        )
        if zero_lag
        else None
    )
    out_frames: List[Dict[str, Any]] = []
    for frame in frames:
        idx = int(frame.get("aligned_frame_index", -1))
        new_players: List[Dict[str, Any]] = []
        for player in frame.get("players", []):
            gid = int(player["global_player_id"])
            x, y = float(player["x_m"]), float(player["y_m"])
            sx, sy = forward[(idx, gid)]
            if backward is not None:
                bx, by = backward[(idx, gid)]
                sx, sy = (sx + bx) / 2.0, (sy + by) / 2.0
            new_players.append({**player, "x_m": sx, "y_m": sy, "x_m_raw": x, "y_m_raw": y})
        out_frames.append({**frame, "players": new_players})
    return {**field_map_timeline, "frames": out_frames}


def export_field_map_overlay(
    field_map_timeline: Dict[str, Any],
    field_spec: FieldSpec,
    out_path: Path,
    fps: float = 30.0,
    trail_frames: int = 30,
    pixels_per_meter: float = 28.0,
    margin_px: int = 42,
    ball_timeline: List[Dict[str, Any]] | None = None,
    allowed_projection_qualities: Iterable[str] | None = (PROJECTION_QUALITY_EXACT,),
    allowed_trust_states: Iterable[str] | None = None,
    debug_annotations: bool = False,
    display_hold_frames: int = 0,
    display_fade_frames: int = 0,
    display_max_speed_mps: float | None = None,
    bridgeable_trust_states: Iterable[str] | None = None,
    pitch_style: str = "pipeline",
    render_style: str = "debug",
    ball_trail_frames: int | None = None,
    ball_display_max_speed_mps: float | None = None,
) -> Dict[str, Any]:
    # "product": player dots are solid and confidently styled — no "?" or "!"
    # suffixes and no faded player ghosts. The separate ball display timeline
    # may deliberately request a hollow marker for an auditable uncertain hit.
    product_style = str(render_style) == "product"
    frames = field_map_timeline.get("frames", [])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    allowed = {str(value) for value in (allowed_projection_qualities or (PROJECTION_QUALITY_EXACT,))}
    allowed_trust = {str(value) for value in allowed_trust_states} if allowed_trust_states is not None else None
    bridgeable_trust = (
        {str(value) for value in bridgeable_trust_states} if bridgeable_trust_states is not None else None
    )
    trail_frames = max(1, int(trail_frames))
    # Product callers that omit ball-specific arguments must still inherit the
    # promoted ball contract rather than the player's longer/slower trail.
    resolved_ball_trail_frames = (
        (15 if product_style else trail_frames) if ball_trail_frames is None else max(1, int(ball_trail_frames))
    )
    effective_ball_display_max_speed_mps = (
        (35.0 if product_style else display_max_speed_mps)
        if ball_display_max_speed_mps is None
        else float(ball_display_max_speed_mps)
    )
    display_hold_frames = max(0, int(display_hold_frames))
    display_fade_frames = max(0, int(display_fade_frames))
    max_persist_gap_frames = display_hold_frames + display_fade_frames

    team_legend_entries = (
        _team_legend_entries(
            frames,
            allowed_projection_qualities=allowed,
            allowed_trust_states=allowed_trust,
        )
        if product_style
        else []
    )

    base = _build_field_canvas(
        field_spec=field_spec,
        pixels_per_meter=float(pixels_per_meter),
        margin_px=int(margin_px),
        pitch_style=pitch_style,
    )
    _draw_team_legend(base, team_legend_entries)
    h, w = base.shape[:2]

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (w, h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open field-map video writer: {out_path}")

    # Index ball timeline by aligned frame for quick lookup
    ball_by_frame: Dict[int, Dict[str, Any]] = {}
    if ball_timeline:
        for bf in ball_timeline:
            if bf.get("ball_detected"):
                ball_by_frame[int(bf.get("aligned_frame_index", -1))] = bf

    # Store frame index with each point so "trail_frames" is an age in video
    # frames, not merely a count of intermittent detections.
    track_histories: Dict[int, Dict[str, Any]] = {}
    ball_trail: deque[Tuple[int, int, int]] = deque(maxlen=resolved_ball_trail_frames)
    last_ball_pixel: Tuple[int, int] | None = None
    last_ball_trail_frame: int = -1
    last_ball_trail_xy: Tuple[float, float] | None = None
    ball_gap_frames: int = 0  # frames since last real/interpolated ball position
    _BALL_GHOST_MAX_FRAMES = 12  # show ghost dot for up to this many frames after last known position
    _BALL_MARKER_PX = 8  # ball fill radius; larger than a player dot so possession never hides it
    _BALL_MARKER_OUTLINE_PX = 10
    _BALL_MARKER_RING_PX = 12
    ghost_player_frames = 0
    ghost_player_fade_frames = 0
    history_speed_resets = 0
    ball_trail_resets = 0
    ball_explicit_trail_reset_frames = 0
    ball_uncertain_frames = 0
    player_trail_points_appended = 0
    player_trail_points_expired = 0
    ball_trail_points_appended = 0
    ball_trail_points_expired = 0
    ball_trail_reset_reasons: Counter[str] = Counter()
    ball_uncertainty_reasons: Counter[str] = Counter()

    for frame_i, frame in enumerate(frames):
        aligned_idx = int(frame.get("aligned_frame_index", frame_i))
        canvas = base.copy()
        players = frame.get("players", [])
        visible_players: List[Dict[str, Any]] = []
        visible_ids: set[int] = set()

        for player in players:
            gid = int(player["global_player_id"])
            projection_quality = str(player.get("projection_quality") or PROJECTION_QUALITY_EXACT)
            trust_state = str(
                player.get("trust_state")
                or classify_field_map_trust_state(player.get("projection_quality"), player.get("fusion_decision"))
            )
            if projection_quality not in allowed:
                continue
            if allowed_trust is not None and trust_state not in allowed_trust:
                continue
            visible_players.append({**player, "_trust_state": trust_state})
            visible_ids.add(gid)
            px, py = _field_to_pixel(
                x_m=float(player["x_m"]),
                y_m=float(player["y_m"]),
                field_spec=field_spec,
                margin_px=margin_px,
                pixels_per_meter=pixels_per_meter,
            )
            state = track_histories.setdefault(
                gid,
                {
                    "pts": deque(),
                    "last_seen": -1,
                    "last_real_frame": -1,
                    "last_real_xy": None,
                    "last_real_px": None,
                    "last_bridgeable": False,
                    "team_id": None,
                },
            )
            previous_real_frame = int(state.get("last_real_frame", -1))
            previous_real_xy = state.get("last_real_xy")
            if (
                display_max_speed_mps is not None
                and display_max_speed_mps > 0.0
                and previous_real_frame >= 0
                and previous_real_xy is not None
                and aligned_idx - previous_real_frame > 1
            ):
                dt_s = float(aligned_idx - previous_real_frame) / max(float(fps), 1e-6)
                dist_m = float(
                    np.linalg.norm(
                        np.asarray([float(player["x_m"]), float(player["y_m"])], dtype=np.float64)
                        - np.asarray(previous_real_xy, dtype=np.float64)
                    )
                )
                if dt_s > 0.0 and (dist_m / dt_s) > float(display_max_speed_mps):
                    state["pts"].clear()
                    history_speed_resets += 1
            state["pts"].append((aligned_idx, px, py))
            player_trail_points_appended += 1
            state["last_seen"] = aligned_idx
            state["last_real_frame"] = aligned_idx
            state["last_real_xy"] = (float(player["x_m"]), float(player["y_m"]))
            state["last_real_px"] = (px, py)
            state["last_bridgeable"] = _is_display_bridgeable(
                projection_quality,
                trust_state,
                bridgeable_trust,
            )
            state["team_id"] = player.get("team_id")

        for gid, hist in track_histories.items():
            while hist["pts"] and aligned_idx - int(hist["pts"][0][0]) >= trail_frames:
                hist["pts"].popleft()
                player_trail_points_expired += 1
            if int(aligned_idx - int(hist["last_seen"])) > trail_frames:
                continue
            pts = [(px, py) for _frame_idx, px, py in hist["pts"]]
            if len(pts) >= 2:
                # Resolve per frame: roles are time-windowed (keeper slots), so a
                # cached first-seen color would freeze a stale role.
                color = _color_for_player(gid, hist.get("team_id"))
                cv2.polylines(canvas, [np.asarray(pts, dtype=np.int32)], False, color, 2)

        for player in visible_players:
            gid = int(player["global_player_id"])
            projection_quality = str(player.get("projection_quality") or PROJECTION_QUALITY_EXACT)
            trust_state = str(player.get("_trust_state"))
            px, py = _field_to_pixel(
                x_m=float(player["x_m"]),
                y_m=float(player["y_m"]),
                field_spec=field_spec,
                margin_px=margin_px,
                pixels_per_meter=pixels_per_meter,
            )
            color = _color_for_player(gid, player.get("team_id"))
            if product_style:
                radius = 5 if player.get("bridged") else 6
                cv2.circle(canvas, (px, py), radius, color, -1)
                label = f"G:{gid}"
                label_color = color
                thickness = 1
            elif trust_state == FIELD_MAP_TRUST_STATE_BEST_BY_WEIGHT_DISAGREEMENT:
                disagreement_m = player.get("agreement_distance_m")
                cv2.circle(canvas, (px, py), 7, (0, 165, 255), 2)
                cv2.circle(canvas, (px, py), 3, (0, 215, 255), -1)
                label = f"G:{gid}!{float(disagreement_m):.1f}m" if disagreement_m is not None else f"G:{gid}!"
                label_color = (0, 165, 255)
                thickness = 2 if debug_annotations else 1
            elif projection_quality == PROJECTION_QUALITY_DEGRADED:
                faded = tuple(int(0.45 * c + 90) for c in color)
                cv2.circle(canvas, (px, py), 4, faded, -1)
                label = f"G:{gid}?"
                label_color = faded
                thickness = 1
            elif trust_state == FIELD_MAP_TRUST_STATE_SINGLE_CAMERA_EXACT and debug_annotations:
                cv2.circle(canvas, (px, py), 6, color, -1)
                cv2.circle(canvas, (px, py), 8, (235, 235, 235), 1)
                label = f"G:{gid}"
                label_color = color
                thickness = 2
            else:
                cv2.circle(canvas, (px, py), 6, color, -1)
                label = f"G:{gid}"
                label_color = color
                thickness = 2
            cv2.putText(
                canvas,
                label,
                (px + 8, py - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                label_color,
                thickness,
            )

        if max_persist_gap_frames > 0:
            for gid, hist in track_histories.items():
                if gid in visible_ids or not bool(hist.get("last_bridgeable")):
                    continue
                last_real_frame = int(hist.get("last_real_frame", -1))
                last_real_px = hist.get("last_real_px")
                if last_real_frame < 0 or last_real_px is None:
                    continue
                gap_frames = int(aligned_idx - last_real_frame)
                if gap_frames <= 0 or gap_frames > max_persist_gap_frames:
                    continue
                alpha = _display_persist_alpha(
                    gap_frames=gap_frames,
                    display_hold_frames=display_hold_frames,
                    display_fade_frames=display_fade_frames,
                )
                if alpha <= 0.0:
                    continue
                ghost_player_frames += 1
                if gap_frames > display_hold_frames:
                    ghost_player_fade_frames += 1
                fill = (
                    int(round(200 * alpha)),
                    int(round(220 * alpha)),
                    int(round(235 * alpha)),
                )
                ring = (
                    int(round(90 * alpha)),
                    int(round(170 * alpha)),
                    int(round(255 * alpha)),
                )
                radius = 5 if gap_frames <= display_hold_frames else 4
                cv2.circle(canvas, last_real_px, radius, fill, -1 if gap_frames <= display_hold_frames else 1)
                cv2.circle(canvas, last_real_px, radius + 2, ring, 1)

        # Draw ball trail — always visible; ghost dot shown for up to _BALL_GHOST_MAX_FRAMES after last hit
        while ball_trail and aligned_idx - int(ball_trail[0][0]) >= resolved_ball_trail_frames:
            ball_trail.popleft()
            ball_trail_points_expired += 1
        if not ball_trail and last_ball_trail_frame >= 0:
            last_ball_trail_frame = -1
            last_ball_trail_xy = None
        ball_frame = ball_by_frame.get(aligned_idx)
        ball_frame_pixel: Tuple[int, int] | None = None
        if ball_frame:
            bx_m, by_m = ball_frame["ball_xy_m"]
            current_ball_xy = (float(bx_m), float(by_m))
            trail_eligible = ball_frame.get("display_trail_eligible") is not False
            explicit_trail_reset = bool(ball_frame.get("display_trail_reset"))
            reset_reason: str | None = None
            if explicit_trail_reset:
                ball_explicit_trail_reset_frames += 1
                reset_reason = str(
                    ball_frame.get("display_trail_reset_reason")
                    or ("trail_ineligible" if not trail_eligible else "display_request")
                )
            elif not trail_eligible:
                reset_reason = "trail_ineligible"
            elif last_ball_trail_frame >= 0:
                gap_since_ball = int(aligned_idx - last_ball_trail_frame)
                if gap_since_ball > 1:
                    reset_reason = "missing_frame_gap"
                elif (
                    effective_ball_display_max_speed_mps is not None
                    and effective_ball_display_max_speed_mps > 0.0
                    and gap_since_ball >= 1
                    and last_ball_trail_xy is not None
                ):
                    dt_s = float(gap_since_ball) / max(float(fps), 1e-6)
                    dist_m = float(
                        np.linalg.norm(
                            np.asarray(current_ball_xy, dtype=np.float64)
                            - np.asarray(last_ball_trail_xy, dtype=np.float64)
                        )
                    )
                    if dt_s > 0.0 and (dist_m / dt_s) > float(effective_ball_display_max_speed_mps):
                        reset_reason = "speed"

            if reset_reason is not None:
                if ball_trail:
                    ball_trail_resets += 1
                    ball_trail_reset_reasons[reset_reason] += 1
                ball_trail.clear()
                last_ball_trail_frame = -1
                last_ball_trail_xy = None

            bpx, bpy = _field_to_pixel(bx_m, by_m, field_spec, margin_px, pixels_per_meter)
            ball_frame_pixel = (bpx, bpy)
            if trail_eligible:
                ball_trail.append((aligned_idx, bpx, bpy))
                ball_trail_points_appended += 1
                last_ball_trail_frame = aligned_idx
                last_ball_trail_xy = current_ball_xy
                last_ball_pixel = (bpx, bpy)
                ball_gap_frames = 0
            else:
                ball_uncertain_frames += 1
                ball_uncertainty_reasons[str(ball_frame.get("display_trust") or "trail_ineligible")] += 1
                # Show the uncertain point on this frame only. Persisting it as
                # a ghost would make an explicitly untrusted jump look stable.
                ball_gap_frames += 1
        else:
            ball_gap_frames += 1

        # Always draw the trail if we have points
        if len(ball_trail) >= 2:
            trail_pixels = [(px, py) for _frame_idx, px, py in ball_trail]
            cv2.polylines(
                canvas,
                [np.asarray(trail_pixels, dtype=np.int32)],
                False,
                (255, 255, 255),
                3,
            )

        # The ball is drawn after the players and larger than a player dot: at the old
        # 5 px it vanished under whoever had it (Pro Kick practice review, 2026-10-11).
        if ball_frame and ball_frame_pixel:
            bpx, bpy = ball_frame_pixel
            is_interp = str(ball_frame.get("source", "detection")) == "interpolated"
            is_uncertain = ball_frame.get("display_trail_eligible") is False
            if is_uncertain:
                # An uncertain projection remains visible for operator context,
                # but a hollow marker makes clear that it is excluded from the
                # trusted trail.
                cv2.circle(canvas, (bpx, bpy), _BALL_MARKER_RING_PX, (0, 165, 255), 3)
            elif is_interp:
                # Interpolated: grey ball + thin ring to indicate an estimated position
                cv2.circle(canvas, (bpx, bpy), _BALL_MARKER_OUTLINE_PX, (0, 0, 0), -1)
                cv2.circle(canvas, (bpx, bpy), _BALL_MARKER_PX, (200, 200, 200), -1)
                cv2.circle(canvas, (bpx, bpy), _BALL_MARKER_RING_PX, (30, 180, 255), 1)
            else:
                # Real detection: white ball, black outline, orange ring
                cv2.circle(canvas, (bpx, bpy), _BALL_MARKER_OUTLINE_PX, (0, 0, 0), -1)
                cv2.circle(canvas, (bpx, bpy), _BALL_MARKER_PX, (255, 255, 255), -1)
                cv2.circle(canvas, (bpx, bpy), _BALL_MARKER_RING_PX, (30, 180, 255), 2)
        elif last_ball_pixel and ball_gap_frames <= _BALL_GHOST_MAX_FRAMES:
            # Ghost: faded ring only — "ball was last seen here"
            fade = max(0.15, 1.0 - ball_gap_frames / float(_BALL_GHOST_MAX_FRAMES))
            ghost_color = (int(255 * fade), int(255 * fade), int(255 * fade))
            ring_color = (int(30 * fade), int(180 * fade), int(255 * fade))
            cv2.circle(canvas, last_ball_pixel, _BALL_MARKER_PX, ghost_color, 1)
            cv2.circle(canvas, last_ball_pixel, _BALL_MARKER_RING_PX, ring_color, 1)

        cv2.putText(
            canvas,
            f"Aligned frame: {aligned_idx}",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (245, 245, 245),
            2,
        )
        if debug_annotations:
            cv2.putText(
                canvas,
                "Debug: orange=disagreement, ?=degraded, white ring=single-camera exact",
                (12, h - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (245, 245, 245),
                1,
            )
        writer.write(canvas)

    writer.release()

    return {
        "path": str(out_path),
        "frames": len(frames),
        "fps": float(fps),
        "trail_frames": trail_frames,
        "ball_trail_frames": resolved_ball_trail_frames,
        "pixels_per_meter": float(pixels_per_meter),
        "pitch_style": str(pitch_style),
        "render_style": str(render_style),
        "team_legend": {
            "requested": bool(product_style),
            "enabled": bool(team_legend_entries),
            "roles": [
                {
                    "team_id": str(entry["team_id"]),
                    "label": str(entry["label"]),
                    "color_bgr": [int(channel) for channel in entry["color_bgr"]],
                }
                for entry in team_legend_entries
            ],
        },
        "allowed_projection_qualities": sorted(allowed),
        "allowed_trust_states": sorted(allowed_trust) if allowed_trust is not None else None,
        "display_smoothing": {
            "enabled": bool(max_persist_gap_frames > 0),
            "hold_frames": int(display_hold_frames),
            "fade_frames": int(display_fade_frames),
            "max_speed_mps": float(display_max_speed_mps) if display_max_speed_mps is not None else None,
            "ball_max_speed_mps": (
                float(effective_ball_display_max_speed_mps)
                if effective_ball_display_max_speed_mps is not None
                else None
            ),
            "ball_trail_frames": int(resolved_ball_trail_frames),
            "bridgeable_trust_states": sorted(bridgeable_trust) if bridgeable_trust is not None else None,
            "ghost_player_frames": int(ghost_player_frames),
            "ghost_player_fade_frames": int(ghost_player_fade_frames),
            "history_speed_resets": int(history_speed_resets),
            "player_trail_points_appended": int(player_trail_points_appended),
            "player_trail_points_expired": int(player_trail_points_expired),
            "player_trail_points_remaining": int(sum(len(history["pts"]) for history in track_histories.values())),
            "ball_trail_resets": int(ball_trail_resets),
            "ball_explicit_trail_reset_frames": int(ball_explicit_trail_reset_frames),
            "ball_uncertain_frames": int(ball_uncertain_frames),
            "ball_trail_points_appended": int(ball_trail_points_appended),
            "ball_trail_points_expired": int(ball_trail_points_expired),
            "ball_trail_points_remaining": int(len(ball_trail)),
            "ball_trail_reset_reasons": dict(sorted(ball_trail_reset_reasons.items())),
            "ball_uncertainty_reasons": dict(sorted(ball_uncertainty_reasons.items())),
        },
    }
