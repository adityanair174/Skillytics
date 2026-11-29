from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from .distance_metrics import (
    ACCEL_EFFORT_MIN_DURATION_S,
    ACCEL_EFFORT_THRESHOLD_MPS2,
    REPORT_SPEED_CAP_MPS,
    SUSTAINED_SPEED_WINDOW_S,
)
from .game_analytics import POSSESSION_EVEN_BAND_PCT, possession_call

REPORT_VERSION = "post_game_report_v2"
# 0.4.0: metre-denominated metrics (movement, distance, work rate, speed,
# efforts, touches, possession, passing) now additionally require validated
# calibration accuracy. Consumers pinned to 0.3.0 semantics will see metrics
# withheld under calibration_accuracy_unvalidated that 0.3.0 published.
# 0.5.0: practice sessions (match.session_type == "practice") confirm players by
# presence and movement instead of Team A / Team B, publish touches without team
# labels, and mark possession and passing not applicable. Match semantics unchanged.
# 0.6.0: in a match, ball-derived stats need a touch model checked against hand-labelled match minutes. Possession
# is at most directional (an estimate, with a team_possession block); touches and passing are withheld until their
# own checks pass (ball_events_unvalidated). Practice sessions unchanged.
# 0.7.0: when only "who had more of the ball" is validated (not the share), possession is directional with
# possession_edge_only, and team_possession carries the call (even / team_a / team_b) with no percentages.
# 0.8.0: team_possession.edge.segments gives the call 5 minutes at a time; a per-player tackles metric (won and
# lost) has its own gate, withheld until the touch model passes a tackles check (ball_events_unvalidated).
# 0.9.0: a player's sustained top speed is withheld (identity_not_tag_anchored) unless the player's own tags name
# the row (run manifest identity.identity_seeds.player_global_ids, from run_game --identity-seeds). A top speed is
# the row's single fastest moment, and an untagged row can join several players' sightings: on QF-1, 7 of the 13
# rows passing every other gate mixed players and held the fastest values. Other metrics, their gates and the
# run-level statuses are unchanged.
# 0.10.0: each team's touches, passes and tackles (team_ball_stats) have their own gates (team_touches, team_passing,
# team_tackles): directional at best, once the touch model passes that team-level check, and withheld in a match
# where the ball was found too little or a camera sat on a still object (a spare ball) for long.
SCHEMA_VERSION = "post_game_report/0.10.0"
GATE_POLICY_VERSION = "post_game_report_gates/0.10.0"
SESSION_MATCH = "match"
SESSION_PRACTICE = "practice"
INSIGHT_POLICY_VERSION = "post_game_report_insights/0.1.0"
COMPETITIVE_TEAM_IDS = {"team_a", "team_b"}
# game_analytics warnings that describe team labels or pass candidates, not touch measurement.
TEAM_OR_PASS_ANALYTICS_WARNINGS = frozenset(
    {
        "implausible_pass_candidates_rejected",
        "team_labels_missing_on_touches",
        "team_labels_sparse_for_touches",
        "team_possession_collapsed",
    }
)
MIN_PUBLISH_EXACT_PROJECTION_PCT = 80.0
MIN_TOUCH_TEAM_LABEL_COVERAGE_PCT = 80.0
MIN_POSSESSION_BALL_COVERAGE_PCT = 50.0
# Per-match checks for each team's ball stats, needing no labels. Below this share of the match with the ball found,
# touches go missing; QF-1 and QF-2 had 73% and 69%.
MIN_TEAM_BALL_COVERAGE_PCT = 60.0
# A camera whose ball detections sit on a still object (a spare ball) is not looking for the real ball: QF-2's right
# camera, 76% of its detections, missed most touches in its end. Normal cameras: about 1%.
MAX_STILL_OBJECT_SHARE_PCT = 25.0
# The same camera measured directly: its tracker reported the ball at one spot (two balls side by side count as one)
# for this share of its frames. QF-2's right camera: 74%. It also catches a camera stuck for less than half a match,
# which the still-object filter (and so the share above) misses.
MAX_STUCK_SPOT_SHARE_PCT = 25.0
# ... and for at least this long: in a clip of a few minutes a ball resting before kick-off is a large share.
MIN_STUCK_SPOT_S = 120.0
# A possession stretch gets a call only when a team held the ball for at least this share of it.
MIN_SEGMENT_HELD_SHARE = 0.2
# Pass candidates rejected as implausible say nothing about which team held the ball.
PASS_ONLY_ANALYTICS_WARNINGS = frozenset({"implausible_pass_candidates_rejected"})

# Per-player coverage gates: a metric is withheld for a player who was
# observed for too small a share of the analyzed period, regardless of how
# long the video is. Percent-of-match gates replace fixed observed-seconds
# thresholds so a 31-second fragment cannot qualify in a 60-minute match.
COVERAGE_GATE_PCT = {
    "movement_heatmap": 40.0,
    "distance": 70.0,
    "work_rate": 60.0,
    "speed_zones": 70.0,
    "sustained_speed": 40.0,
    "physical_efforts": 60.0,
}
# Sustained top speed additionally needs enough fully-observed window time to
# be evidence of real running rather than one lucky clean second.
MIN_SUSTAINED_SPEED_VALID_WINDOW_S = 5.0


REASON_MESSAGES = {
    "analytics_confidence_unverified": ("The analytics confidence state was not explicitly verified."),
    "analytics_low_confidence": "Ball-derived analytics were marked low confidence for this run.",
    "analytics_unavailable": "Ball-derived analytics were not available for this run.",
    "ball_events_unvalidated": (
        "The touches behind this statistic have not been checked against hand-labelled match minutes, "
        "so it cannot be shown yet."
    ),
    "calibration_accuracy_unvalidated": (
        "Field calibration accuracy has not been validated against held-out ground truth, "
        "so distances and speeds derived from it cannot be published as measurements."
    ),
    "calibration_gate_failed": "The field calibration quality gate did not pass.",
    "ball_coverage_insufficient": (
        "The ball was found for too little of this match for each team's ball totals to be counted fairly."
    ),
    "camera_stuck_on_still_object": (
        "A camera spent much of this match fixed on a still object, such as a spare ball, instead of the match "
        "ball, so touches in its end of the pitch went missing."
    ),
    "confirmed_players_unavailable": "No confirmed core outfield players were available.",
    "coverage_below_minimum": (
        "The player was observed for too small a share of the analyzed period to pass this metric's coverage gate."
    ),
    "coverage_unknown": (
        "The player's observation coverage could not be computed, so coverage-gated metrics are withheld."
    ),
    "distance_speed_clamps_present": "Some movement steps hit the configured speed clamp.",
    "distance_unavailable": "Confirmed players do not have distance estimates.",
    "efforts_unavailable": "Confirmed players do not have acceleration-effort counts.",
    "heatmap_unavailable": "A trusted-position heatmap was not available.",
    "identity_not_tag_anchored": (
        "A top speed is the single fastest moment of a player's row, and only the player's own tags confirm a row "
        "is one person, so it is shown only for rows their tags name."
    ),
    "no_pass_events": "No verified pass attempts were available.",
    "no_touch_events": "No verified touch events were available.",
    "player_speed_cap_hit": (
        "This player's sustained top speed reached the report cap; the capped value "
        "is withheld and the cap event is recorded instead."
    ),
    "possession_edge_only": (
        "Only which team had more of the ball is shown (even within 5 points of 50%): it matched hand-labelled match "
        "minutes, while the percentages did not."
    ),
    "possession_share_estimate": (
        "Team possession comes from detected touches. Checked against hand-labelled match minutes, each split "
        "was within 10 points of the truth: an estimate, not an exact figure."
    ),
    "possession_coverage_insufficient": (
        "Too little ball time was assigned to confirmed teams for a representative possession split."
    ),
    "production_readiness_failed": ("Player continuity did not pass the run's production-readiness gate."),
    "projection_support_incomplete": ("Exact field projection coverage is below the consumer publishing threshold."),
    "speed_cap_saturation": "At least one reported peak speed reached the configured hard cap.",
    "speed_zones_unavailable": "Confirmed players do not have speed-zone distances.",
    "sustained_speed_unavailable": (
        "A robust sustained-speed statistic cannot be derived from aggregate peak-speed values alone."
    ),
    "sustained_windows_insufficient": (
        "Too little fully-observed window time exists for a reliable sustained top speed."
    ),
    "not_applicable_practice_session": "Team statistics do not apply to a practice session without sides.",
    "team_ball_estimate": (
        "Each team's total comes from detected touches. Checked against hand-labelled match minutes: an estimate, "
        "not an exact count."
    ),
    "team_stats_suppressed": "The analytics pipeline suppressed team statistics for this run.",
    "team_stats_unavailable": "Two-team statistics were not available.",
    "touch_team_labels_incomplete": "Too many touch events are missing a confirmed team label.",
    "trusted_positions_unavailable": "No trusted field-position samples were available.",
    "unknown_team_passes": "Some pass candidates could not be assigned to confirmed teams.",
    "work_rate_unavailable": "Confirmed players do not have work-rate estimates.",
}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _integer(value: Any) -> int | None:
    numeric = _number(value)
    return int(numeric) if numeric is not None else None


def _first_number(*values: Any) -> float | None:
    for value in values:
        numeric = _number(value)
        if numeric is not None:
            return numeric
    return None


def _eligibility(status: str, *reason_codes: str) -> Dict[str, Any]:
    if status not in {"available", "directional", "withheld"}:
        raise ValueError(f"Unsupported eligibility status: {status}")
    codes = list(dict.fromkeys(reason_codes))
    if codes:
        explanation = " ".join(REASON_MESSAGES[code] for code in codes)
    elif status == "available":
        explanation = "This metric passed the available consumer-quality gates."
    elif status == "directional":
        explanation = "This metric is useful as a directional estimate, not an exact claim."
    else:
        explanation = "This metric is withheld from responsible consumer display."
    return {
        "status": status,
        "reason_codes": codes,
        "explanation": explanation,
    }


def _player_rows(player_metrics: Any) -> list[Dict[str, Any]]:
    rows: Any = player_metrics
    if isinstance(player_metrics, Mapping):
        for key in ("players", "player_metrics", "rows"):
            candidate = player_metrics.get(key)
            if isinstance(candidate, Sequence) and not isinstance(candidate, (str, bytes)):
                rows = candidate
                break
        else:
            if player_metrics and all(isinstance(value, Mapping) for value in player_metrics.values()):
                rows = list(player_metrics.values())
            else:
                rows = []
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return []
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def _session_type(run_manifest: Mapping[str, Any]) -> str:
    settings = run_manifest.get("settings") or {}
    return SESSION_PRACTICE if settings.get("session_type") == SESSION_PRACTICE else SESSION_MATCH


def _tag_anchored_ids(run_manifest: Mapping[str, Any]) -> frozenset[int]:
    """Global ids that players' own tags name (`run_game --identity-seeds` records them in the manifest)."""
    seeds = (run_manifest.get("identity") or {}).get("identity_seeds") or {}
    ids = (_integer(gid) for gid in (seeds.get("player_global_ids") or {}).values())
    return frozenset(gid for gid in ids if gid is not None)


def _confirmed_player(row: Mapping[str, Any], session_type: str = SESSION_MATCH) -> bool:
    if row.get("global_player_id") is None or row.get("is_core_player") is not True:
        return False
    # A practice has no sides; its core-player flag already encodes presence and movement.
    return session_type == SESSION_PRACTICE or str(row.get("team_id")) in COMPETITIVE_TEAM_IDS


def _excluded_player_reasons(rows: Sequence[Mapping[str, Any]], session_type: str = SESSION_MATCH) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        if row.get("global_player_id") is None:
            counts["missing_player_id"] += 1
        elif session_type == SESSION_PRACTICE:
            if row.get("is_core_player") is not True:
                counts[str(row.get("practice_filtered_reason") or "not_confirmed_core_player")] += 1
        elif str(row.get("team_id")) not in COMPETITIVE_TEAM_IDS:
            counts["non_competitive_or_unassigned_role"] += 1
        elif row.get("is_core_player") is not True:
            counts["not_confirmed_core_player"] += 1
    return dict(sorted(counts.items()))


def _player_coverage_pct(
    row: Mapping[str, Any],
    analyzed_duration_s: float | None,
    aligned_frames: int | None,
) -> tuple[float | None, str | None]:
    """Share of the analyzed period during which this player was observed.

    Prefers true observed seconds; falls back to observed-frame share for
    artifacts that predate ``observed_time_s``. Returns (pct, basis).
    """
    observed_s = _number(row.get("observed_time_s"))
    if observed_s is not None and analyzed_duration_s and analyzed_duration_s > 0:
        return min(100.0, 100.0 * observed_s / analyzed_duration_s), "observed_time_s"
    frames_seen = _number(row.get("frames_seen"))
    if frames_seen is not None and aligned_frames and aligned_frames > 0:
        return min(100.0, 100.0 * frames_seen / aligned_frames), "frames_seen"
    return None, None


def _coverage_gate_codes(coverage_pct: float | None, metric_key: str) -> list[str]:
    if coverage_pct is None:
        return ["coverage_unknown"]
    if coverage_pct < COVERAGE_GATE_PCT[metric_key]:
        return ["coverage_below_minimum"]
    return []


def _touch_label_coverage_pct(game_analytics: Mapping[str, Any] | None) -> float | None:
    if not game_analytics:
        return None
    quality = game_analytics.get("quality") or {}
    touches = _number(quality.get("touch_events_count"))
    labeled = _number(quality.get("labeled_touch_events_count"))
    if touches is None or labeled is None or touches <= 0:
        return None
    return 100.0 * labeled / touches


def _possession_ball_coverage_pct(game_analytics: Mapping[str, Any] | None) -> float | None:
    if not game_analytics:
        return None
    summary = game_analytics.get("summary") or {}
    ball_frames = _number(summary.get("ball_detected_frames"))
    team_stats = game_analytics.get("team_stats") or game_analytics.get("team_stats_raw") or {}
    team_frames = sum(
        _number(stats.get("possession_frames")) or 0.0 for stats in team_stats.values() if isinstance(stats, Mapping)
    )
    if ball_frames is None or ball_frames <= 0:
        return None
    return 100.0 * team_frames / ball_frames


def _match_metadata(run_manifest: Mapping[str, Any]) -> Dict[str, Any]:
    alignment = run_manifest.get("alignment") or {}
    settings = run_manifest.get("settings") or {}
    identity_settings = settings.get("identity") or {}
    runtime_args = (run_manifest.get("runtime") or {}).get("args") or {}
    aligned_frames = _integer(alignment.get("aligned_frames"))
    fps = _first_number(
        run_manifest.get("fps"),
        settings.get("fps"),
        identity_settings.get("fps"),
        (run_manifest.get("overlay") or {}).get("fps"),
    )
    duration_s = aligned_frames / fps if aligned_frames is not None and fps and fps > 0 else None
    match_id = run_manifest.get("match_id") or run_manifest.get("run_id")
    output_dir = runtime_args.get("output_dir")
    if match_id is None and output_dir:
        match_id = str(output_dir).rstrip("/").rsplit("/", 1)[-1]
    return {
        "match_id": match_id,
        "label": run_manifest.get("match_label") or match_id,
        "created_at_utc": run_manifest.get("created_at_utc"),
        "aligned_frames": aligned_frames,
        "fps": fps,
        "analyzed_duration_s": duration_s,
        "field": dict(run_manifest.get("field") or {}),
    }


def _ball_coverage_pct(run_manifest: Mapping[str, Any], game_analytics: Mapping[str, Any] | None) -> float | None:
    """Share of the analysed frames with the ball found (after fusion)."""
    frames = _integer((run_manifest.get("alignment") or {}).get("aligned_frames"))
    found = _integer(((game_analytics or {}).get("summary") or {}).get("ball_detected_frames"))
    if not frames or found is None:
        return None
    return round(100.0 * found / frames, 1)


def _still_object_share_pct(run_manifest: Mapping[str, Any]) -> Dict[str, float]:
    """Per camera, the share of its ball detections the static-object post-filter removed (a still object)."""
    cameras = (((run_manifest.get("ball_tracking") or {}).get("post_filter") or {}).get("cameras")) or {}
    out: Dict[str, float] = {}
    for camera, stats in sorted(cameras.items()):
        detected = _integer((stats or {}).get("input_detected_frames"))
        removed = _integer((stats or {}).get("removed_static_object_frames"))
        if detected and removed is not None:
            out[str(camera)] = round(100.0 * removed / detected, 1)
    return out


def _stuck_spot_share_pct(run_manifest: Mapping[str, Any]) -> Dict[str, float]:
    """Per camera, the share of its frames whose ball sighting sat at its most crowded spot (before any filter)."""
    cameras = (((run_manifest.get("ball_tracking") or {}).get("post_filter") or {}).get("cameras")) or {}
    out: Dict[str, float] = {}
    for camera, stats in sorted(cameras.items()):
        frames = _integer((stats or {}).get("track_frames"))
        at_spot = _integer(((stats or {}).get("top_spot") or {}).get("frames"))
        if frames and at_spot is not None:
            out[str(camera)] = round(100.0 * at_spot / frames, 1)
    return out


def _stuck_spot_cameras(run_manifest: Mapping[str, Any]) -> list[str]:
    """Cameras whose tracker sat at one spot for over MAX_STUCK_SPOT_SHARE_PCT of their frames and MIN_STUCK_SPOT_S."""
    fps = _number(run_manifest.get("fps")) or 30.0
    cameras = (((run_manifest.get("ball_tracking") or {}).get("post_filter") or {}).get("cameras")) or {}
    stuck = []
    for camera, stats in sorted(cameras.items()):
        frames = _integer((stats or {}).get("track_frames"))
        at_spot = _integer(((stats or {}).get("top_spot") or {}).get("frames"))
        if frames and at_spot is not None and 100.0 * at_spot / frames > MAX_STUCK_SPOT_SHARE_PCT:
            if at_spot / fps >= MIN_STUCK_SPOT_S:
                stuck.append(str(camera))
    return stuck


def _metric_eligibility(
    run_manifest: Mapping[str, Any],
    confirmed_rows: Sequence[Mapping[str, Any]],
    game_analytics: Mapping[str, Any] | None,
    analytics_visuals_manifest: Mapping[str, Any] | None,
    session_type: str = SESSION_MATCH,
) -> Dict[str, Dict[str, Any]]:
    practice = session_type == SESSION_PRACTICE
    production_ready = (run_manifest.get("production_readiness") or {}).get("passes") is True
    distance_quality = run_manifest.get("distance_quality") or {}
    # Two independent conditions, deliberately not merged. The residual bound
    # can be satisfied while accuracy remains unproven -- for bridged
    # calibrations it always is -- and a reader deserves to know which one is
    # missing. Every metric family below is a claim in metres, so both must
    # hold before any of them is publishable.
    calibration_passed = distance_quality.get("calibration_gate_passed") is True
    calibration_accuracy = distance_quality.get("calibration_accuracy_validation") or {}
    calibration_accuracy_validated = calibration_accuracy.get("validated") is True

    def _calibration_reasons() -> list[str]:
        reasons: list[str] = []
        if not calibration_passed:
            reasons.append("calibration_gate_failed")
        if not calibration_accuracy_validated:
            reasons.append("calibration_accuracy_unvalidated")
        return reasons

    projection = run_manifest.get("projection_support") or {}
    if practice and run_manifest.get("projection_support_confirmed_players"):
        # A practice grades the positions it publishes: the confirmed players only.
        projection = run_manifest["projection_support_confirmed_players"]
    exact_pct = _number(projection.get("exact_pct"))
    clamp_events = _integer(distance_quality.get("distance_clamp_events_total")) or 0

    visual_summary = (analytics_visuals_manifest or {}).get("summary") or {}
    visual_files = (analytics_visuals_manifest or {}).get("files") or {}
    trusted_positions = _integer(visual_summary.get("trusted_position_count")) or 0
    heatmap_available = bool(visual_files.get("all_players_heatmap_png"))

    movement_reasons: list[str] = []
    if not confirmed_rows:
        movement_reasons.append("confirmed_players_unavailable")
    if not heatmap_available:
        movement_reasons.append("heatmap_unavailable")
    if trusted_positions <= 0:
        movement_reasons.append("trusted_positions_unavailable")
    movement_reasons.extend(_calibration_reasons())
    if movement_reasons:
        movement = _eligibility("withheld", *movement_reasons)
    else:
        directional_reasons: list[str] = []
        if not production_ready:
            directional_reasons.append("production_readiness_failed")
        if exact_pct is None or exact_pct < MIN_PUBLISH_EXACT_PROJECTION_PCT:
            directional_reasons.append("projection_support_incomplete")
        movement = _eligibility("directional" if directional_reasons else "available", *directional_reasons)

    has_distance = any(_number(row.get("distance_m")) is not None for row in confirmed_rows)
    distance_reasons: list[str] = []
    if not confirmed_rows:
        distance_reasons.append("confirmed_players_unavailable")
    if not has_distance:
        distance_reasons.append("distance_unavailable")
    distance_reasons.extend(_calibration_reasons())
    if distance_reasons:
        distance = _eligibility("withheld", *distance_reasons)
    else:
        directional_reasons = []
        if not production_ready:
            directional_reasons.append("production_readiness_failed")
        if exact_pct is None or exact_pct < MIN_PUBLISH_EXACT_PROJECTION_PCT:
            directional_reasons.append("projection_support_incomplete")
        if clamp_events > 0:
            directional_reasons.append("distance_speed_clamps_present")
        distance = _eligibility("directional" if directional_reasons else "available", *directional_reasons)

    cap_mps = _number((run_manifest.get("settings") or {}).get("max_speed_mps"))
    has_sustained_metric = any("sustained_top_speed_mps" in row for row in confirmed_rows)
    if has_sustained_metric:
        # The sustained statistic is built from fully-observed windows only
        # (clamped and interpolated steps are excluded upstream), so raw-peak
        # clamp saturation no longer poisons it; only its own report cap does.
        # A cap hit withholds that PLAYER's value; the run-level metric only
        # dies when no confirmed player has an uncapped sustained value.
        metric_rows = [row for row in confirmed_rows if "sustained_top_speed_mps" in row]
        cap_saturated = bool(metric_rows) and all(row.get("top_speed_capped") is True for row in metric_rows)
    else:
        raw_peaks = [
            value for value in (_number(row.get("max_speed_mps")) for row in confirmed_rows) if value is not None
        ]
        cap_saturated = bool(cap_mps is not None and any(value >= cap_mps - 1e-6 for value in raw_peaks))
    robust_speed_available = any(
        _first_number(
            row.get("sustained_top_speed_mps"),
            row.get("sustained_speed_p95_mps"),
            row.get("speed_p95_mps"),
            row.get("p95_speed_mps"),
        )
        is not None
        for row in confirmed_rows
    )
    speed_reasons: list[str] = []
    if not robust_speed_available:
        speed_reasons.append("sustained_speed_unavailable")
    speed_reasons.extend(_calibration_reasons())
    if cap_saturated:
        speed_reasons.append("speed_cap_saturation")
    if clamp_events > 0 and not has_sustained_metric:
        speed_reasons.append("distance_speed_clamps_present")
    if not confirmed_rows:
        speed_reasons.append("confirmed_players_unavailable")
    if speed_reasons:
        sustained_speed = _eligibility("withheld", *speed_reasons)
    else:
        directional_reasons = []
        if not production_ready:
            directional_reasons.append("production_readiness_failed")
        if exact_pct is None or exact_pct < MIN_PUBLISH_EXACT_PROJECTION_PCT:
            directional_reasons.append("projection_support_incomplete")
        if clamp_events > 0:
            directional_reasons.append("distance_speed_clamps_present")
        sustained_speed = _eligibility("directional" if directional_reasons else "available", *directional_reasons)

    zone_keys = ("walk_distance_m", "jog_distance_m", "run_distance_m", "sprint_distance_m")
    zones_available = any(any(_number(row.get(key)) is not None for key in zone_keys) for row in confirmed_rows)
    if not zones_available:
        speed_zones = _eligibility("withheld", "speed_zones_unavailable")
    elif distance["status"] == "withheld":
        speed_zones = _eligibility("withheld", *distance["reason_codes"])
    elif distance["status"] == "directional":
        speed_zones = _eligibility("directional", *distance["reason_codes"])
    else:
        speed_zones = _eligibility("available")

    # Work rate (m/min of observed time) inherits the distance gates: it is
    # the same displacement signal divided by observed duration.
    work_rate_available = any(_number(row.get("distance_per_min_m")) is not None for row in confirmed_rows)
    if not work_rate_available:
        work_rate = _eligibility("withheld", "work_rate_unavailable")
    elif distance["status"] == "withheld":
        work_rate = _eligibility("withheld", *distance["reason_codes"])
    elif distance["status"] == "directional":
        work_rate = _eligibility("directional", *distance["reason_codes"])
    else:
        work_rate = _eligibility("available")

    # Acceleration/deceleration effort counts come from trusted-window chord
    # speeds only, so speed clamps do not taint them; calibration and
    # projection support still must hold.
    efforts_available = any(
        _integer(row.get("accel_efforts_count")) is not None or _integer(row.get("decel_efforts_count")) is not None
        for row in confirmed_rows
    )
    efforts_reasons: list[str] = []
    if not confirmed_rows:
        efforts_reasons.append("confirmed_players_unavailable")
    if not efforts_available:
        efforts_reasons.append("efforts_unavailable")
    efforts_reasons.extend(_calibration_reasons())
    if efforts_reasons:
        physical_efforts = _eligibility("withheld", *efforts_reasons)
    else:
        directional_reasons = []
        if not production_ready:
            directional_reasons.append("production_readiness_failed")
        if exact_pct is None or exact_pct < MIN_PUBLISH_EXACT_PROJECTION_PCT:
            directional_reasons.append("projection_support_incomplete")
        physical_efforts = _eligibility("directional" if directional_reasons else "available", *directional_reasons)

    if not game_analytics:
        possession = _eligibility("withheld", "analytics_unavailable")
        touches = _eligibility("withheld", "analytics_unavailable")
        passing = _eligibility("withheld", "analytics_unavailable")
        tackles = _eligibility("withheld", "analytics_unavailable")
        team_touches = team_passing = team_tackles = _eligibility("withheld", "analytics_unavailable")
    else:
        quality = game_analytics.get("quality") or {}
        summary = game_analytics.get("summary") or {}
        low_confidence = quality.get("low_confidence", summary.get("low_confidence"))
        warnings = quality.get("warnings")
        if practice and isinstance(warnings, Sequence) and not isinstance(warnings, (str, bytes)):
            # Every analytics warning today is about team labels or pass candidates. In a practice
            # neither exists, so they say nothing about whether a player's touches were measured.
            low_confidence = any(str(warning) not in TEAM_OR_PASS_ANALYTICS_WARNINGS for warning in warnings)
        team_stats = game_analytics.get("team_stats") or {}
        team_stats_suppressed = quality.get("team_stats_suppressed") is True
        total_touches = _integer(summary.get("total_touches"))
        total_passes = _integer(summary.get("total_passes"))
        unknown_passes = _integer(summary.get("unknown_team_passes")) or 0
        label_coverage = _touch_label_coverage_pct(game_analytics)
        possession_coverage = _possession_ball_coverage_pct(game_analytics)

        touch_model = quality.get("touch_model") or {}
        # Touches, and therefore possession and passing, are decided by
        # ball-to-player distance in metres. That distance comes from the same
        # homography, so unvalidated calibration withholds them too.
        common_reasons: list[str] = _calibration_reasons()
        if low_confidence is True:
            common_reasons.append("analytics_low_confidence")
        elif low_confidence is not False:
            common_reasons.append("analytics_confidence_unverified")
        possession_only_pass_warnings = (
            low_confidence is True
            and isinstance(warnings, Sequence)
            and not isinstance(warnings, (str, bytes))
            and bool(warnings)
            and all(str(warning) in PASS_ONLY_ANALYTICS_WARNINGS for warning in warnings)
        )
        # A practice has no teams, so team suppression and missing team labels say nothing
        # about whether a player's own touches were measured.
        if team_stats_suppressed and not practice:
            common_reasons.append("team_stats_suppressed")
        if total_touches is None or total_touches <= 0:
            common_reasons.append("no_touch_events")
        if not practice and (label_coverage is None or label_coverage < MIN_TOUCH_TEAM_LABEL_COVERAGE_PCT):
            common_reasons.append("touch_team_labels_incomplete")

        # In a match, a ball stat is shown only once its touch model was checked against hand-labelled match
        # minutes for that stat (touch_detection.touch_model_summary). A practice keeps its own gates.
        def _unvalidated(stat: str) -> list[str]:
            return [] if practice or touch_model.get(f"{stat}_validated") is True else ["ball_events_unvalidated"]

        touch_reasons = list(common_reasons) + _unvalidated("touches")
        touches = _eligibility("withheld", *touch_reasons) if touch_reasons else _eligibility("available")

        possession_reasons = [
            reason
            for reason in common_reasons
            if not (reason == "analytics_low_confidence" and possession_only_pass_warnings)
        ]
        if len(team_stats) < 2:
            possession_reasons.append("team_stats_unavailable")
        if possession_coverage is None or possession_coverage < MIN_POSSESSION_BALL_COVERAGE_PCT:
            possession_reasons.append("possession_coverage_insufficient")
        if possession_reasons:
            possession = _eligibility("withheld", *possession_reasons)
        elif practice or touch_model.get("possession_share_validated") is True:
            # The split is checked to within 10 points per labelled window: never an exact figure.
            possession = _eligibility("directional", "possession_share_estimate")
        elif touch_model.get("possession_edge_validated") is True:
            possession = _eligibility("directional", "possession_edge_only")
        else:
            possession = _eligibility("withheld", "ball_events_unvalidated")

        passing_reasons = list(common_reasons)
        if total_passes is None or total_passes <= 0:
            passing_reasons.append("no_pass_events")
        if unknown_passes > 0:
            passing_reasons.append("unknown_team_passes")
        passing_reasons += _unvalidated("passing")
        passing = _eligibility("withheld", *passing_reasons) if passing_reasons else _eligibility("available")

        tackles_reasons = list(common_reasons) + _unvalidated("tackles")
        tackles = _eligibility("withheld", *tackles_reasons) if tackles_reasons else _eligibility("available")

        # Each team's totals: their own check against labelled minutes, and two checks every match gets with no
        # labels: the ball found for most of the match, and no camera sat on a still object for long. At best an
        # estimate (directional), never an exact count.
        match_checks: list[str] = []
        ball_coverage = _ball_coverage_pct(run_manifest, game_analytics)
        if ball_coverage is None or ball_coverage < MIN_TEAM_BALL_COVERAGE_PCT:
            match_checks.append("ball_coverage_insufficient")
        still_shares = _still_object_share_pct(run_manifest)
        if (still_shares and max(still_shares.values()) > MAX_STILL_OBJECT_SHARE_PCT) or _stuck_spot_cameras(
            run_manifest
        ):
            match_checks.append("camera_stuck_on_still_object")

        def _team_eligibility(stat: str, *extra: str) -> Dict[str, Any]:
            reasons = list(dict.fromkeys([*common_reasons, *extra, *match_checks]))
            if not game_analytics.get("team_ball_stats"):
                reasons.append("team_stats_unavailable")
            if touch_model.get(f"team_{stat}_validated") is not True:
                reasons.append("ball_events_unvalidated")
            return _eligibility("withheld", *reasons) if reasons else _eligibility("directional", "team_ball_estimate")

        team_touches = _team_eligibility("touches")
        team_passing = _team_eligibility("passing", *(["no_pass_events"] if not total_passes else []))
        team_tackles = _team_eligibility("tackles")

    if practice:
        possession = _eligibility("withheld", "not_applicable_practice_session")
        passing = _eligibility("withheld", "not_applicable_practice_session")
        tackles = _eligibility("withheld", "not_applicable_practice_session")
        team_touches = team_passing = team_tackles = _eligibility("withheld", "not_applicable_practice_session")

    return {
        "movement_heatmap": movement,
        "distance": distance,
        "work_rate": work_rate,
        "sustained_speed": sustained_speed,
        "speed_zones": speed_zones,
        "physical_efforts": physical_efforts,
        "touches": touches,
        "possession": possession,
        "passing": passing,
        "tackles": tackles,
        "team_touches": team_touches,
        "team_passing": team_passing,
        "team_tackles": team_tackles,
    }


def _withhold_user_message(
    codes: Sequence[str],
    coverage_pct: float | None,
    gate_pct: float | None,
) -> str | None:
    """Plain-language explanation for a withheld player metric.

    Reason codes stay machine-readable for operators and logs; this string is
    what a normal user should read instead of raw codes.
    """
    if "coverage_unknown" in codes:
        return "Withheld because tracking coverage could not be measured for this player."
    if "coverage_below_minimum" in codes and coverage_pct is not None and gate_pct is not None:
        return (
            f"Withheld because this player was visible for only {coverage_pct:.0f}% of the "
            f"analysed period; this metric needs at least {gate_pct:.0f}%."
        )
    if "player_speed_cap_hit" in codes:
        return "Withheld because the estimate hit the reliability cap; a capped value is not shown as real performance."
    if "sustained_windows_insufficient" in codes:
        return "Withheld because there was not enough uninterrupted tracking to estimate a reliable top speed."
    if "identity_not_tag_anchored" in codes:
        return (
            "Withheld because a top speed is a single moment and nobody has confirmed yet that this row is only "
            "this player; it shows once the player's own tags name the row."
        )
    # Checked last: player-specific causes are more actionable to a reader than
    # a run-wide one, but a run-wide cause must still never withhold silently.
    if "calibration_accuracy_unvalidated" in codes:
        return (
            "Withheld because the pitch measurements for this run have not been checked "
            "against independently measured ground truth, so distances and speeds cannot "
            "be reported as accurate."
        )
    return None


def _metric_payload(
    value: float | None,
    unit: str,
    eligibility: Mapping[str, Any],
    player_reason_codes: Sequence[str] = (),
    user_message: str | None = None,
) -> Dict[str, Any]:
    codes = list(dict.fromkeys([*eligibility["reason_codes"], *player_reason_codes]))
    status = "withheld" if eligibility["status"] == "withheld" or player_reason_codes else eligibility["status"]
    return {
        "status": status,
        "value": value if status != "withheld" else None,
        "unit": unit,
        "reason_codes": codes,
        "user_message": user_message if status == "withheld" else None,
    }


def _effort_payload(
    count: int | None,
    eligibility: Mapping[str, Any],
    player_reason_codes: Sequence[str],
    user_message: str | None,
    observed_time_s: float | None,
) -> Dict[str, Any]:
    """Effort counts carry their observation basis: a raw count is meaningless
    without knowing how much play it was drawn from."""
    payload = _metric_payload(count, "count", eligibility, player_reason_codes, user_message)
    rate = None
    if payload["value"] is not None and observed_time_s and observed_time_s > 0:
        rate = float(payload["value"]) * 600.0 / float(observed_time_s)
    payload["rate_per_10min_observed"] = rate
    payload["observed_time_s"] = observed_time_s
    return payload


def _player_summaries(
    rows: Sequence[Mapping[str, Any]],
    eligibility: Mapping[str, Mapping[str, Any]],
    analytics_visuals_manifest: Mapping[str, Any] | None,
    match: Mapping[str, Any],
    tag_anchored_ids: frozenset[int] = frozenset(),
) -> list[Dict[str, Any]]:
    visual_files = (analytics_visuals_manifest or {}).get("files") or {}
    analyzed_duration_s = _number(match.get("analyzed_duration_s"))
    aligned_frames = _integer(match.get("aligned_frames"))
    summaries: list[Dict[str, Any]] = []
    for row in sorted(rows, key=lambda item: int(item["global_player_id"])):
        gid = int(row["global_player_id"])
        attempts = _integer(row.get("passes_attempted"))
        completed = _integer(row.get("passes_completed"))
        if eligibility["passing"]["status"] == "withheld":
            attempts_out = None
            completed_out = None
            accuracy_pct = None
        else:
            attempts_out = attempts
            completed_out = completed
            if attempts is None or attempts <= 0:
                accuracy_pct = None
            else:
                accuracy_pct = _number(row.get("pass_accuracy_pct"))
                if accuracy_pct is None and completed is not None:
                    accuracy_pct = 100.0 * completed / attempts
        tackles_shown = eligibility["tackles"]["status"] != "withheld"

        coverage_pct, coverage_basis = _player_coverage_pct(row, analyzed_duration_s, aligned_frames)
        movement_codes = _coverage_gate_codes(coverage_pct, "movement_heatmap")
        distance_codes = _coverage_gate_codes(coverage_pct, "distance")
        work_rate_codes = _coverage_gate_codes(coverage_pct, "work_rate")
        zones_codes = _coverage_gate_codes(coverage_pct, "speed_zones")
        efforts_codes = _coverage_gate_codes(coverage_pct, "physical_efforts")

        # Cap policy: a capped value is never displayed as the player's
        # performance. The cap event stays on record in the quality block.
        speed_codes = _coverage_gate_codes(coverage_pct, "sustained_speed")
        if row.get("top_speed_capped") is True:
            speed_codes.append("player_speed_cap_hit")
        valid_window_s = _number(row.get("sustained_speed_valid_window_s"))
        if valid_window_s is not None and valid_window_s < MIN_SUSTAINED_SPEED_VALID_WINDOW_S:
            speed_codes.append("sustained_windows_insufficient")
        # A top speed is the row's single fastest moment, so a row that may join several players' sightings
        # would show someone else's sprint: only a row the player's own tags name shows one.
        if gid not in tag_anchored_ids:
            speed_codes.append("identity_not_tag_anchored")

        sustained_speed = _first_number(
            row.get("sustained_top_speed_mps"),
            row.get("sustained_speed_p95_mps"),
            row.get("speed_p95_mps"),
            row.get("p95_speed_mps"),
        )
        zones = {
            "walk_m": _number(row.get("walk_distance_m")),
            "jog_m": _number(row.get("jog_distance_m")),
            "run_m": _number(row.get("run_distance_m")),
            "sprint_m": _number(row.get("sprint_distance_m")),
        }
        zones_status = eligibility["speed_zones"]["status"]
        zone_reason_codes = list(dict.fromkeys([*eligibility["speed_zones"]["reason_codes"], *zones_codes]))
        if zones_status == "withheld" or zones_codes:
            zones_status = "withheld"
            zones = {key: None for key in zones}

        movement_status = eligibility["movement_heatmap"]["status"]
        movement_reason_codes = list(dict.fromkeys([*eligibility["movement_heatmap"]["reason_codes"], *movement_codes]))
        if movement_status != "withheld" and movement_codes:
            movement_status = "withheld"
        heatmap_ref = visual_files.get(f"player_{gid}_heatmap_png")
        if movement_status == "withheld":
            heatmap_ref = None

        def gate_message(codes: Sequence[str], metric_key: str) -> str | None:
            # Run-level reasons (e.g. unvalidated calibration) withhold the
            # metric just as player-level coverage gates do, so both must be
            # visible to the message builder or the withholding is unexplained.
            merged = list(dict.fromkeys([*codes, *((eligibility.get(metric_key) or {}).get("reason_codes") or [])]))
            return _withhold_user_message(merged, coverage_pct, COVERAGE_GATE_PCT.get(metric_key))

        summaries.append(
            {
                "global_player_id": gid,
                "display_label": (row.get("display_name") or row.get("player_name") or f"Player G:{gid}"),
                "team_id": row.get("team_id"),
                "confirmed": True,
                "coverage": {
                    "frames_seen": _integer(row.get("frames_seen")),
                    "tracked_duration_s": _number(row.get("duration_s")),
                    "observed_time_s": _number(row.get("observed_time_s")),
                    "coverage_pct": coverage_pct,
                    "coverage_basis": coverage_basis,
                    "camera_support": row.get("camera_support"),
                },
                "quality": {
                    "top_speed_capped": row.get("top_speed_capped"),
                    "accel_capped": row.get("accel_capped"),
                    "sustained_speed_valid_window_s": valid_window_s,
                },
                "metrics": {
                    "movement_heatmap": {
                        "status": movement_status,
                        "reason_codes": movement_reason_codes,
                        "user_message": (
                            gate_message(movement_codes, "movement_heatmap") if movement_status == "withheld" else None
                        ),
                    },
                    "distance": _metric_payload(
                        _number(row.get("distance_m")),
                        "m",
                        eligibility["distance"],
                        distance_codes,
                        gate_message(distance_codes, "distance"),
                    ),
                    "work_rate": _metric_payload(
                        _number(row.get("distance_per_min_m")),
                        "m/min",
                        eligibility["work_rate"],
                        work_rate_codes,
                        gate_message(work_rate_codes, "work_rate"),
                    ),
                    "sustained_top_speed": _metric_payload(
                        sustained_speed,
                        "m/s",
                        eligibility["sustained_speed"],
                        speed_codes,
                        gate_message(speed_codes, "sustained_speed"),
                    ),
                    "speed_zones": {
                        "status": zones_status,
                        "reason_codes": zone_reason_codes,
                        "user_message": (
                            gate_message(zones_codes, "speed_zones") if zones_status == "withheld" else None
                        ),
                        **zones,
                    },
                    "accel_efforts": _effort_payload(
                        _integer(row.get("accel_efforts_count")),
                        eligibility["physical_efforts"],
                        efforts_codes,
                        gate_message(efforts_codes, "physical_efforts"),
                        _number(row.get("observed_time_s")),
                    ),
                    "decel_efforts": _effort_payload(
                        _integer(row.get("decel_efforts_count")),
                        eligibility["physical_efforts"],
                        efforts_codes,
                        gate_message(efforts_codes, "physical_efforts"),
                        _number(row.get("observed_time_s")),
                    ),
                    "touches": _metric_payload(_number(row.get("touches")), "count", eligibility["touches"]),
                    # A player's time on the ball rests on who touched it, as their touches do; team
                    # possession only needs the right team, so it can be shown before this.
                    "possession_time": _metric_payload(
                        _number(row.get("possession_time_s")), "s", eligibility["touches"]
                    ),
                    "passing": {
                        "status": eligibility["passing"]["status"],
                        "reason_codes": list(eligibility["passing"]["reason_codes"]),
                        "attempts": attempts_out,
                        "completed": completed_out,
                        "accuracy_pct": accuracy_pct,
                    },
                    # A tackle: the other team took the ball where it barely moved (game_analytics.classify_ball_moves).
                    "tackles": {
                        "status": eligibility["tackles"]["status"],
                        "reason_codes": list(eligibility["tackles"]["reason_codes"]),
                        "won": _integer(row.get("tackles_won")) if tackles_shown else None,
                        "lost": _integer(row.get("tackles_lost")) if tackles_shown else None,
                    },
                },
                "artifacts": {
                    "heatmap": heatmap_ref,
                },
            }
        )
    return summaries


def _possession_edge(game_analytics: Mapping[str, Any]) -> Dict[str, Any]:
    """Who had more of the ball, from team A's share (``game_analytics.possession_call``)."""
    team_stats = game_analytics.get("team_stats") or {}
    touch_model = (game_analytics.get("quality") or {}).get("touch_model") or {}
    band = _number(touch_model.get("possession_edge_even_band_pct"))
    band = POSSESSION_EVEN_BAND_PCT if band is None else band
    share = _number((team_stats.get("team_a") or {}).get("possession_pct"))
    segments = []
    for seg in game_analytics.get("possession_segments") or []:
        a, b = _number(seg.get("team_a_frames")) or 0.0, _number(seg.get("team_b_frames")) or 0.0
        frames = _number(seg.get("frames")) or 0.0
        held = a + b
        # A stretch where the ball was held for under a fifth of it (a break, the end) gets no call.
        call = (
            possession_call(100.0 * a / held, band) if frames > 0 and held >= MIN_SEGMENT_HELD_SHARE * frames else None
        )
        segments.append({"start_s": _number(seg.get("start_s")), "end_s": _number(seg.get("end_s")), "call": call})
    return {"call": possession_call(share, band), "even_band_pct": band, "segments": segments}


def _team_possession(possession: Mapping[str, Any], game_analytics: Mapping[str, Any] | None) -> Dict[str, Any]:
    """Each team's share of the ball, or only who had more of it, when possession is not withheld."""
    payload: Dict[str, Any] = {
        "status": possession["status"],
        "reason_codes": list(possession["reason_codes"]),
        "teams": None,
        "edge": None,
        "touch_model": None,
    }
    if possession["status"] != "withheld" and game_analytics:
        payload["edge"] = _possession_edge(game_analytics)
        if "possession_edge_only" not in possession["reason_codes"]:
            teams = {}
            for team, stats in sorted((game_analytics.get("team_stats") or {}).items(), key=lambda item: str(item[0])):
                pct = _number((stats or {}).get("possession_pct"))
                if pct is not None:
                    teams[str(team)] = {"possession_pct": round(pct, 1)}
            payload["teams"] = teams
        payload["touch_model"] = ((game_analytics.get("quality") or {}).get("touch_model") or {}).get("model")
    return payload


def _team_ball_stats(
    eligibility: Mapping[str, Mapping[str, Any]],
    game_analytics: Mapping[str, Any] | None,
    run_manifest: Mapping[str, Any],
) -> Dict[str, Any]:
    """Each team's touches, passes and tackles won, each under its own gate; values are null while withheld."""
    counts = (game_analytics or {}).get("team_ball_stats") or {}

    def block(stat: str, value: Any) -> Dict[str, Any]:
        gate = eligibility[f"team_{stat}"]
        shown = gate["status"] != "withheld" and bool(counts)
        teams = {team: value(counts[team]) for team in sorted(counts) if team in COMPETITIVE_TEAM_IDS}
        return {"status": gate["status"], "reason_codes": list(gate["reason_codes"]), "teams": teams if shown else None}

    def passing(team: Mapping[str, Any]) -> Dict[str, Any]:
        attempts, completed = _integer(team.get("passes")) or 0, _integer(team.get("passes_completed")) or 0
        return {
            "attempts": attempts,
            "completed": completed,
            "completion_pct": round(100.0 * completed / attempts, 1) if attempts else None,
        }

    return {
        "touches": block("touches", lambda team: _integer(team.get("touches"))),
        "passing": block("passing", passing),
        "tackles": block("tackles", lambda team: {"won": _integer(team.get("tackles_won"))}),
        "checks": {
            "ball_coverage_pct": _ball_coverage_pct(run_manifest, game_analytics),
            "ball_coverage_min_pct": MIN_TEAM_BALL_COVERAGE_PCT,
            "still_object_share_pct": _still_object_share_pct(run_manifest),
            "still_object_share_max_pct": MAX_STILL_OBJECT_SHARE_PCT,
            "stuck_spot_share_pct": _stuck_spot_share_pct(run_manifest),
            "stuck_spot_share_max_pct": MAX_STUCK_SPOT_SHARE_PCT,
            "stuck_spot_min_s": MIN_STUCK_SPOT_S,
        },
    }


def _insight_cards(
    player_summaries: Sequence[Mapping[str, Any]],
    eligibility: Mapping[str, Mapping[str, Any]],
    data_quality: Mapping[str, Any],
    game_analytics: Mapping[str, Any] | None,
) -> list[Dict[str, Any]]:
    cards: list[Dict[str, Any]] = []
    distance_players = [
        player
        for player in player_summaries
        if (player.get("metrics") or {}).get("distance", {}).get("status") == "available"
        and _number((player.get("metrics") or {}).get("distance", {}).get("value")) is not None
    ]
    if distance_players:
        leader = max(
            distance_players,
            key=lambda player: float(player["metrics"]["distance"]["value"]),
        )
        cards.append(
            {
                "id": "tracked_movement_leader",
                "type": "movement",
                "status": "available",
                "title": "Highest tracked movement",
                "summary": (
                    f"{leader['display_label']} recorded "
                    f"{leader['metrics']['distance']['value']:.1f} m of tracked movement."
                ),
                "observation": (
                    f"{leader['display_label']} recorded the highest eligible tracked movement in this report."
                ),
                "why_it_matters": (
                    "Movement load is useful only when interpreted against role, minutes observed, "
                    "and the player's own comparable-match baseline."
                ),
                "recommendation": (
                    "Compare this workload with the player's role and personal full-match baseline "
                    "before changing training load."
                ),
                "action": (
                    "Review the player's role and minutes observed before deciding whether this "
                    "movement total needs any response."
                ),
                "confidence": {"status": "available", "score": 1.0},
                "evidence": {
                    "global_player_id": leader["global_player_id"],
                    "distance_m": leader["metrics"]["distance"]["value"],
                },
            }
        )
    elif eligibility["movement_heatmap"]["status"] == "directional":
        trusted_positions = (data_quality.get("projection") or {}).get("trusted_position_count")
        cards.append(
            {
                "id": "movement_patterns_directional",
                "type": "movement",
                "status": "directional",
                "title": "Movement patterns are directional",
                "summary": ("Trusted position samples can show broad movement zones, but continuity is incomplete."),
                "observation": ("Broad movement zones are visible, but continuity is incomplete."),
                "why_it_matters": (
                    "A directional map can focus video review without proving that positioning was "
                    "good, bad, intentional, or role-appropriate."
                ),
                "recommendation": (
                    "Use the heatmap to discuss role positioning, then verify the pattern against "
                    "video before changing tactics or workload."
                ),
                "action": (
                    "Review the mapped movement pattern with the player and coach, then agree one "
                    "next-match cue only if the video confirms the context."
                ),
                "confidence": {"status": "directional", "score": 0.65},
                "evidence": {"trusted_position_count": trusted_positions},
            }
        )

    possession_status = eligibility["possession"]["status"]
    if possession_status in ("available", "directional") and game_analytics:
        estimate = possession_status == "directional"
        team_stats = game_analytics.get("team_stats") or {}
        if len(team_stats) >= 2:
            ordered = sorted(
                team_stats.items(),
                key=lambda item: _number((item[1] or {}).get("possession_pct")) or 0.0,
                reverse=True,
            )
            leader_team, leader_stats = ordered[0]
            pct = _number((leader_stats or {}).get("possession_pct"))
            edge_only = "possession_edge_only" in eligibility["possession"]["reason_codes"]
            call = _possession_edge(game_analytics)["call"] if edge_only else None
            if pct is not None and (not edge_only or call is not None):
                if edge_only:
                    # Only the call is validated: no percentage leaves the report.
                    held = "Possession was about even." if call == "even" else f"{call} had more of the ball."
                elif estimate:
                    held = f"{leader_team} had about {pct:.0f}% of the ball (an estimate from detected touches)."
                else:
                    held = f"{leader_team} held {pct:.1f}% of verified team possession."
                cards.append(
                    {
                        "id": "possession_balance",
                        "type": "possession",
                        "status": possession_status,
                        "title": "Possession balance",
                        "summary": held,
                        "observation": held,
                        "why_it_matters": (
                            "Possession balance identifies sequences worth reviewing, but does not "
                            "explain why the balance occurred."
                        ),
                        "recommendation": (
                            "Review two build-up sequences from each team before choosing a "
                            "support-angle or pressure cue."
                        ),
                        "action": (
                            "Review two build-up sequences from each team and record one recurring "
                            "support or pressure pattern."
                        ),
                        "confidence": (
                            {"status": "directional", "score": 0.65}
                            if estimate
                            else {"status": "available", "score": 1.0}
                        ),
                        "evidence": ({"call": call} if edge_only else {"team_id": leader_team, "possession_pct": pct}),
                    }
                )

    if eligibility["passing"]["status"] == "available":
        candidates = [
            player
            for player in player_summaries
            if (_integer(player["metrics"]["passing"].get("attempts")) or 0) > 0
            and _integer(player["metrics"]["passing"].get("completed")) is not None
            and _number(player["metrics"]["passing"].get("accuracy_pct")) is not None
        ]
        if candidates:
            passer = max(
                candidates,
                key=lambda player: (
                    float(player["metrics"]["passing"]["accuracy_pct"]),
                    int(player["metrics"]["passing"]["attempts"]),
                ),
            )
            passing = passer["metrics"]["passing"]
            cards.append(
                {
                    "id": "verified_passing_reference",
                    "type": "passing",
                    "status": "available",
                    "title": "Verified passing reference",
                    "summary": (
                        f"{passer['display_label']} completed {passing['completed']} of "
                        f"{passing['attempts']} verified attempts ({passing['accuracy_pct']:.1f}%)."
                    ),
                    "observation": (
                        f"{passer['display_label']} completed {passing['completed']} of "
                        f"{passing['attempts']} verified attempts."
                    ),
                    "why_it_matters": (
                        "Completion rate identifies passes to review, but does not by itself "
                        "measure decision quality or difficulty."
                    ),
                    "recommendation": (
                        "Review one completed and one incomplete attempt to identify the body "
                        "shape and passing lane that can be repeated."
                    ),
                    "action": (
                        "Review one completed and one incomplete attempt, then record one "
                        "repeatable pre-receive or body-shape cue."
                    ),
                    "confidence": {"status": "available", "score": 1.0},
                    "evidence": {
                        "global_player_id": passer["global_player_id"],
                        "attempts": passing["attempts"],
                        "completed": passing["completed"],
                        "accuracy_pct": passing["accuracy_pct"],
                    },
                }
            )
    return cards[:3]


def build_post_game_report(
    run_manifest: Mapping[str, Any],
    player_metrics: Any,
    game_analytics: Mapping[str, Any] | None = None,
    analytics_visuals_manifest: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Build a conservative, versioned consumer contract from saved run artifacts."""

    rows = _player_rows(player_metrics)
    session_type = _session_type(run_manifest)
    confirmed_rows = [row for row in rows if _confirmed_player(row, session_type)]
    eligibility = _metric_eligibility(
        run_manifest,
        confirmed_rows,
        game_analytics,
        analytics_visuals_manifest,
        session_type,
    )
    visuals_summary = (analytics_visuals_manifest or {}).get("summary") or {}
    production = run_manifest.get("production_readiness") or {}
    projection = run_manifest.get("projection_support") or {}
    distance_quality = run_manifest.get("distance_quality") or {}
    analytics_quality = (game_analytics or {}).get("quality") or run_manifest.get("analytics_quality") or {}

    statuses = {entry["status"] for entry in eligibility.values()}
    if production.get("passes") is True and "available" in statuses:
        overall_status = "available"
    elif statuses.intersection({"available", "directional"}):
        overall_status = "directional"
    else:
        overall_status = "withheld"

    warning_sources = [
        (run_manifest.get("bundle_quality") or {}).get("warnings") or [],
        distance_quality.get("quality_warnings") or [],
        analytics_quality.get("warnings") or [],
        (run_manifest.get("team_identification") or {}).get("warning_flags") or [],
    ]
    warnings = list(dict.fromkeys(str(value) for source in warning_sources for value in source))
    data_quality = {
        "status": overall_status,
        "production_ready": production.get("passes") is True,
        "warnings": warnings,
        "tracking": {
            "presence_gate_passed": (production.get("gates") or {}).get("presence"),
            "max_gap_gate_passed": (production.get("gates") or {}).get("max_gap"),
            "teleport_gate_passed": (production.get("gates") or {}).get("teleports"),
            "mean_presence_ratio": _number(production.get("mean_presence_ratio")),
            "worst_presence_ratio": _number(production.get("worst_presence_ratio")),
            "longest_gap_frames": _integer(production.get("longest_gap_frames")),
        },
        "projection": {
            "calibration_gate_passed": distance_quality.get("calibration_gate_passed") is True,
            "calibration_gate_semantics": distance_quality.get("calibration_gate_semantics"),
            "calibration_accuracy_status": (distance_quality.get("calibration_accuracy_validation") or {}).get(
                "status", "unvalidated"
            ),
            "exact_pct": _number(projection.get("exact_pct")),
            "degraded_pct": _number(projection.get("degraded_pct")),
            "unsupported_pct": _number(projection.get("unsupported_pct")),
            "low_support_pct": _number(projection.get("low_support_pct")),
            "clamped_pct": _number(projection.get("clamped_projection_pct")),
            "trusted_position_count": _integer(visuals_summary.get("trusted_position_count")),
            "publish_gate_basis": (
                "confirmed_players"
                if session_type == SESSION_PRACTICE and run_manifest.get("projection_support_confirmed_players")
                else "all_on_pitch_detections"
            ),
            "confirmed_players_exact_pct": _number(
                (run_manifest.get("projection_support_confirmed_players") or {}).get("exact_pct")
            ),
        },
        "ball_analytics": {
            "available": game_analytics is not None,
            "low_confidence": analytics_quality.get("low_confidence"),
            "touch_team_label_coverage_pct": _touch_label_coverage_pct(game_analytics),
            "team_possession_coverage_of_ball_pct": _possession_ball_coverage_pct(game_analytics),
            "touch_model": dict((game_analytics or {}).get("quality", {}).get("touch_model") or {}) or None,
        },
        "caps": {
            "top_speed_capped_players": sum(1 for row in confirmed_rows if row.get("top_speed_capped") is True),
            "accel_capped_players": sum(1 for row in confirmed_rows if row.get("accel_capped") is True),
        },
    }
    match = {**_match_metadata(run_manifest), "session_type": session_type}
    tag_anchored_ids = _tag_anchored_ids(run_manifest)
    players = _player_summaries(confirmed_rows, eligibility, analytics_visuals_manifest, match, tag_anchored_ids)

    return {
        "version": REPORT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "gate_policy_version": GATE_POLICY_VERSION,
        "insight_policy_version": INSIGHT_POLICY_VERSION,
        "run_id": match["match_id"],
        "report_scope": {
            "audience": "operator_preview",
            # Report visibility is independent of per-metric statuses: a
            # metric can be statistically "available" while the report as a
            # whole stays an operator preview because roster identity is
            # unconfirmed. Ladder: operator_preview -> player_private -> shareable.
            "visibility": "operator_preview",
            "sharing_allowed": False,
            "reason_codes": ["prototype_contract_not_customer_export"],
            "explanation": (
                "This additive contract is a local operator preview. Customer sharing stays "
                "disabled until roster identity, privacy, and per-player quality gates are "
                "implemented."
            ),
        },
        "match": match,
        "data_quality": data_quality,
        "coverage_policy": {
            "basis": (
                "per-player share of the analyzed period with a real observation "
                "(observed_time_s / analyzed_duration_s; frames_seen / aligned_frames "
                "as fallback)"
            ),
            "gates_pct": dict(COVERAGE_GATE_PCT),
            "sustained_speed_min_valid_window_s": MIN_SUSTAINED_SPEED_VALID_WINDOW_S,
            "cap_policy": (
                "values that hit a report cap are withheld from display and recorded in the player's quality block"
            ),
            "top_speed_identity_policy": (
                "a player's sustained top speed is shown only for a row their own tags name "
                "(identity.identity_seeds.player_global_ids); other rows withhold it as identity_not_tag_anchored"
            ),
            "tag_anchored_global_player_ids": sorted(tag_anchored_ids),
        },
        "metric_definitions": {
            "sustained_top_speed": {
                "window_s": SUSTAINED_SPEED_WINDOW_S,
                "report_cap_mps": REPORT_SPEED_CAP_MPS,
            },
            "strong_efforts": {
                "accel_threshold_mps2": ACCEL_EFFORT_THRESHOLD_MPS2,
                "min_duration_s": ACCEL_EFFORT_MIN_DURATION_S,
                "rate_basis": "per 10 minutes of observed time",
            },
            "speed_zones_mps": {"walk": "< 2", "jog": "2-4", "run": "4-6", "sprint": "> 6"},
            "acceleration_magnitude_policy": (
                "maximum acceleration and deceleration values are never displayed; "
                "only sustained effort counts are user-facing"
            ),
        },
        "metric_eligibility": eligibility,
        "team_possession": _team_possession(eligibility["possession"], game_analytics),
        "team_ball_stats": _team_ball_stats(eligibility, game_analytics, run_manifest),
        "player_filter": {
            "policy": (
                "practice session: core tracks by presence on the pitch and movement, no sides; "
                "this is not roster identity confirmation"
                if session_type == SESSION_PRACTICE
                else "operator-preview core outfield tracks with team_a/team_b assignment; "
                "this is not roster identity confirmation"
            ),
            "input_player_count": len(rows),
            "eligible_track_count": len(confirmed_rows),
            "confirmed_player_count": len(confirmed_rows),
            "excluded_player_count": len(rows) - len(confirmed_rows),
            "excluded_by_reason": _excluded_player_reasons(rows, session_type),
        },
        "players": players,
        "insight_cards": _insight_cards(players, eligibility, data_quality, game_analytics),
    }


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a conservative post-game consumer report.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Existing product run directory.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    args = parser.parse_args(argv)

    run_manifest_path = args.run_dir / "run_manifest.json"
    player_metrics_path = args.run_dir / "player_metrics.json"
    for required_path in (run_manifest_path, player_metrics_path):
        if not required_path.is_file():
            parser.error(f"required artifact not found: {required_path}")

    game_analytics_path = args.run_dir / "game_analytics.json"
    analytics_visuals_path = args.run_dir / "analytics_visuals" / "analytics_visuals_manifest.json"
    report = build_post_game_report(
        run_manifest=_read_json(run_manifest_path),
        player_metrics=_read_json(player_metrics_path),
        game_analytics=_read_json(game_analytics_path) if game_analytics_path.is_file() else None,
        analytics_visuals_manifest=(_read_json(analytics_visuals_path) if analytics_visuals_path.is_file() else None),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
