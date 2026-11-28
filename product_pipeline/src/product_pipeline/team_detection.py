from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import cv2
import numpy as np

from .goalkeeper_schedule import summarize_goalkeeper_schedule

TEAM_A = "team_a"
TEAM_B = "team_b"
GOALKEEPER = "goalkeeper"
NON_PLAYER = "non_player"
# Render-only role: a player the team stage saw but could not label with enough
# evidence. Never written to team_identification.json team_map (which stays
# None for untrusted labels); applied to render surfaces by run_game so weak
# labels show as neutral grey instead of a confident team color.
UNASSIGNED = "unassigned"
TEAM_ANALYTICS_IDS = {TEAM_A, TEAM_B}

DEFAULT_TEAM_DETECTION_CONFIG: Dict[str, Any] = {
    "n_samples": 20,
    "min_bbox_width_px": 12,
    "min_bbox_height_px": 12,
    "detector_score_min": 0.4,
    "min_valid_mask_fraction": 0.15,
    "hue_bins": 24,
    "saturation_bins": 8,
    "torso_height_ratio": 0.6,
    "torso_center_width_ratio": 0.8,
    "core_player_min_frames": 45,
    "core_player_min_presence_ratio": 0.15,
    "core_player_min_median_bbox_area_px2": 1200.0,
    "prototype_refinement_margin": 0.08,
    "low_confidence_margin": 0.02,
    "unassigned_margin_floor": 0.15,
    "goal_zone_depth_m": 6.0,
    "goal_zone_min_dwell_ratio": 0.45,
    "goal_zone_min_frames": 90,
    # An identity counts as a keeper only when elected to a goal slot for at least this share of the
    # frames it was seen (with player metrics); the schedule still renders part-time keepers.
    "goalkeeper_min_elected_share": 0.5,
    "feature_block_weights": {
        "hist": 1.0,
        "lab_ab": 0.6,
        "l": 0.4,
    },
    # `--team-seeds auto`: seeds picked by splitting the core outfield players' kit features in two
    # (_auto_team_seeds). The split is refused when its halves are closer than this (cosine) or one
    # has fewer core players than auto_seed_min_team_players; then nobody gets a team.
    "auto_seed_min_separation": 0.1,
    "auto_seed_min_team_players": 3,
    "auto_seed_max_per_team": 6,
    # With auto seeds, an inferred player whose kit is further from its team's prototype than
    # max(auto_kit_gate_min, auto_kit_gate_factor x the 90th percentile of that team's seed
    # distances) gets no team (a referee in a near-black kit next to a black-and-white team: QF-1
    # referee 0.053, the team's players 0.003-0.022).
    "auto_kit_gate_factor": 3.0,
    "auto_kit_gate_min": 0.04,
    # Rows the report leaves teamless can never be credited with a touch: split-off pieces of a player's track (under
    # core_player_min_presence_ratio) and players whose two kits are too close for unassigned_margin_floor. On QF-1
    # and QF-2 a fifth of the touches given to the wrong team belonged to one (2026-11-28, benchmark playbook rounds
    # 25-26). With this above 0, a split-off piece with at least this many colour observations, and a player left
    # unassigned for a low margin, get a touch_team_id (the nearer kit, inside the kit gate; see detect_teams'
    # _touch_team) for the touch stage only (touch_team_map): their team_id, the team maps, player metrics, renders
    # and the report are unchanged. 0: off.
    "touch_team_min_observations": 0,
}

AUTO_TEAM_SEEDS = "auto"


def _sample_frame_indices(total_frames: int, n_samples: int = 10) -> List[int]:
    if total_frames <= 0:
        return []
    if total_frames <= n_samples:
        return list(range(total_frames))
    step = total_frames / n_samples
    return [int(i * step) for i in range(n_samples)]


def _normalize_l2(values: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(values))
    if norm <= 1e-8:
        return values.astype(np.float32)
    return (values / norm).astype(np.float32)


def _normalize_lab_ab_block(values: np.ndarray) -> np.ndarray:
    if values.shape != (4,):
        raise ValueError(f"Expected Lab a/b stats to have shape (4,), got {values.shape!r}")
    scale = np.asarray([48.0, 48.0, 48.0, 48.0], dtype=np.float32)
    centered = np.asarray(
        [
            float(values[0]) - 128.0,
            float(values[1]),
            float(values[2]) - 128.0,
            float(values[3]),
        ],
        dtype=np.float32,
    )
    return (centered / scale).astype(np.float32)


def _normalize_l_block(values: np.ndarray) -> np.ndarray:
    if values.shape != (2,):
        raise ValueError(f"Expected Lab L stats to have shape (2,), got {values.shape!r}")
    scale = np.asarray([64.0, 64.0], dtype=np.float32)
    centered = np.asarray(
        [
            float(values[0]) - 128.0,
            float(values[1]),
        ],
        dtype=np.float32,
    )
    return (centered / scale).astype(np.float32)


def _fallback_color_for_global_id(global_id: int) -> Tuple[int, int, int]:
    rng = np.random.default_rng(int(global_id))
    bgr = rng.integers(70, 255, size=3)
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def color_for_player_assignment(global_id: int, team_id: str | None) -> Tuple[int, int, int]:
    if team_id == TEAM_A:
        return (255, 120, 60)
    if team_id == TEAM_B:
        return (60, 90, 255)
    if team_id == GOALKEEPER:
        return (0, 215, 255)
    if team_id == NON_PLAYER:
        return (165, 165, 165)
    if team_id == UNASSIGNED:
        return (110, 110, 110)
    return _fallback_color_for_global_id(global_id)


def _prepare_torso_roi(
    crop_bgr: np.ndarray,
    torso_height_ratio: float = 0.6,
    torso_center_width_ratio: float = 0.8,
) -> np.ndarray:
    h, w = crop_bgr.shape[:2]
    if h < 4 or w < 4:
        return crop_bgr
    torso_h = max(1, int(round(h * float(torso_height_ratio))))
    crop = crop_bgr[:torso_h, :]
    center_ratio = min(max(float(torso_center_width_ratio), 0.1), 1.0)
    if center_ratio >= 0.999:
        return crop
    torso_w = max(1, int(round(crop.shape[1] * center_ratio)))
    x1 = max(0, int(round((crop.shape[1] - torso_w) / 2.0)))
    x2 = min(crop.shape[1], x1 + torso_w)
    return crop[:, x1:x2]


def _grey_world_normalize(crop_bgr: np.ndarray) -> np.ndarray:
    if crop_bgr.size == 0:
        return crop_bgr
    crop = crop_bgr.astype(np.float32)
    channel_means = crop.reshape(-1, 3).mean(axis=0)
    target = float(np.mean(channel_means))
    scale = target / np.maximum(channel_means, 1e-6)
    normalized = np.clip(crop * scale.reshape(1, 1, 3), 0.0, 255.0)
    return normalized.astype(np.uint8)


def _extract_torso_histogram(crop_bgr: np.ndarray, hue_bins: int = 24) -> np.ndarray:
    if crop_bgr.size == 0:
        return np.zeros(hue_bins, dtype=np.float32)
    torso = _prepare_torso_roi(crop_bgr)
    h, w = torso.shape[:2]
    if h < 4 or w < 4:
        return np.zeros(hue_bins, dtype=np.float32)

    hsv = cv2.cvtColor(_grey_world_normalize(torso), cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]
    s_channel = hsv[:, :, 1]
    mask = ((v_channel > 30) & (v_channel < 240) & (s_channel > 20)).astype(np.uint8)
    hist = cv2.calcHist([hsv], [0], mask, [int(hue_bins)], [0, 180]).flatten().astype(np.float32)
    total = float(hist.sum())
    if total > 0.0:
        hist /= total
    return hist


def _extract_torso_feature(
    crop_bgr: np.ndarray,
    *,
    hue_bins: int = 24,
    saturation_bins: int = 8,
    torso_height_ratio: float = 0.6,
    torso_center_width_ratio: float = 0.8,
    feature_block_weights: Dict[str, float] | None = None,
) -> Tuple[np.ndarray, float]:
    weights = feature_block_weights or DEFAULT_TEAM_DETECTION_CONFIG["feature_block_weights"]
    torso = _prepare_torso_roi(
        crop_bgr,
        torso_height_ratio=torso_height_ratio,
        torso_center_width_ratio=torso_center_width_ratio,
    )
    h, w = torso.shape[:2]
    feature_len = int(hue_bins) + int(saturation_bins) + 4 + 2
    if h < 4 or w < 4:
        return np.zeros(feature_len, dtype=np.float32), 0.0

    normalized = _grey_world_normalize(torso)
    hsv = cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(normalized, cv2.COLOR_BGR2LAB)

    v_channel = hsv[:, :, 2]
    s_channel = hsv[:, :, 1]
    hist_mask = ((v_channel > 30) & (v_channel < 240) & (s_channel > 20)).astype(np.uint8)
    appearance_mask = (v_channel > 10).astype(np.uint8)
    valid_mask_fraction = float(appearance_mask.mean()) if appearance_mask.size else 0.0
    if valid_mask_fraction <= 0.0:
        return np.zeros(feature_len, dtype=np.float32), 0.0

    hue_hist = cv2.calcHist([hsv], [0], hist_mask, [int(hue_bins)], [0, 180]).flatten().astype(np.float32)
    sat_hist = cv2.calcHist([hsv], [1], hist_mask, [int(saturation_bins)], [0, 256]).flatten().astype(np.float32)
    hist_block = _normalize_l2(np.concatenate([hue_hist, sat_hist], axis=0))

    mask_bool = appearance_mask.astype(bool)
    lab_values = lab[mask_bool]
    if lab_values.size == 0:
        return np.zeros(feature_len, dtype=np.float32), 0.0

    l_channel = lab_values[:, 0].astype(np.float32)
    a_channel = lab_values[:, 1].astype(np.float32)
    b_channel = lab_values[:, 2].astype(np.float32)
    lab_ab_block = _normalize_lab_ab_block(
        np.asarray(
            [
                float(np.mean(a_channel)),
                float(np.std(a_channel)),
                float(np.mean(b_channel)),
                float(np.std(b_channel)),
            ],
            dtype=np.float32,
        )
    )
    l_block = _normalize_l_block(
        np.asarray(
            [
                float(np.mean(l_channel)),
                float(np.std(l_channel)),
            ],
            dtype=np.float32,
        )
    )

    feature = np.concatenate(
        [
            hist_block * float(weights.get("hist", 1.0)),
            lab_ab_block * float(weights.get("lab_ab", 0.6)),
            l_block * float(weights.get("l", 0.4)),
        ],
        axis=0,
    ).astype(np.float32)
    return feature, float(valid_mask_fraction)


def _member_track_ids(value: Any) -> List[int]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        values = value.split("|")
    elif isinstance(value, Iterable):
        values = value
    else:
        values = [value]
    return list(dict.fromkeys(int(item) for item in values if item not in (None, "")))


def _build_global_to_local_maps(
    global_track_map: List[Dict[str, Any]],
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    left_gid_to_lids: Dict[int, List[int]] = defaultdict(list)
    right_gid_to_lids: Dict[int, List[int]] = defaultdict(list)
    for row in global_track_map:
        gid = int(row["global_player_id"])
        for side, destination in (
            ("left", left_gid_to_lids),
            ("right", right_gid_to_lids),
        ):
            member_ids = _member_track_ids(row.get(f"{side}_member_track_ids"))
            representative_id = row.get(f"{side}_track_id")
            if not member_ids and representative_id not in (None, ""):
                member_ids.append(int(representative_id))
            for local_id in member_ids:
                if local_id >= 0 and local_id not in destination[gid]:
                    destination[gid].append(local_id)
    return dict(left_gid_to_lids), dict(right_gid_to_lids)


def _collect_player_observations(
    detections: Dict[str, Any],
    video_path: Path,
    global_id_to_local: Dict[int, Iterable[int]],
    *,
    n_samples: int = 20,
    min_bbox_width_px: int = 12,
    min_bbox_height_px: int = 12,
    detector_score_min: float = 0.4,
    min_valid_mask_fraction: float = 0.15,
    hue_bins: int = 24,
    saturation_bins: int = 8,
    torso_height_ratio: float = 0.6,
    torso_center_width_ratio: float = 0.8,
    feature_block_weights: Dict[str, float] | None = None,
    include_crops: bool = False,
) -> Dict[int, List[Dict[str, Any]]]:
    frames = detections.get("frames", [])
    local_to_global = {
        int(local_id): int(gid)
        for gid, local_ids in global_id_to_local.items()
        for local_id in local_ids
        if int(local_id) >= 0
    }
    candidate_rows: Dict[int, List[Tuple[int, List[float], float]]] = defaultdict(list)
    for frame in frames:
        fidx = int(frame.get("frame_index", -1))
        for track in frame.get("tracks", []):
            if track.get("class_name") != "person":
                continue
            lid = track.get("local_track_id")
            bbox = track.get("bbox_xyxy")
            score = float(track.get("score", 0.0))
            gid = local_to_global.get(int(lid)) if lid is not None else None
            if gid is not None and bbox:
                candidate_rows[gid].append((fidx, bbox, score))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}

    observations: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    frames_needed: Dict[int, List[Tuple[int, List[float], float]]] = defaultdict(list)
    for gid, entries in candidate_rows.items():
        entries.sort(key=lambda item: int(item[0]))
        for sample_index in _sample_frame_indices(len(entries), int(n_samples)):
            fidx, bbox, score = entries[sample_index]
            frames_needed[fidx].append((gid, bbox, score))

    camera_id = str(detections.get("camera_id", "unknown"))
    try:
        for fidx in sorted(frames_needed.keys()):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame_bgr = cap.read()
            if not ok:
                continue
            fh, fw = frame_bgr.shape[:2]
            for gid, bbox, score in frames_needed[fidx]:
                if score < float(detector_score_min):
                    continue
                x1 = max(0, int(bbox[0]))
                y1 = max(0, int(bbox[1]))
                x2 = min(fw, int(bbox[2]))
                y2 = min(fh, int(bbox[3]))
                bbox_w = x2 - x1
                bbox_h = y2 - y1
                if bbox_w < int(min_bbox_width_px) or bbox_h < int(min_bbox_height_px):
                    continue
                crop = frame_bgr[y1:y2, x1:x2]
                feature, valid_mask_fraction = _extract_torso_feature(
                    crop,
                    hue_bins=int(hue_bins),
                    saturation_bins=int(saturation_bins),
                    torso_height_ratio=float(torso_height_ratio),
                    torso_center_width_ratio=float(torso_center_width_ratio),
                    feature_block_weights=feature_block_weights,
                )
                if valid_mask_fraction < float(min_valid_mask_fraction):
                    continue
                bbox_area = float(bbox_w * bbox_h)
                weight = float(max(np.sqrt(max(bbox_area, 1.0)) * score * valid_mask_fraction, 1e-6))
                observation = {
                    "camera_id": camera_id,
                    "frame_index": int(fidx),
                    "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
                    "score": float(score),
                    "bbox_area_px2": bbox_area,
                    "valid_mask_fraction": float(valid_mask_fraction),
                    "weight": weight,
                    "feature": feature,
                }
                if include_crops:
                    observation["crop_bgr"] = crop.copy()
                observations[int(gid)].append(observation)
    finally:
        cap.release()

    return observations


def _merge_observations(*observation_maps: Dict[int, List[Dict[str, Any]]]) -> Dict[int, List[Dict[str, Any]]]:
    merged: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for observation_map in observation_maps:
        for gid, rows in observation_map.items():
            merged[int(gid)].extend(rows)
    return merged


def _aggregate_player_profiles(observations_by_gid: Dict[int, List[Dict[str, Any]]]) -> Dict[int, Dict[str, Any]]:
    profiles: Dict[int, Dict[str, Any]] = {}
    for gid, rows in observations_by_gid.items():
        if not rows:
            continue
        weights = np.asarray([float(row["weight"]) for row in rows], dtype=np.float64)
        feature_matrix = np.stack([np.asarray(row["feature"], dtype=np.float32) for row in rows], axis=0)
        total_weight = float(np.sum(weights))
        if total_weight <= 1e-8:
            continue
        embedding = np.average(feature_matrix, axis=0, weights=weights).astype(np.float32)
        profiles[int(gid)] = {
            "embedding": embedding,
            "observation_count": int(len(rows)),
            "median_bbox_area_px2": float(np.median([float(row["bbox_area_px2"]) for row in rows])),
            "mean_valid_mask_fraction": float(np.mean([float(row["valid_mask_fraction"]) for row in rows])),
            "camera_ids": sorted({str(row["camera_id"]) for row in rows}),
            "observations": rows,
        }
    return profiles


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a_norm = float(np.linalg.norm(a))
    b_norm = float(np.linalg.norm(b))
    if a_norm <= 1e-8 or b_norm <= 1e-8:
        return 1.0
    similarity = float(np.dot(a, b) / (a_norm * b_norm))
    similarity = max(-1.0, min(1.0, similarity))
    return float(1.0 - similarity)


def _compute_presence_ratio_by_gid(field_map_timeline: Dict[str, Any] | None) -> Dict[int, float]:
    if not field_map_timeline:
        return {}
    frames = field_map_timeline.get("frames", [])
    total_frames = max(len(frames), 1)
    counts: Counter[int] = Counter()
    for frame in frames:
        for player in frame.get("players", []):
            gid = player.get("global_player_id")
            if gid is not None:
                counts[int(gid)] += 1
    return {gid: float(count / total_frames) for gid, count in counts.items()}


def _compute_goal_zone_dwell(
    field_map_timeline: Dict[str, Any] | None,
    field_length_m: float | None,
    goal_zone_depth_m: float,
) -> Dict[int, Dict[str, Any]]:
    """Per-player dwell inside either goal zone (x < depth or x > length - depth).

    Goalkeepers park in these bands; outfielders only pass through. Uses the
    full (unpolished) timeline when available because goal mouths sit at the
    edges of camera coverage, where trust states drop and polished frames
    under-sample exactly the players this is meant to find.
    """
    if not field_map_timeline or field_length_m is None or field_length_m <= 2 * goal_zone_depth_m:
        return {}
    positioned: Counter[int] = Counter()
    in_zone: Counter[int] = Counter()
    for frame in field_map_timeline.get("frames", []):
        for player in frame.get("players", []):
            gid = player.get("global_player_id")
            x_m = player.get("x_m")
            if gid is None or x_m is None:
                continue
            positioned[int(gid)] += 1
            if float(x_m) < goal_zone_depth_m or float(x_m) > float(field_length_m) - goal_zone_depth_m:
                in_zone[int(gid)] += 1
    return {
        gid: {
            "positioned_frames": int(count),
            "goal_zone_frames": int(in_zone.get(gid, 0)),
            "dwell_ratio": float(in_zone.get(gid, 0) / count),
        }
        for gid, count in positioned.items()
    }


def _normalize_seed_list(values: Any) -> List[int]:
    if values in (None, ""):
        return []
    return [int(value) for value in values]


def _merge_team_detection_config(config: Dict[str, Any] | None) -> Dict[str, Any]:
    merged: Dict[str, Any] = {
        **DEFAULT_TEAM_DETECTION_CONFIG,
        "feature_block_weights": dict(DEFAULT_TEAM_DETECTION_CONFIG["feature_block_weights"]),
    }
    if not config:
        return merged
    for key, value in config.items():
        if key == "feature_block_weights" and isinstance(value, dict):
            merged["feature_block_weights"].update(value)
        elif value is not None:
            merged[key] = value
    return merged


def _load_and_validate_team_seeds(
    team_seeds_path: Path,
    *,
    valid_global_ids: Iterable[int],
    profiles: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    payload = json.loads(team_seeds_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Team seeds payload must be a JSON object: {team_seeds_path}")

    valid_ids = {int(gid) for gid in valid_global_ids}
    seeds = {
        TEAM_A: _normalize_seed_list(payload.get("team_a_global_ids")),
        TEAM_B: _normalize_seed_list(payload.get("team_b_global_ids")),
        GOALKEEPER: _normalize_seed_list(payload.get("goalkeeper_global_ids")),
        NON_PLAYER: _normalize_seed_list(payload.get("non_player_global_ids")),
    }
    holdout_payload = payload.get("holdout_labels") or {}
    holdout_labels = {
        TEAM_A: _normalize_seed_list(holdout_payload.get(TEAM_A)),
        TEAM_B: _normalize_seed_list(holdout_payload.get(TEAM_B)),
    }

    if not seeds[TEAM_A] or not seeds[TEAM_B]:
        raise ValueError("Team seeds must include at least one outfield player for each of team_a and team_b.")

    seen: Dict[int, str] = {}
    for label, ids in {**seeds, **{f"holdout_{k}": v for k, v in holdout_labels.items()}}.items():
        for gid in ids:
            if gid not in valid_ids:
                raise ValueError(f"Seeded global_player_id {gid} not found in global_track_map.")
            if gid in seen:
                raise ValueError(f"Global player ID {gid} appears in multiple seed lists: {seen[gid]} and {label}.")
            seen[gid] = label

    for label, ids in list(seeds.items()) + [(f"holdout_{label}", ids) for label, ids in holdout_labels.items()]:
        for gid in ids:
            if gid not in profiles:
                raise ValueError(f"Seeded global_player_id {gid} has no usable appearance profile for {label}.")

    warnings: List[str] = []
    if len(seeds[TEAM_A]) < 2:
        warnings.append("low_seed_count_team_a")
    if len(seeds[TEAM_B]) < 2:
        warnings.append("low_seed_count_team_b")

    return {
        "match_label": payload.get("match_label"),
        "seeds": seeds,
        "holdout_labels": holdout_labels,
        "warnings": warnings,
    }


def _build_core_player_flags(
    player_metrics: List[Dict[str, Any]],
    presence_ratio_by_gid: Dict[int, float],
    profiles: Dict[int, Dict[str, Any]],
    seeds: Dict[str, List[int]],
    config: Dict[str, Any],
) -> Dict[int, Dict[str, Any]]:
    frames_seen_by_gid = {
        int(row["global_player_id"]): int(row.get("frames_seen", 0))
        for row in player_metrics
        if row.get("global_player_id") is not None
    }
    all_gids = set(frames_seen_by_gid.keys()) | set(profiles.keys())
    special_ids = set(seeds[GOALKEEPER]) | set(seeds[NON_PLAYER])
    flags: Dict[int, Dict[str, Any]] = {}
    for gid in sorted(all_gids):
        profile = profiles.get(int(gid))
        frames_seen = int(frames_seen_by_gid.get(int(gid), 0))
        presence_ratio = float(presence_ratio_by_gid.get(int(gid), 0.0))
        median_bbox_area = float(profile["median_bbox_area_px2"]) if profile is not None else None
        if int(gid) in special_ids:
            flags[int(gid)] = {
                "is_core_player": False,
                "filtered_reason": "special_seed",
                "frames_seen": frames_seen,
                "presence_ratio": presence_ratio,
                "median_bbox_area_px2": median_bbox_area,
            }
            continue
        if profile is None:
            filtered_reason = "no_usable_appearance"
        elif frames_seen < int(config["core_player_min_frames"]):
            filtered_reason = "low_frames_seen"
        elif presence_ratio < float(config["core_player_min_presence_ratio"]):
            filtered_reason = "low_polished_presence"
        elif median_bbox_area is None or median_bbox_area < float(config["core_player_min_median_bbox_area_px2"]):
            filtered_reason = "small_bbox_area"
        else:
            filtered_reason = None
        flags[int(gid)] = {
            "is_core_player": filtered_reason is None,
            "filtered_reason": filtered_reason,
            "frames_seen": frames_seen,
            "presence_ratio": presence_ratio,
            "median_bbox_area_px2": median_bbox_area,
        }
    return flags


def _prototype_from_ids(ids: Iterable[int], profiles: Dict[int, Dict[str, Any]]) -> np.ndarray:
    embeddings = [np.asarray(profiles[int(gid)]["embedding"], dtype=np.float32) for gid in ids if int(gid) in profiles]
    if not embeddings:
        raise ValueError("Cannot build a prototype without usable seeded appearance embeddings.")
    return np.mean(np.stack(embeddings, axis=0), axis=0).astype(np.float32)


def _assign_candidate_players(
    candidate_ids: Iterable[int],
    profiles: Dict[int, Dict[str, Any]],
    prototype_a: np.ndarray,
    prototype_b: np.ndarray,
) -> Dict[int, Dict[str, Any]]:
    assignments: Dict[int, Dict[str, Any]] = {}
    for gid in candidate_ids:
        embedding = np.asarray(profiles[int(gid)]["embedding"], dtype=np.float32)
        distance_a = _cosine_distance(embedding, prototype_a)
        distance_b = _cosine_distance(embedding, prototype_b)
        if distance_a <= distance_b:
            team_id = TEAM_A
        else:
            team_id = TEAM_B
        assignments[int(gid)] = {
            "team_id": team_id,
            "distance_a": float(distance_a),
            "distance_b": float(distance_b),
            "margin": float(abs(distance_a - distance_b)),
        }
    return assignments


def _evaluate_holdout_accuracy(
    player_reports: Dict[int, Dict[str, Any]],
    holdout_labels: Dict[str, List[int]],
) -> Dict[str, Any] | None:
    holdout_pairs: List[Tuple[int, str]] = []
    for label in (TEAM_A, TEAM_B):
        for gid in holdout_labels.get(label, []):
            holdout_pairs.append((int(gid), label))
    if not holdout_pairs:
        return None
    correct = 0
    rows: List[Dict[str, Any]] = []
    for gid, expected_label in holdout_pairs:
        actual = player_reports.get(int(gid), {}).get("team_id")
        matched = actual == expected_label
        if matched:
            correct += 1
        rows.append(
            {
                "global_player_id": int(gid),
                "expected_team_id": expected_label,
                "predicted_team_id": actual,
                "matched": bool(matched),
            }
        )
    total = len(holdout_pairs)
    return {
        "total": int(total),
        "correct": int(correct),
        "accuracy": float(correct / total) if total > 0 else None,
        "rows": rows,
    }


def _skipped_team_result(status: str, warning: str, team_seeds_path: Any = None) -> Dict[str, Any]:
    return {
        "status": status,
        "method": "seeded_team_prototypes_v1",
        "team_map": {},
        "analytics_team_map": {},
        "player_reports": {},
        "summary": {
            "core_player_count": 0,
            "filtered_extra_count": 0,
            "assigned_team_a_count": 0,
            "assigned_team_b_count": 0,
            "goalkeeper_count": 0,
            "goalkeeper_identity_count": 0,
            "scheduled_goalkeeper_identity_count": 0,
            "active_goalkeeper_slot_count_max": 0,
            "active_goalkeeper_identity_count_max": 0,
            "non_player_count": 0,
            "low_confidence_assignment_count": 0,
            "mean_margin": None,
            "median_margin": None,
        },
        "warning_flags": [warning],
        "team_seeds_path": None if team_seeds_path is None else str(team_seeds_path),
    }


def _auto_team_seeds(
    profiles: Dict[int, Dict[str, Any]],
    core_flags: Dict[int, Dict[str, Any]],
    keeper_ids: Iterable[int],
    *,
    min_separation: float,
    min_team_players: int,
    max_per_team: int,
) -> Tuple[Dict[str, List[int]] | None, Dict[str, Any]]:
    """Seed both teams without a person: split the core outfield players' kit features in two.

    Weighted (frames seen) spherical 2-means over the unit kit embeddings, from the pair of players
    furthest apart and from ten seeded random starts; the lowest-cost split wins. Keepers are left out
    (their kit is often neither team's). The split is refused when the two halves' means are closer
    than `min_separation` or a half has fewer than `min_team_players`. Each team's seeds are its
    `max_per_team` (at most half the half) most typical members: closest to their own half's mean
    (an odd kit such as a referee's, clustered with the nearer team, is never a seed). Team A holds the core player seen the longest. Returns (seeds or None,
    report).
    """
    keepers = {int(gid) for gid in keeper_ids}
    candidates = sorted(
        gid for gid, meta in core_flags.items() if meta["is_core_player"] and gid in profiles and gid not in keepers
    )
    report: Dict[str, Any] = {"candidate_count": len(candidates)}
    if len(candidates) < 2 * int(min_team_players):
        report["refused"] = "too_few_core_players"
        return None, report
    vectors = np.stack([np.asarray(profiles[gid]["embedding"], dtype=np.float64) for gid in candidates])
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    weights = np.asarray([max(float(core_flags[gid]["frames_seen"]), 1.0) for gid in candidates])

    def two_means(start: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        centers = start.copy()
        labels = np.zeros(len(candidates), dtype=int)
        for _ in range(50):
            new_labels = np.argmax(vectors @ centers.T, axis=1)
            if (new_labels == labels).all() and _ > 0:
                break
            labels = new_labels
            for k in (0, 1):
                members = labels == k
                if members.any():
                    center = (vectors[members] * weights[members, None]).sum(axis=0)
                    centers[k] = center / max(float(np.linalg.norm(center)), 1e-12)
        cost = float(np.sum(weights * (1.0 - np.sum(vectors * centers[labels], axis=1))))
        return cost, labels, centers

    similarity = vectors @ vectors.T
    first, second = np.unravel_index(int(np.argmin(similarity)), similarity.shape)
    starts = [vectors[[first, second]]]
    rng = np.random.default_rng(0)
    for _ in range(10):
        starts.append(vectors[rng.choice(len(candidates), 2, replace=False)])
    _cost, labels, centers = min((two_means(start) for start in starts), key=lambda result: result[0])

    separation = float(1.0 - float(centers[0] @ centers[1]))
    sizes = [int(np.sum(labels == k)) for k in (0, 1)]
    report.update(separation=round(separation, 4), team_sizes=sizes)
    if separation < float(min_separation):
        report["refused"] = "kits_too_similar"
        return None, report
    if min(sizes) < int(min_team_players):
        report["refused"] = "too_few_players_in_a_team"
        return None, report

    longest = candidates[int(np.argmax(weights))]
    team_of_cluster = {int(labels[candidates.index(longest)]): TEAM_A}
    team_of_cluster[1 - next(iter(team_of_cluster))] = TEAM_B
    seeds: Dict[str, List[int]] = {TEAM_A: [], TEAM_B: [], GOALKEEPER: [], NON_PLAYER: []}
    for k in (0, 1):
        members = [i for i in range(len(candidates)) if labels[i] == k]
        typical = sorted(
            (i for i in members if float(vectors[i] @ centers[k]) > float(vectors[i] @ centers[1 - k])),
            key=lambda i: (float(vectors[i] @ centers[k]), weights[i]),
            reverse=True,
        )
        take = min(int(max_per_team), max(1, len(members) // 2))
        seeds[team_of_cluster[k]] = sorted(candidates[i] for i in typical[:take])
    report["seeds"] = {TEAM_A: seeds[TEAM_A], TEAM_B: seeds[TEAM_B]}
    return seeds, report


def detect_teams(
    left_detections: Dict[str, Any],
    right_detections: Dict[str, Any],
    left_video: Path,
    right_video: Path,
    global_track_map: List[Dict[str, Any]],
    team_seeds_path: Path | None = None,
    player_metrics: List[Dict[str, Any]] | None = None,
    polished_field_map_timeline: Dict[str, Any] | None = None,
    config: Dict[str, Any] | None = None,
    field_length_m: float | None = None,
    full_field_map_timeline: Dict[str, Any] | None = None,
    goalkeeper_schedule: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    cfg = _merge_team_detection_config(config)
    if team_seeds_path is None:
        return _skipped_team_result("skipped_no_team_seeds", "team_identification_skipped_no_seeds")

    left_gid_to_lid, right_gid_to_lid = _build_global_to_local_maps(global_track_map)
    left_observations = _collect_player_observations(
        left_detections,
        left_video,
        left_gid_to_lid,
        n_samples=int(cfg["n_samples"]),
        min_bbox_width_px=int(cfg["min_bbox_width_px"]),
        min_bbox_height_px=int(cfg["min_bbox_height_px"]),
        detector_score_min=float(cfg["detector_score_min"]),
        min_valid_mask_fraction=float(cfg["min_valid_mask_fraction"]),
        hue_bins=int(cfg["hue_bins"]),
        saturation_bins=int(cfg["saturation_bins"]),
        torso_height_ratio=float(cfg["torso_height_ratio"]),
        torso_center_width_ratio=float(cfg["torso_center_width_ratio"]),
        feature_block_weights=cfg["feature_block_weights"],
    )
    right_observations = _collect_player_observations(
        right_detections,
        right_video,
        right_gid_to_lid,
        n_samples=int(cfg["n_samples"]),
        min_bbox_width_px=int(cfg["min_bbox_width_px"]),
        min_bbox_height_px=int(cfg["min_bbox_height_px"]),
        detector_score_min=float(cfg["detector_score_min"]),
        min_valid_mask_fraction=float(cfg["min_valid_mask_fraction"]),
        hue_bins=int(cfg["hue_bins"]),
        saturation_bins=int(cfg["saturation_bins"]),
        torso_height_ratio=float(cfg["torso_height_ratio"]),
        torso_center_width_ratio=float(cfg["torso_center_width_ratio"]),
        feature_block_weights=cfg["feature_block_weights"],
    )
    profiles = _aggregate_player_profiles(_merge_observations(left_observations, right_observations))
    presence_ratio_by_gid = _compute_presence_ratio_by_gid(polished_field_map_timeline)
    goal_zone_stats = _compute_goal_zone_dwell(
        full_field_map_timeline if full_field_map_timeline is not None else polished_field_map_timeline,
        field_length_m,
        float(cfg["goal_zone_depth_m"]),
    )

    frames_seen_by_gid = {
        int(row["global_player_id"]): int(row.get("frames_seen", 0))
        for row in player_metrics or []
        if row.get("global_player_id") is not None
    }

    def _keeper_flavored(gid: int) -> bool:
        # A keeper-slot schedule is the authoritative signal: an identity is a
        # goalkeeper in proportion to the time it was ELECTED to a goal slot,
        # not the share of its own (possibly 9-second) life spent near a goal.
        if goalkeeper_schedule is not None:
            elected = int((goalkeeper_schedule.get("elected_frames_by_gid") or {}).get(int(gid), 0))
            # Over a whole match most long-lived defenders are elected for some windows; a keeper
            # is elected for most of its own time (QF-1: the two keepers 0.74 and 0.85, every
            # outfield identity 0.10 or less). Without frame counts the share is not checked.
            seen = frames_seen_by_gid.get(int(gid), 0)
            return elected >= int(cfg["goal_zone_min_frames"]) and (
                seen <= 0 or elected >= float(cfg["goalkeeper_min_elected_share"]) * seen
            )
        zone = goal_zone_stats.get(int(gid))
        if zone is None:
            return False
        return int(zone["positioned_frames"]) >= int(cfg["goal_zone_min_frames"]) and float(
            zone["dwell_ratio"]
        ) >= float(cfg["goal_zone_min_dwell_ratio"])

    auto_seed_report: Dict[str, Any] | None = None
    if str(team_seeds_path) == AUTO_TEAM_SEEDS:
        unseeded = {TEAM_A: [], TEAM_B: [], GOALKEEPER: [], NON_PLAYER: []}
        keeper_like = {
            int(gid)
            for gid in set(goal_zone_stats) | set((goalkeeper_schedule or {}).get("elected_frames_by_gid") or {})
            if _keeper_flavored(int(gid))
        }
        auto_seeds, auto_seed_report = _auto_team_seeds(
            profiles,
            _build_core_player_flags(player_metrics or [], presence_ratio_by_gid, profiles, unseeded, cfg),
            keeper_like,
            min_separation=float(cfg["auto_seed_min_separation"]),
            min_team_players=int(cfg["auto_seed_min_team_players"]),
            max_per_team=int(cfg["auto_seed_max_per_team"]),
        )
        if auto_seeds is None:
            result = _skipped_team_result("skipped_auto_seeds_refused", "auto_team_seeds_refused", team_seeds_path)
            result["auto_seed_report"] = auto_seed_report
            return result
        seed_payload = {
            "match_label": None,
            "seeds": auto_seeds,
            "holdout_labels": {TEAM_A: [], TEAM_B: []},
            "warnings": ["auto_team_seeds"],
        }
    else:
        seed_payload = _load_and_validate_team_seeds(
            team_seeds_path,
            valid_global_ids=[int(row["global_player_id"]) for row in global_track_map],
            profiles=profiles,
        )
    core_flags = _build_core_player_flags(
        player_metrics or [],
        presence_ratio_by_gid,
        profiles,
        seed_payload["seeds"],
        cfg,
    )

    seeds = seed_payload["seeds"]
    holdout_labels = seed_payload["holdout_labels"]
    warning_flags: List[str] = list(seed_payload["warnings"])

    prototype_a = _prototype_from_ids(seeds[TEAM_A], profiles)
    prototype_b = _prototype_from_ids(seeds[TEAM_B], profiles)

    holdout_ids = set(holdout_labels.get(TEAM_A, [])) | set(holdout_labels.get(TEAM_B, []))

    team_seed_ids = set(seeds[TEAM_A]) | set(seeds[TEAM_B])
    explicit_ids = team_seed_ids | set(seeds[GOALKEEPER]) | set(seeds[NON_PLAYER]) | holdout_ids

    auto_goalkeeper_ids: set[int] = set()
    flagged_ids = set(goal_zone_stats.keys())
    if goalkeeper_schedule is not None:
        flagged_ids |= {int(g) for g in (goalkeeper_schedule.get("elected_frames_by_gid") or {})}
    for gid in sorted(flagged_ids):
        if not _keeper_flavored(int(gid)):
            continue
        if gid in explicit_ids:
            # Operator labels always win, but a team seed parked in a goal zone
            # is the classic wrong-seed mistake — surface it for audit.
            if gid in team_seed_ids:
                warning_flags.append(f"seeded_team_player_high_goal_zone_dwell_g{gid}")
            elif gid in holdout_ids:
                # A keeper used as a holdout corrupts the holdout-accuracy
                # audit itself — surface it just like a suspect seed.
                warning_flags.append(f"holdout_player_high_goal_zone_dwell_g{gid}")
            continue
        auto_goalkeeper_ids.add(int(gid))

    candidate_ids = [
        gid
        for gid, meta in core_flags.items()
        if meta["is_core_player"]
        and gid not in set(seeds[TEAM_A]) | set(seeds[TEAM_B]) | set(seeds[GOALKEEPER]) | set(seeds[NON_PLAYER])
        and gid not in auto_goalkeeper_ids
    ]

    # Keepers get a team too: a rotating keeper is a team member whose role is
    # a time window, so keeper-flavored identities (auto or seeded) are scored
    # against the team prototypes for a base team — but never join refinement,
    # where an odd keeper kit could drag a prototype.
    keeper_flavored_ids = sorted(gid for gid in (auto_goalkeeper_ids | set(seeds[GOALKEEPER])) if int(gid) in profiles)
    assignment_ids = list(candidate_ids) + keeper_flavored_ids
    assignments = _assign_candidate_players(assignment_ids, profiles, prototype_a, prototype_b)
    refinement_margin = float(cfg["prototype_refinement_margin"])
    refinement_support_a = list(seeds[TEAM_A])
    refinement_support_b = list(seeds[TEAM_B])
    keeper_flavored_set = set(keeper_flavored_ids)
    for gid, assignment in assignments.items():
        if gid in holdout_ids or gid in keeper_flavored_set:
            continue
        if float(assignment["margin"]) >= refinement_margin:
            if assignment["team_id"] == TEAM_A:
                refinement_support_a.append(int(gid))
            else:
                refinement_support_b.append(int(gid))
    prototype_a = _prototype_from_ids(refinement_support_a, profiles)
    prototype_b = _prototype_from_ids(refinement_support_b, profiles)
    assignments = _assign_candidate_players(assignment_ids, profiles, prototype_a, prototype_b)

    kit_gate: Dict[str, float] = {}
    if auto_seed_report is not None:
        for team, prototype in ((TEAM_A, prototype_a), (TEAM_B, prototype_b)):
            seed_distances = [_cosine_distance(np.asarray(profiles[g]["embedding"]), prototype) for g in seeds[team]]
            kit_gate[team] = max(
                float(cfg["auto_kit_gate_min"]),
                float(cfg["auto_kit_gate_factor"]) * float(np.percentile(seed_distances, 90)),
            )
        auto_seed_report["kit_gate"] = {team: round(value, 4) for team, value in kit_gate.items()}

    def _kit_mismatch(gid: int, assignment: Dict[str, Any] | None = None) -> bool:
        assignment = assignment if assignment is not None else assignments.get(int(gid))
        if not kit_gate or assignment is None:
            return False
        own = assignment["distance_a"] if assignment["team_id"] == TEAM_A else assignment["distance_b"]
        return float(own) > kit_gate[assignment["team_id"]]

    # Split-off pieces with enough colour observations: a team for the touch stage only.
    touch_min = int(cfg["touch_team_min_observations"])
    touch_ids = sorted(
        int(gid)
        for gid, meta in core_flags.items()
        if touch_min > 0
        and not meta["is_core_player"]
        and int(gid) in profiles
        and int(profiles[int(gid)]["observation_count"]) >= touch_min
        and int(gid) not in explicit_ids
        and int(gid) not in auto_goalkeeper_ids
    )
    touch_assignments = _assign_candidate_players(touch_ids, profiles, prototype_a, prototype_b) if touch_ids else {}

    def _touch_team(gid: int, assignment: Dict[str, Any]) -> Tuple[str | None, str | None]:
        """The touch stage's team for a row the report leaves teamless: the nearer kit when the row wears it (the kit
        gate) and the call is not a coin flip (low_confidence_margin). The display's unassigned_margin_floor keeps
        players whose two kits are close uncoloured on the minimap, and so out of the touches: on QF-2 three
        outfield players present 48-92% of the match (2026-11-28). Without a kit gate (seeds from a file) a referee
        could pass, so the display floor stays."""
        if kit_gate:
            if _kit_mismatch(gid, assignment):
                return None, "unassigned_kit_mismatch"
            floor = float(cfg["low_confidence_margin"])
        else:
            floor = float(cfg["unassigned_margin_floor"])
        if float(assignment["margin"]) < floor:
            return None, "unassigned_low_margin"
        return str(assignment["team_id"]), None

    def _base_team(gid: int) -> Dict[str, Any]:
        assignment = assignments.get(int(gid))
        if assignment is None:
            return {"base_team_id": None}
        trusted = float(assignment["margin"]) >= float(cfg["unassigned_margin_floor"])
        return {
            "base_team_id": assignment["team_id"] if trusted else None,
            "distance_a": assignment["distance_a"],
            "distance_b": assignment["distance_b"],
            "margin": assignment["margin"],
        }

    player_reports: Dict[int, Dict[str, Any]] = {}
    all_report_gids = (
        set(core_flags.keys())
        | set(seeds[TEAM_A])
        | set(seeds[TEAM_B])
        | set(seeds[GOALKEEPER])
        | set(seeds[NON_PLAYER])
        | auto_goalkeeper_ids
    )

    for gid in sorted(all_report_gids):
        base_meta = dict(core_flags.get(int(gid), {}))
        base_report = {
            "global_player_id": int(gid),
            "team_id": None,
            "assignment_source": None,
            "distance_a": None,
            "distance_b": None,
            "margin": None,
            "is_core_player": bool(base_meta.get("is_core_player", False)),
            "filtered_reason": base_meta.get("filtered_reason"),
            "frames_seen": int(base_meta.get("frames_seen", 0)),
            "presence_ratio": float(base_meta.get("presence_ratio", 0.0)),
            "median_bbox_area_px2": base_meta.get("median_bbox_area_px2"),
            "observation_count": int(profiles.get(int(gid), {}).get("observation_count", 0)),
            "goal_zone_dwell_ratio": (
                float(goal_zone_stats[int(gid)]["dwell_ratio"]) if int(gid) in goal_zone_stats else None
            ),
        }
        if gid in seeds[TEAM_A]:
            distances = _assign_candidate_players([gid], profiles, prototype_a, prototype_b)[gid]
            base_report.update(
                {
                    "team_id": TEAM_A,
                    "assignment_source": "seed",
                    "distance_a": distances["distance_a"],
                    "distance_b": distances["distance_b"],
                    "margin": distances["margin"],
                }
            )
        elif gid in seeds[TEAM_B]:
            distances = _assign_candidate_players([gid], profiles, prototype_a, prototype_b)[gid]
            base_report.update(
                {
                    "team_id": TEAM_B,
                    "assignment_source": "seed",
                    "distance_a": distances["distance_a"],
                    "distance_b": distances["distance_b"],
                    "margin": distances["margin"],
                }
            )
        elif gid in seeds[GOALKEEPER]:
            base_report.update({"team_id": GOALKEEPER, "assignment_source": "gk_seed", **_base_team(gid)})
        elif gid in seeds[NON_PLAYER]:
            base_report.update({"team_id": NON_PLAYER, "assignment_source": "non_player_seed"})
        elif gid in auto_goalkeeper_ids:
            base_report.update({"team_id": GOALKEEPER, "assignment_source": "gk_zone_inferred", **_base_team(gid)})
        elif gid in assignments:
            assignment = assignments[gid]
            if _kit_mismatch(gid):
                # Wears neither team's kit closely enough (a referee, staff): no team label.
                base_report.update(
                    {
                        "team_id": None,
                        "assignment_source": "unassigned_kit_mismatch",
                        "distance_a": assignment["distance_a"],
                        "distance_b": assignment["distance_b"],
                        "margin": assignment["margin"],
                    }
                )
            elif float(assignment["margin"]) < float(cfg["unassigned_margin_floor"]):
                # Too close to both prototypes to trust: keep the distances for
                # audit but publish no team label, so the player renders neutral
                # instead of wearing a confidently wrong color.
                base_report.update(
                    {
                        "team_id": None,
                        "assignment_source": "unassigned_low_margin",
                        "distance_a": assignment["distance_a"],
                        "distance_b": assignment["distance_b"],
                        "margin": assignment["margin"],
                    }
                )
            else:
                base_report.update(
                    {
                        "team_id": assignment["team_id"],
                        "assignment_source": "inferred",
                        "distance_a": assignment["distance_a"],
                        "distance_b": assignment["distance_b"],
                        "margin": assignment["margin"],
                    }
                )
        touch, inferred_as = touch_assignments.get(int(gid)), "split_piece_inferred"
        if touch is None and base_report.get("assignment_source") == "unassigned_low_margin" and touch_min > 0:
            touch, inferred_as = assignments.get(int(gid)), "low_margin_player_inferred"
        if touch is not None and base_report["team_id"] is None:
            touch_team, reason = _touch_team(gid, touch)
            touch_source = inferred_as if touch_team is not None else reason
            base_report.update(
                {
                    "touch_team_id": touch_team,
                    "touch_team_source": touch_source,
                    "touch_team_distance_a": touch["distance_a"],
                    "touch_team_distance_b": touch["distance_b"],
                    "touch_team_margin": touch["margin"],
                }
            )
        player_reports[int(gid)] = base_report

    low_confidence_margin = float(cfg["low_confidence_margin"])
    analytics_team_map: Dict[int, str] = {}
    full_team_map: Dict[int, str] = {}
    inferred_margins: List[float] = []
    low_confidence_assignment_count = 0
    filtered_extra_count = 0

    for gid, report in player_reports.items():
        team_id = report.get("team_id")
        if team_id is not None:
            full_team_map[int(gid)] = str(team_id)
        if report.get("assignment_source") == "inferred" and report.get("margin") is not None:
            inferred_margins.append(float(report["margin"]))
            if float(report["margin"]) < low_confidence_margin:
                low_confidence_assignment_count += 1
        if not report.get("is_core_player") and report.get("assignment_source") not in {"gk_seed", "non_player_seed"}:
            filtered_extra_count += 1

        if (
            report.get("is_core_player")
            and team_id in TEAM_ANALYTICS_IDS
            and (
                report.get("assignment_source") == "seed"
                or report.get("margin") is None
                or float(report.get("margin", 0.0)) >= low_confidence_margin
            )
        ):
            analytics_team_map[int(gid)] = str(team_id)

    holdout = _evaluate_holdout_accuracy(player_reports, holdout_labels)
    if holdout and holdout.get("accuracy") is not None and float(holdout["accuracy"]) < 0.9:
        warning_flags.append("low_holdout_accuracy")
    if inferred_margins and float(np.median(np.asarray(inferred_margins, dtype=np.float64))) < refinement_margin:
        warning_flags.append("low_median_assignment_margin")
    if low_confidence_assignment_count > 0:
        warning_flags.append("low_confidence_assignments_present")
    if not analytics_team_map:
        warning_flags.append("no_analytics_team_labels")

    goalkeeper_identity_count = int(sum(1 for report in player_reports.values() if report.get("team_id") == GOALKEEPER))
    schedule_summary = summarize_goalkeeper_schedule(goalkeeper_schedule)
    summary = {
        "core_player_count": int(sum(1 for report in player_reports.values() if report.get("is_core_player"))),
        "filtered_extra_count": int(filtered_extra_count),
        "assigned_team_a_count": int(sum(1 for report in player_reports.values() if report.get("team_id") == TEAM_A)),
        "assigned_team_b_count": int(sum(1 for report in player_reports.values() if report.get("team_id") == TEAM_B)),
        "goalkeeper_count": goalkeeper_identity_count,
        "goalkeeper_identity_count": goalkeeper_identity_count,
        "non_player_count": int(sum(1 for report in player_reports.values() if report.get("team_id") == NON_PLAYER)),
        "low_confidence_assignment_count": int(low_confidence_assignment_count),
        "unassigned_low_margin_count": int(
            sum(1 for report in player_reports.values() if report.get("assignment_source") == "unassigned_low_margin")
        ),
        "auto_goalkeeper_count": int(
            sum(1 for report in player_reports.values() if report.get("assignment_source") == "gk_zone_inferred")
        ),
        "mean_margin": float(np.mean(np.asarray(inferred_margins, dtype=np.float64))) if inferred_margins else None,
        "median_margin": float(np.median(np.asarray(inferred_margins, dtype=np.float64))) if inferred_margins else None,
        "seed_counts": {
            TEAM_A: int(len(seeds[TEAM_A])),
            TEAM_B: int(len(seeds[TEAM_B])),
            GOALKEEPER: int(len(seeds[GOALKEEPER])),
            NON_PLAYER: int(len(seeds[NON_PLAYER])),
        },
    }
    summary.update(schedule_summary)
    if holdout is not None:
        summary["holdout_accuracy"] = holdout.get("accuracy")

    result = {
        "status": "ok",
        "method": "seeded_team_prototypes_v1",
        "team_map": full_team_map,
        "analytics_team_map": analytics_team_map,
        "player_reports": player_reports,
        "summary": summary,
        "warnings": list(dict.fromkeys(warning_flags)),
        "warning_flags": list(dict.fromkeys(warning_flags)),
        "team_seeds_path": str(team_seeds_path),
        "seed_source": "auto" if auto_seed_report is not None else "file",
        "auto_seed_report": auto_seed_report,
        "goalkeeper_schedule": goalkeeper_schedule,
        "match_label": seed_payload.get("match_label"),
        "seeds": {
            TEAM_A: list(seeds[TEAM_A]),
            TEAM_B: list(seeds[TEAM_B]),
            GOALKEEPER: list(seeds[GOALKEEPER]),
            NON_PLAYER: list(seeds[NON_PLAYER]),
        },
        "holdout_labels": holdout_labels,
        "holdout": holdout,
        "config": {
            "n_samples": int(cfg["n_samples"]),
            "detector_score_min": float(cfg["detector_score_min"]),
            "min_valid_mask_fraction": float(cfg["min_valid_mask_fraction"]),
            "prototype_refinement_margin": float(cfg["prototype_refinement_margin"]),
            "low_confidence_margin": float(cfg["low_confidence_margin"]),
            "core_player_min_frames": int(cfg["core_player_min_frames"]),
            "core_player_min_presence_ratio": float(cfg["core_player_min_presence_ratio"]),
            "core_player_min_median_bbox_area_px2": float(cfg["core_player_min_median_bbox_area_px2"]),
        },
    }
    if touch_min > 0:  # only with the option on, so runs without it write exactly what they did
        touch_team_map = {
            int(gid): str(report["touch_team_id"])
            for gid, report in player_reports.items()
            if report.get("touch_team_id") is not None
        }
        result["touch_team_map"] = touch_team_map
        result["summary"]["touch_team_count"] = len(touch_team_map)
        result["summary"]["touch_team_candidates"] = sum(1 for r in player_reports.values() if "touch_team_source" in r)
        result["config"]["touch_team_min_observations"] = touch_min
    return result
