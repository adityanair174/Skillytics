"""Your sprints vs your usual: a sprint profile per player per match, compared with the player's own earlier matches.

Research prototype for after the Pro Kick pilot (write-up: ``product_pipeline/SPRINTS_VS_USUAL_2026_11.md``). It reads
only what a finished run already wrote and changes nothing in the product path. The input is the polished field-map
timeline that ``run_game`` feeds to ``distance_metrics.compute_player_metrics_with_quality``; this module calls that same
function on the whole match, on each quarter and on about one-minute blocks, so every number follows the product's
speed policy exactly:

- **top speed**: best fully observed ``SUSTAINED_SPEED_WINDOW_S`` window, capped at ``REPORT_SPEED_CAP_MPS``;
- **hard accelerations**: runs of at least ``ACCEL_EFFORT_THRESHOLD_MPS2`` lasting ``ACCEL_EFFORT_MIN_DURATION_S``,
  also given per 10 observed minutes because coverage differs between matches;
- **late-match drop-off**: the high-speed share of distance (chord speed >= ``HSR_MIN_SPEED_MPS``, the product's run
  and sprint zones) in the last quarter of playing time divided by the same share in the first quarter. With a
  detected half-time cut the first quarter is the first half's first half and the last quarter the second half's
  second half, so the break never falls inside either.

A value counts only where the product's own per-player gates pass (``post_game_report``: a confirmed core outfield
player of team A or B, the coverage gate of the metric family, the speed-cap and clean-window rules); run-level
calibration status is reported beside it, not used to drop players. Each value carries a block-bootstrap standard
error and each match an odd/even-block split-half, so a change against a player's usual is called real only when it
is larger than the noise. Players are linked across matches only through an explicit player map (app tags or a
manual mapping; the map file says which) or, for footage with hand labels, through ``serve_player_identity_labeler``
labels.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from product_pipeline.distance_metrics import (
    ACCEL_EFFORT_MIN_DURATION_S,
    ACCEL_EFFORT_THRESHOLD_MPS2,
    REPORT_SPEED_CAP_MPS,
    SUSTAINED_SPEED_WINDOW_S,
    compute_player_metrics_with_quality,
)
from product_pipeline.post_game_report import (
    COVERAGE_GATE_PCT,
    MIN_SUSTAINED_SPEED_VALID_WINDOW_S,
    _confirmed_player,
)

SCHEMA = "sprint_profile_vs_usual/1"
PLAYER_MAP_SCHEMA = "sprint_profile_player_map/1"
PLAYER_MAP_SOURCES = ("app_tags", "manual", "identity_labels")
METRICS = ("top_speed_mps", "accel_rate_per_10min", "late_dropoff_ratio")
# The product's run (4-6 m/s) and sprint (> 6 m/s) zones, both classified by chord speed in distance_metrics.
HSR_MIN_SPEED_MPS = 4.0
# Resampling blocks: about a minute in a whole match, shorter in a clip so it still has MIN_BLOCKS of them. A
# quarter needs at least two blocks before its share gets an error.
BLOCK_S = 60.0
MIN_BLOCKS = 8
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 20261127
# Research gates, not product ones: each compared quarter must be at least half observed, or the share is a
# handful of steps; and "late in the match" needs a match, not a clip.
QUARTER_MIN_OBSERVED_PCT = 50.0
DROPOFF_MIN_MATCH_S = 600.0
# Where hand labels exist, a row is one person when this share of its labelled sightings is the same player
# (evaluate_player_identity_labels.PURE_SHARE).
LABEL_PURE_SHARE = 0.9
CHANGE_Z = 2.0
METRIC_GATES = {
    "top_speed_mps": "sustained_speed",
    "accel_rate_per_10min": "physical_efforts",
    "late_dropoff_ratio": "speed_zones",
}


@dataclass
class RunTracks:
    """One finished run, reduced to what the sprint profile needs."""

    match_id: str
    run_dir: Path
    fps: float
    aligned_frames: int
    settings: Dict[str, Any]
    breaks_s: List[float]
    frames: List[Dict[str, Any]]
    product_rows: Dict[int, Dict[str, Any]]
    calibration_status: Optional[str] = None
    production_ready: Optional[bool] = None
    _frame_index: List[int] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.frames.sort(key=lambda frame: frame["aligned_frame_index"])
        self._frame_index = [int(frame["aligned_frame_index"]) for frame in self.frames]

    @property
    def duration_s(self) -> float:
        return self.aligned_frames / self.fps

    def frames_between(self, start: int, end: int) -> List[Dict[str, Any]]:
        lo = bisect.bisect_left(self._frame_index, start)
        hi = bisect.bisect_left(self._frame_index, end)
        return self.frames[lo:hi]


def track_frames_from_field_map(field_map: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """``field_map_export.field_map_timeline_to_track_timeline`` slimmed to the keys distance_metrics reads."""
    frames: List[Dict[str, Any]] = []
    for frame in field_map.get("frames", []):
        tracks = [
            {
                "global_player_id": int(player["global_player_id"]),
                "field_xy_m": [float(player["x_m"]), float(player["y_m"])],
                "camera_id": str(player.get("camera_support", "fused")),
                "score": float(player.get("support_score", 1.0)),
            }
            for player in frame.get("players", [])
            if player.get("global_player_id") is not None
        ]
        frames.append({"aligned_frame_index": int(frame.get("aligned_frame_index", -1)), "tracks": tracks})
    return frames


def _player_rows(payload: Any) -> List[Dict[str, Any]]:
    rows = payload.get("players", []) if isinstance(payload, dict) else payload
    return [dict(row) for row in rows or [] if isinstance(row, dict) and row.get("global_player_id") is not None]


def load_run(run_dir: Path, match_id: Optional[str] = None) -> RunTracks:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    settings = manifest.get("settings") or {}
    fps = float(manifest.get("fps") or settings.get("fps") or 30.0)
    field_map = json.loads((run_dir / "field_map_timeline_polished.json").read_text(encoding="utf-8"))
    frames = track_frames_from_field_map(field_map)
    alignment = manifest.get("alignment") or field_map.get("alignment") or {}
    aligned_frames = int(
        alignment.get("aligned_frames") or (max((f["aligned_frame_index"] for f in frames), default=-1) + 1)
    )
    del field_map
    relink = (manifest.get("identity") or {}).get("period_relink") or {}
    breaks_s = [float(value) for value in relink.get("breaks_s") or []]
    rows = _player_rows(json.loads((run_dir / "player_metrics.json").read_text(encoding="utf-8")))
    distance_quality = manifest.get("distance_quality") or {}
    return RunTracks(
        match_id=match_id or run_dir.name,
        run_dir=run_dir,
        fps=fps,
        aligned_frames=aligned_frames,
        settings={
            "min_step_m": float(settings.get("min_step_m", 0.03)),
            "max_speed_mps": float(settings.get("max_speed_mps", 11.0)),
            "gap_fill_max_frames": int(settings.get("gap_fill_max_frames", 45)),
            "fusion_mode": str(settings.get("fusion_mode", "confidence_weighted")),
        },
        breaks_s=breaks_s,
        frames=frames,
        product_rows={int(row["global_player_id"]): row for row in rows},
        calibration_status=(distance_quality.get("calibration_accuracy_validation") or {}).get("status"),
        production_ready=(manifest.get("production_readiness") or {}).get("passes"),
    )


def window_metrics(run: RunTracks, start: int, end: int) -> Dict[int, Dict[str, Any]]:
    """The product's distance metrics over aligned frames [start, end), keyed by global player id."""
    rows, _quality = compute_player_metrics_with_quality(
        timeline={"frames": run.frames_between(start, end)},
        global_track_map=[],
        fps=run.fps,
        min_step_m=run.settings["min_step_m"],
        max_speed_mps=run.settings["max_speed_mps"],
        gap_fill_max_frames=run.settings["gap_fill_max_frames"],
        fusion_mode=run.settings["fusion_mode"],
        # The polished field map holds at most one fused position per player per frame, so camera weights never apply.
        camera_rmse_m=None,
    )
    return {int(row["global_player_id"]): row for row in rows}


def playing_quarters(aligned_frames: int, fps: float, breaks_s: Sequence[float] = ()) -> List[Tuple[int, int]]:
    """Four [start, end) frame ranges. With a half-time cut, each half is split in two; otherwise the match is."""
    if aligned_frames < 4:
        raise ValueError("a match needs at least four frames to have quarters")
    cuts = sorted(int(round(b * fps)) for b in breaks_s if 0 < b * fps < aligned_frames)
    if cuts:
        cut = cuts[0]
        first = cut // 2
        second = cut + (aligned_frames - cut) // 2
        bounds = [0, first, cut, second, aligned_frames]
    else:
        bounds = [round(aligned_frames * i / 4) for i in range(5)]
    return [(int(bounds[i]), int(bounds[i + 1])) for i in range(4)]


def quarter_blocks(
    quarters: Sequence[Tuple[int, int]], fps: float, block_s: float = BLOCK_S
) -> List[Tuple[int, int, int]]:
    """Split each quarter into about ``block_s``-second blocks; (start, end, quarter index), quarters never straddled."""
    blocks: List[Tuple[int, int, int]] = []
    for q, (start, end) in enumerate(quarters):
        count = max(1, int(round((end - start) / (block_s * fps))))
        edges = [start + round((end - start) * i / count) for i in range(count + 1)]
        blocks.extend((int(edges[i]), int(edges[i + 1]), q) for i in range(count) if edges[i + 1] > edges[i])
    return blocks


def _hsr_m(row: Mapping[str, Any]) -> float:
    return float(row.get("run_distance_m", 0.0)) + float(row.get("sprint_distance_m", 0.0))


def _share(hsr: float, distance: float) -> Optional[float]:
    return hsr / distance if distance > 0 else None


def _ratio(late: Optional[float], early: Optional[float]) -> Optional[float]:
    if late is None or early is None or early <= 0:
        return None
    return late / early


def _std(values: np.ndarray) -> Optional[float]:
    values = values[np.isfinite(values)]
    return float(np.std(values, ddof=1)) if values.size > 1 else None


def player_gates(
    product_row: Mapping[str, Any],
    coverage_pct: float,
    top_speed_capped: bool,
    valid_window_s: float,
    first_quarter_pct: float,
    last_quarter_pct: float,
    first_quarter_share: Optional[float],
    match_s: float = DROPOFF_MIN_MATCH_S,
) -> Dict[str, List[str]]:
    """Reason codes per metric; an empty list means the value counts. Mirrors post_game_report's player gates."""
    common = [] if _confirmed_player(product_row) else ["not_confirmed_player"]

    def coverage(metric: str) -> List[str]:
        return [] if coverage_pct >= COVERAGE_GATE_PCT[METRIC_GATES[metric]] else ["coverage_below_minimum"]

    top = common + coverage("top_speed_mps")
    if top_speed_capped:
        top.append("player_speed_cap_hit")
    if valid_window_s < MIN_SUSTAINED_SPEED_VALID_WINDOW_S:
        top.append("sustained_windows_insufficient")
    dropoff = common + coverage("late_dropoff_ratio")
    if match_s < DROPOFF_MIN_MATCH_S:
        dropoff.append("clip_too_short_for_late_match")
    if min(first_quarter_pct, last_quarter_pct) < QUARTER_MIN_OBSERVED_PCT:
        dropoff.append("quarter_coverage_below_minimum")
    if not first_quarter_share:
        dropoff.append("no_first_quarter_high_speed")
    return {
        "top_speed_mps": top,
        "accel_rate_per_10min": common + coverage("accel_rate_per_10min"),
        "late_dropoff_ratio": dropoff,
    }


def _block_arrays(gid: int, block_rows: Sequence[Mapping[int, Mapping[str, Any]]]) -> Dict[str, np.ndarray]:
    keys = {
        "top_raw": "sustained_top_speed_raw_mps",
        "valid_s": "sustained_speed_valid_window_s",
        "efforts": "accel_efforts_count",
        "observed_s": "observed_time_s",
        "distance_m": "distance_m",
    }
    out = {
        name: np.array([float(rows.get(gid, {}).get(key, 0.0)) for rows in block_rows]) for name, key in keys.items()
    }
    out["hsr_m"] = np.array([_hsr_m(rows.get(gid, {})) for rows in block_rows])
    return out


def _bootstrap(
    arrays: Mapping[str, np.ndarray], quarters_of_blocks: np.ndarray, rng: np.random.Generator, resamples: int
) -> Dict[str, Optional[float]]:
    n = arrays["observed_s"].size
    idx = rng.integers(0, n, size=(resamples, n))
    tops = np.minimum(arrays["top_raw"][idx].max(axis=1), REPORT_SPEED_CAP_MPS)
    observed = arrays["observed_s"][idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rates = np.where(observed > 0, arrays["efforts"][idx].sum(axis=1) * 600.0 / observed, np.nan)
    ratios = np.full(resamples, np.nan)
    first = np.flatnonzero(quarters_of_blocks == 0)
    last = np.flatnonzero(quarters_of_blocks == 3)
    if first.size >= 2 and last.size >= 2:
        i1 = first[rng.integers(0, first.size, size=(resamples, first.size))]
        i4 = last[rng.integers(0, last.size, size=(resamples, last.size))]
        with np.errstate(divide="ignore", invalid="ignore"):
            share1 = arrays["hsr_m"][i1].sum(axis=1) / arrays["distance_m"][i1].sum(axis=1)
            share4 = arrays["hsr_m"][i4].sum(axis=1) / arrays["distance_m"][i4].sum(axis=1)
            ratios = np.where(share1 > 0, share4 / share1, np.nan)
    return {
        "top_speed_mps": _std(tops),
        "accel_rate_per_10min": _std(rates),
        "late_dropoff_ratio": _std(ratios),
    }


def _split_half(arrays: Mapping[str, np.ndarray]) -> Dict[str, Dict[str, Optional[float]]]:
    """Odd against even blocks: two interleaved half-matches of the same player in the same match."""
    halves: Dict[str, Dict[str, Optional[float]]] = {}
    for name, select in (("even", slice(0, None, 2)), ("odd", slice(1, None, 2))):
        observed = float(arrays["observed_s"][select].sum())
        distance = float(arrays["distance_m"][select].sum())
        tops = arrays["top_raw"][select]
        halves[name] = {
            "observed_s": observed,
            "top_speed_mps": float(min(tops.max(), REPORT_SPEED_CAP_MPS)) if tops.size else None,
            "valid_window_s": float(arrays["valid_s"][select].sum()),
            "accel_rate_per_10min": float(arrays["efforts"][select].sum()) * 600.0 / observed if observed > 0 else None,
            "hsr_share": _share(float(arrays["hsr_m"][select].sum()), distance),
        }
    return halves


def sprint_profiles(
    run: RunTracks,
    *,
    block_s: Optional[float] = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    gids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Per-player sprint profile for one run: values, gate reasons, bootstrap errors and the split-half."""
    block_s = float(block_s or min(BLOCK_S, run.duration_s / MIN_BLOCKS))
    quarters = playing_quarters(run.aligned_frames, run.fps, run.breaks_s)
    blocks = quarter_blocks(quarters, run.fps, block_s)
    full = window_metrics(run, 0, run.aligned_frames)
    quarter_rows = [window_metrics(run, start, end) for start, end in quarters]
    block_rows = [window_metrics(run, start, end) for start, end, _q in blocks]
    quarters_of_blocks = np.array([q for _s, _e, q in blocks])
    quarter_s = [(end - start) / run.fps for start, end in quarters]
    wanted = sorted(full) if gids is None else [int(g) for g in gids if int(g) in full]

    players: Dict[str, Any] = {}
    for gid in wanted:
        row = full[gid]
        observed_s = float(row["observed_time_s"])
        coverage_pct = min(100.0, 100.0 * observed_s / run.duration_s) if run.duration_s > 0 else 0.0
        per_quarter = []
        for q, rows in enumerate(quarter_rows):
            q_row = rows.get(gid, {})
            q_observed = float(q_row.get("observed_time_s", 0.0))
            q_distance = float(q_row.get("distance_m", 0.0))
            per_quarter.append(
                {
                    "observed_s": q_observed,
                    "observed_pct": 100.0 * q_observed / quarter_s[q] if quarter_s[q] > 0 else 0.0,
                    "distance_m": q_distance,
                    "hsr_m": _hsr_m(q_row),
                    "hsr_share": _share(_hsr_m(q_row), q_distance),
                }
            )
        efforts = int(row["accel_efforts_count"])
        values = {
            "top_speed_mps": float(row["sustained_top_speed_mps"]),
            "accel_rate_per_10min": efforts * 600.0 / observed_s if observed_s > 0 else None,
            "late_dropoff_ratio": _ratio(per_quarter[3]["hsr_share"], per_quarter[0]["hsr_share"]),
        }
        product_row = run.product_rows.get(gid, {"global_player_id": gid})
        gates = player_gates(
            product_row,
            coverage_pct,
            bool(row["top_speed_capped"]),
            float(row["sustained_speed_valid_window_s"]),
            per_quarter[0]["observed_pct"],
            per_quarter[3]["observed_pct"],
            per_quarter[0]["hsr_share"],
            run.duration_s,
        )
        arrays = _block_arrays(gid, block_rows)
        rng = np.random.default_rng([seed, gid])
        players[str(gid)] = {
            "global_player_id": gid,
            "team_id": product_row.get("team_id"),
            "is_core_player": product_row.get("is_core_player"),
            "observed_s": observed_s,
            "coverage_pct": coverage_pct,
            "values": values,
            "accel_efforts_count": efforts,
            "top_speed_capped": bool(row["top_speed_capped"]),
            "sustained_speed_valid_window_s": float(row["sustained_speed_valid_window_s"]),
            "distance_m": float(row["distance_m"]),
            "quarters": per_quarter,
            "gate_reasons": gates,
            "counts": {metric: not reasons for metric, reasons in gates.items()},
            "bootstrap_se": _bootstrap(arrays, quarters_of_blocks, rng, resamples),
            "split_half": _split_half(arrays),
        }
    return {
        "schema": SCHEMA,
        "match_id": run.match_id,
        "run_dir": str(run.run_dir),
        "fps": run.fps,
        "aligned_frames": run.aligned_frames,
        "duration_s": run.duration_s,
        "breaks_s": list(run.breaks_s),
        "quarters_s": [[start / run.fps, end / run.fps] for start, end in quarters],
        "block_count": len(blocks),
        "calibration_status": run.calibration_status,
        "production_ready": run.production_ready,
        "policy": {
            "sustained_speed_window_s": SUSTAINED_SPEED_WINDOW_S,
            "report_speed_cap_mps": REPORT_SPEED_CAP_MPS,
            "accel_effort_threshold_mps2": ACCEL_EFFORT_THRESHOLD_MPS2,
            "accel_effort_min_duration_s": ACCEL_EFFORT_MIN_DURATION_S,
            "hsr_min_speed_mps": HSR_MIN_SPEED_MPS,
            "coverage_gate_pct": {metric: COVERAGE_GATE_PCT[gate] for metric, gate in METRIC_GATES.items()},
            "quarter_min_observed_pct": QUARTER_MIN_OBSERVED_PCT,
            "block_s": block_s,
            "bootstrap_resamples": resamples,
        },
        "players": players,
    }


def product_agreement(run: RunTracks, profiles: Mapping[str, Any]) -> Dict[str, Any]:
    """How far the recomputed whole-match numbers are from the run's own player_metrics.json (0 = same policy)."""
    diffs: Dict[str, List[float]] = defaultdict(list)
    for key, player in profiles["players"].items():
        product = run.product_rows.get(int(key))
        if not product:
            continue
        pairs = (
            ("sustained_top_speed_mps", player["values"]["top_speed_mps"]),
            ("accel_efforts_count", player["accel_efforts_count"]),
            ("distance_m", player["distance_m"]),
        )
        for name, ours in pairs:
            if product.get(name) is not None:
                diffs[name].append(abs(float(product[name]) - float(ours)))
    return {name: {"rows": len(values), "max_abs_diff": max(values)} for name, values in diffs.items() if values}


# --- linking players across matches -------------------------------------------------------------------------------


def load_player_map(path: Path) -> Dict[str, Any]:
    """``{"schema", "source", "players": {person: {match_id: global_player_id}}}``; source must say how it was made."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != PLAYER_MAP_SCHEMA:
        raise ValueError(f"{path}: schema must be {PLAYER_MAP_SCHEMA}")
    if payload.get("source") not in PLAYER_MAP_SOURCES:
        raise ValueError(f"{path}: source must be one of {PLAYER_MAP_SOURCES}")
    players = payload.get("players")
    if not isinstance(players, dict) or not players:
        raise ValueError(f"{path}: players must map each person to {{match_id: global_player_id}}")
    seen: Dict[Tuple[str, int], str] = {}
    for person, by_match in players.items():
        for match_id, gid in by_match.items():
            key = (str(match_id), int(gid))
            if key in seen:
                raise ValueError(f"{path}: {match_id} id {gid} is mapped to both {seen[key]} and {person}")
            seen[key] = person
    return payload


def member_track_ids(run_dir: Path) -> Dict[Tuple[str, int], int]:
    """(camera side, local track id) -> global id, from the run's global_track_map.csv member lists."""
    out: Dict[Tuple[str, int], int] = {}
    with (Path(run_dir) / "global_track_map.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            gid = int(row["global_player_id"])
            for side in ("left", "right"):
                for token in (row.get(f"{side}_member_track_ids") or "").split("|"):
                    if token.strip():
                        out[(side, int(token))] = gid
    return out


def identity_label_rows(pack_dir: Path, run_dir: Path, labels_json: Optional[Path] = None) -> Dict[str, Any]:
    """Name a run's rows with hand labels from ``serve_player_identity_labeler``.

    Crops are tied to the run through their camera's local track id, so this holds for any run that reused the
    pack run's detections (``run_game --reuse-detections-from``). Returns per global id its dominant labelled
    player and purity, and per labelled player, among the rows they dominate, the one with most of their sightings.
    """
    pack = json.loads((Path(pack_dir) / "pack.json").read_text(encoding="utf-8"))
    labels = json.loads((Path(labels_json or Path(pack_dir) / "labels.json")).read_text(encoding="utf-8"))
    roster = {entry["id"]: entry for entry in labels.get("roster", [])}
    members = member_track_ids(run_dir)
    by_gid: Dict[int, Counter] = defaultdict(Counter)
    unmapped = 0
    for crop in pack["crops"]:
        label = labels.get("crops", {}).get(crop["crop_id"])
        if label is None:
            continue
        track = crop.get("local_track_id")
        gid = members.get((crop["side"], int(track))) if track is not None else None
        if gid is None:
            unmapped += 1
            continue
        by_gid[gid][label] += 1
    rows: Dict[str, Any] = {}
    best: Dict[str, Tuple[int, int]] = {}
    for gid, counts in by_gid.items():
        players = {label: n for label, n in counts.items() if label in roster}
        sightings = sum(players.values())
        dominant = max(players, key=players.get) if players else None
        rows[str(gid)] = {
            "dominant_player": dominant,
            "purity": players[dominant] / sightings if dominant else None,
            "player_sightings": sightings,
            "other_sightings": sum(counts.values()) - sightings,
        }
        if dominant and players[dominant] > best.get(dominant, (0, -1))[0]:
            best[dominant] = (players[dominant], gid)
    return {
        "rows": rows,
        "players": {
            person: {"global_player_id": gid, "name": roster[person].get("name"), "team": roster[person].get("team")}
            for person, (_n, gid) in sorted(best.items())
        },
        "unmapped_labelled_crops": unmapped,
    }


# --- comparing a player with their usual ---------------------------------------------------------------------------


def compare_with_usual(history: Sequence[Mapping[str, Any]], *, z: float = CHANGE_Z) -> List[Dict[str, Any]]:
    """Each match against the mean of the same player's earlier counted matches.

    ``history`` is chronological; each entry has ``match_id``, ``value``, ``se`` and ``counts``. A change is called
    only when |change| > z x the combined standard error; otherwise it is ``within_noise``.
    """
    out: List[Dict[str, Any]] = []
    earlier: List[Mapping[str, Any]] = []
    for entry in history:
        result: Dict[str, Any] = {"match_id": entry["match_id"], "value": entry.get("value"), "se": entry.get("se")}
        if not entry.get("counts") or entry.get("value") is None:
            result["verdict"] = "not_counted"
        elif not earlier:
            result["verdict"] = "first_match"
        else:
            usual = float(np.mean([e["value"] for e in earlier]))
            ses = [e.get("se") for e in earlier]
            usual_se = math.sqrt(sum(s * s for s in ses)) / len(ses) if all(s is not None for s in ses) else None
            change = float(entry["value"]) - usual
            noise = (
                math.sqrt(entry["se"] ** 2 + usual_se**2)
                if entry.get("se") is not None and usual_se is not None
                else None
            )
            result.update({"usual": usual, "usual_se": usual_se, "change": change, "noise_se": noise})
            if noise is None or noise <= 0:
                result["verdict"] = "noise_unknown"
            else:
                result["z"] = change / noise
                result["verdict"] = (
                    "above_usual" if change > z * noise else "below_usual" if change < -z * noise else "within_noise"
                )
        if entry.get("counts") and entry.get("value") is not None:
            earlier.append(entry)
        out.append(result)
    return out


def person_histories(
    profiles_by_match: Mapping[str, Mapping[str, Any]],
    player_map: Mapping[str, Any],
    match_order: Sequence[str],
    match_errors: Optional[Mapping[str, Mapping[str, Optional[float]]]] = None,
) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """person -> metric -> chronological comparison rows.

    A value's error is its bootstrap error, raised to the match's split-half error (``match_typical_errors``) where
    that is larger, so a short sample cannot look more certain than its own test-retest says.
    """
    out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for person, by_match in player_map["players"].items():
        per_metric: Dict[str, List[Dict[str, Any]]] = {}
        for metric in METRICS:
            history = []
            for match_id in match_order:
                if match_id not in by_match or match_id not in profiles_by_match:
                    continue
                player = profiles_by_match[match_id]["players"].get(str(int(by_match[match_id])))
                if player is None:
                    history.append({"match_id": match_id, "value": None, "se": None, "counts": False})
                    continue
                errors = [player["bootstrap_se"][metric], ((match_errors or {}).get(match_id) or {}).get(metric)]
                known = [e for e in errors if e is not None]
                history.append(
                    {
                        "match_id": match_id,
                        "value": player["values"][metric],
                        "se": max(known) if known else None,
                        "bootstrap_se": player["bootstrap_se"][metric],
                        "counts": player["counts"][metric],
                        "global_player_id": int(by_match[match_id]),
                    }
                )
            per_metric[metric] = compare_with_usual(history)
        out[person] = per_metric
    return out


# --- noise floor ---------------------------------------------------------------------------------------------------


def _selected(player: Mapping[str, Any], min_label_purity: Optional[float]) -> bool:
    """Every counted row, or with ``min_label_purity`` only rows hand labels show to be one person."""
    if min_label_purity is None:
        return True
    label = player.get("identity_label") or {}
    return label.get("purity") is not None and label["purity"] >= min_label_purity


def split_half_noise(profiles: Mapping[str, Any], min_label_purity: Optional[float] = None) -> Dict[str, Any]:
    """Test-retest over counted players: odd against even blocks of the same match.

    ``half_typical_error`` is the noise of one half-match value (SD of differences / sqrt 2). Rates and shares
    average over time, so a whole match carries half_typical_error / sqrt 2. Top speed is the larger of the two
    halves' maxima, whose spread is sqrt(1 - 1/pi) of one half's for two independent normal halves.
    ``mdc95_full_match`` is the smallest change two whole matches can show above that noise (1.96 x sqrt 2 x the
    whole-match error). Unlike the block bootstrap, this also sees noise a short sample hides: resampling can never
    produce a sprint faster than one already observed.
    """
    out: Dict[str, Any] = {}
    pairs = {
        "top_speed_mps": ("top_speed_mps", "top_speed_mps"),
        "accel_rate_per_10min": ("accel_rate_per_10min", "accel_rate_per_10min"),
        "hsr_share": ("hsr_share", "top_speed_mps"),
    }
    for metric, (key, gate_metric) in pairs.items():
        a, b, full = [], [], []
        for player in profiles["players"].values():
            if not player["counts"][gate_metric] or not _selected(player, min_label_purity):
                continue
            even, odd = player["split_half"]["even"].get(key), player["split_half"]["odd"].get(key)
            if even is None or odd is None:
                continue
            a.append(even)
            b.append(odd)
            if metric == "top_speed_mps":
                full.append(player["values"]["top_speed_mps"])
        if len(a) < 3:
            out[metric] = {"players": len(a)}
            continue
        a_arr, b_arr = np.array(a), np.array(b)
        diff = a_arr - b_arr
        half_te = float(np.std(diff, ddof=1) / math.sqrt(2))
        means = (a_arr + b_arr) / 2
        between_sd = float(np.std(means, ddof=1))
        icc = _icc_consistency(a_arr, b_arr)
        full_te = half_te * (math.sqrt(1.0 - 1.0 / math.pi) if metric == "top_speed_mps" else 1.0 / math.sqrt(2))
        summary = {
            "players": len(a),
            "mean_value": float(np.mean(means)),
            "mean_diff_even_minus_odd": float(np.mean(diff)),
            "half_typical_error": half_te,
            "between_player_sd_of_half_means": between_sd,
            "icc_3_1": icc,
            "full_match_error": full_te,
            "mdc95_full_match": 1.96 * math.sqrt(2) * full_te,
        }
        if metric == "top_speed_mps":
            summary["between_player_sd_full_match"] = float(np.std(full, ddof=1))
        out[metric] = summary
    return out


def _icc_consistency(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """ICC(3,1): two-way mixed, consistency, single measure."""
    data = np.stack([a, b], axis=1)
    n, k = data.shape
    grand = data.mean()
    ss_rows = k * float(((data.mean(axis=1) - grand) ** 2).sum())
    ss_cols = n * float(((data.mean(axis=0) - grand) ** 2).sum())
    ss_total = float(((data - grand) ** 2).sum())
    ms_rows = ss_rows / (n - 1)
    ms_error = (ss_total - ss_rows - ss_cols) / ((n - 1) * (k - 1))
    denominator = ms_rows + (k - 1) * ms_error
    return float((ms_rows - ms_error) / denominator) if denominator > 0 else None


def bootstrap_noise(profiles: Mapping[str, Any], min_label_purity: Optional[float] = None) -> Dict[str, Any]:
    """Median whole-match bootstrap error over counted players, and the change two such matches need (MDC95)."""
    out: Dict[str, Any] = {}
    for metric in METRICS:
        values, ses = [], []
        for player in profiles["players"].values():
            se = player["bootstrap_se"][metric]
            if not _selected(player, min_label_purity):
                continue
            if player["counts"][metric] and se is not None and player["values"][metric] is not None:
                values.append(player["values"][metric])
                ses.append(se)
        if not ses:
            out[metric] = {"players": 0}
            continue
        median_se = float(np.median(ses))
        out[metric] = {
            "players": len(ses),
            "mean_value": float(np.mean(values)),
            "between_player_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "median_se": median_se,
            "mdc95": 1.96 * math.sqrt(2) * median_se,
        }
    return out


def _noise_blocks(match: Mapping[str, Any]) -> Tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Label-pure rows where hand labels exist, else every counted row."""
    bootstrap = match.get("bootstrap_noise_label_pure") or match["bootstrap_noise"]
    split = match.get("split_half_noise_label_pure") or match["split_half_noise"]
    return bootstrap, split


def match_typical_errors(match: Mapping[str, Any], min_players: int = 3) -> Dict[str, Optional[float]]:
    """Whole-match error per metric from the split-half (late drop-off has no split-half: None)."""
    _bootstrap, split = _noise_blocks(match)
    out: Dict[str, Optional[float]] = {}
    for metric in METRICS:
        block = split.get(metric) or {}
        out[metric] = block.get("full_match_error") if block.get("players", 0) >= min_players else None
    return out


def whole_match_noise_floor(
    matches: Mapping[str, Mapping[str, Any]], min_players: int = 3, only: Optional[Sequence[str]] = None
) -> Dict[str, Optional[float]]:
    """MDC95 per metric: the larger of the bootstrap and split-half estimates in each whole match (at least
    DROPOFF_MIN_MATCH_S), label-pure rows where labels exist; the median over matches (``only`` restricts them)."""
    floors: Dict[str, Optional[float]] = {}
    for metric in METRICS:
        mdcs = []
        for match_id, match in matches.items():
            if match["duration_s"] < DROPOFF_MIN_MATCH_S or (only and match_id not in only):
                continue
            bootstrap, split = _noise_blocks(match)
            candidates = [
                block.get("mdc95") if "mdc95" in block else block.get("mdc95_full_match")
                for block in (bootstrap.get(metric) or {}, split.get(metric) or {})
                if block.get("players", 0) >= min_players
            ]
            candidates = [c for c in candidates if c is not None]
            if candidates:
                mdcs.append(max(candidates))
        floors[metric] = float(np.median(mdcs)) if mdcs else None
    return floors


def labelled_runs_spread(
    profiles_by_match: Mapping[str, Mapping[str, Any]], label_packs: Mapping[str, Path]
) -> Dict[str, Any]:
    """Runs over the same footage (same label pack): each labelled player's values in each run, and the spread.

    The runs differ only in pipeline choices (calibration, identity settings), so the spread is the part of the
    noise those choices add; the player's row in each run is the one holding most of their labelled sightings.
    """
    by_pack: Dict[str, List[str]] = defaultdict(list)
    for match_id, pack in label_packs.items():
        if match_id in profiles_by_match:
            by_pack[str(Path(pack).resolve())].append(match_id)
    out: Dict[str, Any] = {}
    for pack, match_ids in by_pack.items():
        if len(match_ids) < 2:
            continue
        people: Dict[str, Any] = {}
        persons = set()
        for match_id in match_ids:
            persons.update(profiles_by_match[match_id]["identity_labels"]["players"])
        for person in sorted(persons):
            per_metric: Dict[str, Any] = {}
            for metric in METRICS:
                values = {}
                for match_id in match_ids:
                    info = profiles_by_match[match_id]["identity_labels"]["players"].get(person)
                    player = profiles_by_match[match_id]["players"].get(str(info["global_player_id"])) if info else None
                    values[match_id] = player["values"][metric] if player else None
                present = [v for v in values.values() if v is not None]
                per_metric[metric] = {
                    "values": values,
                    "range": (max(present) - min(present)) if len(present) > 1 else None,
                }
            people[person] = per_metric
        medians = {}
        for metric in METRICS:
            ranges = [p[metric]["range"] for p in people.values() if p[metric]["range"] is not None]
            medians[metric] = float(np.median(ranges)) if ranges else None
        out[pack] = {"runs": match_ids, "median_range": medians, "players": people}
    return out


# --- report artefacts ----------------------------------------------------------------------------------------------


def write_profiles_csv(path: Path, profiles_by_match: Mapping[str, Mapping[str, Any]]) -> None:
    header = [
        "match_id",
        "global_player_id",
        "team_id",
        "coverage_pct",
        "top_speed_mps",
        "top_speed_se",
        "top_speed_counts",
        "accel_efforts",
        "accel_rate_per_10min",
        "accel_rate_se",
        "accel_counts",
        "hsr_share_q1",
        "hsr_share_q4",
        "late_dropoff_ratio",
        "late_dropoff_se",
        "late_dropoff_counts",
    ]
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for match_id, profiles in profiles_by_match.items():
            for player in profiles["players"].values():
                if not player["is_core_player"]:
                    continue
                values, se, counts = player["values"], player["bootstrap_se"], player["counts"]
                writer.writerow(
                    [
                        match_id,
                        player["global_player_id"],
                        player["team_id"],
                        _fmt(player["coverage_pct"]),
                        _fmt(values["top_speed_mps"]),
                        _fmt(se["top_speed_mps"]),
                        counts["top_speed_mps"],
                        player["accel_efforts_count"],
                        _fmt(values["accel_rate_per_10min"]),
                        _fmt(se["accel_rate_per_10min"]),
                        counts["accel_rate_per_10min"],
                        _fmt(player["quarters"][0]["hsr_share"]),
                        _fmt(player["quarters"][3]["hsr_share"]),
                        _fmt(values["late_dropoff_ratio"]),
                        _fmt(se["late_dropoff_ratio"]),
                        counts["late_dropoff_ratio"],
                    ]
                )


def _fmt(value: Any) -> Any:
    return round(float(value), 4) if isinstance(value, (int, float)) and not isinstance(value, bool) else value


def plot_changes(
    path: Path,
    histories: Mapping[str, Mapping[str, List[Dict[str, Any]]]],
    noise_floor: Mapping[str, Optional[float]],
    *,
    title: str,
    labels: Optional[Mapping[str, str]] = None,
    typical: Optional[Mapping[str, Optional[float]]] = None,
    floor_note: str = "whole-match noise floor (MDC95)",
) -> None:
    """One panel per metric: each linked player's change against their usual with +-2 x its error, over the band of
    change a whole match cannot tell from noise. Verdict is marker shape and colour, both in the legend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ink, ink_secondary, surface, grid = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
    within, beyond, band = "#2a78d6", "#eb6834", "#dcdbd6"  # reference palette slots 1 and 2; neutral band
    names = {
        "top_speed_mps": ("Top speed", "m/s"),
        "accel_rate_per_10min": ("Hard accelerations", "per 10 observed min"),
        "late_dropoff_ratio": ("Late drop-off", "Q4 / Q1 high-speed share"),
    }
    figure, axes = plt.subplots(1, len(METRICS), figsize=(4.0 * len(METRICS), 4.3), facecolor=surface)
    for axis, metric in zip(np.atleast_1d(axes), METRICS):
        axis.set_facecolor(surface)
        rows = []
        for person, per_metric in histories.items():
            for entry in per_metric.get(metric, []):
                if "change" in entry and entry.get("noise_se") is not None:
                    rows.append(
                        ((labels or {}).get(person, person), entry["change"], entry["noise_se"], entry["verdict"])
                    )
        floor = noise_floor.get(metric)
        if floor:
            axis.axhspan(-floor, floor, color=band, linewidth=0, zorder=0)
        axis.axhline(0.0, color=ink_secondary, linewidth=0.8, zorder=1)
        for x, (_label, change, se, verdict) in enumerate(rows):
            colour, marker = (within, "o") if verdict == "within_noise" else (beyond, "D")
            axis.errorbar(
                [x],
                [change],
                yerr=[CHANGE_Z * se],
                fmt=marker,
                color=colour,
                markersize=7,
                elinewidth=1.5,
                capsize=3,
                markeredgecolor=surface,
                markeredgewidth=1.5,
                zorder=3,
            )
        axis.set_xticks(range(len(rows)))
        axis.set_xticklabels([row[0] for row in rows], rotation=30, ha="right", fontsize=8, color=ink)
        axis.set_xlim(-0.8, max(len(rows), 1) - 0.2)
        title_text, unit = names[metric]
        axis.set_title(title_text, fontsize=10, color=ink, loc="left", pad=18)
        axis.set_ylabel(f"change vs usual ({unit})", fontsize=8, color=ink_secondary)
        axis.tick_params(colors=ink_secondary, labelsize=8, length=0)
        axis.grid(axis="y", color=grid, linewidth=0.6)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(grid)
        if floor:
            base = (typical or {}).get(metric)
            share = f", {100 * floor / base:.0f}% of a typical {base:.2g}" if base else ""
            axis.text(
                0.0,
                1.02,
                f"whole-match floor ±{floor:.2g}{share}",
                transform=axis.transAxes,
                va="bottom",
                ha="left",
                fontsize=8,
                color=ink_secondary,
            )
        if not rows:
            axis.text(
                0.5,
                0.75,
                "no linked player counted\n(a 90-s clip has no late match)",
                transform=axis.transAxes,
                va="center",
                ha="center",
                fontsize=8,
                color=ink_secondary,
            )
    handles = [
        Line2D(
            [], [], marker="o", linestyle="", color=within, markersize=7, label="within noise (|change| < 2 x error)"
        ),
        Line2D([], [], marker="D", linestyle="", color=beyond, markersize=7, label="beyond noise"),
        Patch(color=band, label=floor_note),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8, labelcolor=ink)
    figure.suptitle(title, fontsize=11, color=ink, x=0.01, ha="left")
    figure.tight_layout(rect=(0, 0.06, 1, 0.95))
    figure.savefig(path, dpi=150, facecolor=surface)
    plt.close(figure)


def _named_paths(values: Sequence[str], flag: str) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for value in values or []:
        if "=" not in value:
            raise SystemExit(f"{flag} expects NAME=PATH, got {value!r}")
        name, path = value.split("=", 1)
        out[name] = Path(path)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sprint profile per player per match, compared with their usual.")
    parser.add_argument("--run", action="append", required=True, help="MATCH_ID=RUN_DIR, in chronological order.")
    parser.add_argument("--player-map", type=Path, default=None, help=f"{PLAYER_MAP_SCHEMA} JSON linking matches.")
    parser.add_argument(
        "--identity-labels",
        action="append",
        default=[],
        help="MATCH_ID=PACK_DIR: name that match's rows with hand labels (purity per row).",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--block-s", type=float, default=None, help=f"Default: min({BLOCK_S:g} s, duration / {MIN_BLOCKS})."
    )
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument(
        "--floor-matches",
        default=None,
        help="Comma-separated match ids whose whole-match noise sets the plot's noise band (default: all of them).",
    )
    parser.add_argument("--plot-title", default="Your sprints vs your usual")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    runs = _named_paths(args.run, "--run")
    label_packs = _named_paths(args.identity_labels, "--identity-labels")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    profiles_by_match: Dict[str, Dict[str, Any]] = {}
    summary: Dict[str, Any] = {"schema": SCHEMA, "matches": {}}
    for match_id, run_dir in runs.items():
        run = load_run(run_dir, match_id)
        profiles = sprint_profiles(run, block_s=args.block_s, resamples=args.resamples)
        entry: Dict[str, Any] = {
            "run_dir": str(run_dir),
            "duration_s": profiles["duration_s"],
            "breaks_s": profiles["breaks_s"],
            "calibration_status": profiles["calibration_status"],
            "production_ready": profiles["production_ready"],
            "counted_players": {m: sum(p["counts"][m] for p in profiles["players"].values()) for m in METRICS},
            "product_agreement": product_agreement(run, profiles),
            "split_half_noise": split_half_noise(profiles),
            "bootstrap_noise": bootstrap_noise(profiles),
        }
        if match_id in label_packs:
            labelled = identity_label_rows(label_packs[match_id], run_dir)
            profiles["identity_labels"] = labelled
            for key, player in profiles["players"].items():
                player["identity_label"] = labelled["rows"].get(key)
            counted = [p for p in profiles["players"].values() if p["counts"]["top_speed_mps"]]
            entry["counted_rows_one_person"] = {
                "counted_top_speed_rows": len(counted),
                "label_pure_rows": sum(_selected(p, LABEL_PURE_SHARE) for p in counted),
                "pure_share": LABEL_PURE_SHARE,
            }
            entry["split_half_noise_label_pure"] = split_half_noise(profiles, LABEL_PURE_SHARE)
            entry["bootstrap_noise_label_pure"] = bootstrap_noise(profiles, LABEL_PURE_SHARE)
        entry["typical_error_full_match"] = match_typical_errors(entry)
        profiles_by_match[match_id] = profiles
        summary["matches"][match_id] = entry
        (args.out_dir / f"profiles_{match_id}.json").write_text(json.dumps(profiles, indent=2), encoding="utf-8")
        del run
    write_profiles_csv(args.out_dir / "profiles.csv", profiles_by_match)
    if len(label_packs) > 1:
        summary["same_footage_runs"] = labelled_runs_spread(profiles_by_match, label_packs)

    if args.player_map:
        player_map = load_player_map(args.player_map)
        match_errors = {match_id: m["typical_error_full_match"] for match_id, m in summary["matches"].items()}
        histories = person_histories(profiles_by_match, player_map, list(runs), match_errors)
        summary["player_map"] = {
            "path": str(args.player_map),
            "source": player_map["source"],
            "note": player_map.get("note"),
            "confidence": player_map.get("confidence"),
        }
        summary["comparisons"] = histories
        only = [m for m in (args.floor_matches or "").split(",") if m] or None
        floors = whole_match_noise_floor(summary["matches"], only=only)
        summary["whole_match_noise_floor_mdc95"] = {"matches": only or "all whole matches", **floors}
        typical = {}
        for metric in METRICS:
            means = [
                _noise_blocks(m)[0][metric].get("mean_value")
                for match_id, m in summary["matches"].items()
                if m["duration_s"] >= DROPOFF_MIN_MATCH_S and (not only or match_id in only)
            ]
            means = [v for v in means if v is not None]
            typical[metric] = float(np.median(means)) if means else None
        summary["whole_match_typical_value"] = typical
        confidence = player_map.get("confidence") or {}
        plot_changes(
            args.out_dir / "sprints_vs_usual.png",
            {person: rows for person, rows in histories.items() if confidence.get(person) != "low"},
            floors,
            title=args.plot_title,
            labels=player_map.get("labels"),
            typical=typical,
            floor_note=f"whole-match noise floor (MDC95; {', '.join(only) if only else 'all whole matches'})",
        )
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "comparisons"}, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
