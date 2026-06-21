from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

SUPPORTED_FRAME_STATUSES = {"labeled", "todo"}
SUPPORTED_PLAYER_VISIBILITIES = {"visible", "occluded", "out_of_frame", "todo"}
SUPPORTED_PREDICTION_ID_FIELDS = {"local_track_id", "global_player_id"}


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _prediction_identity_id(prediction: Dict[str, Any], prediction_id_field: str) -> int:
    field = str(prediction_id_field)
    if field not in SUPPORTED_PREDICTION_ID_FIELDS:
        raise ValueError(
            f"Unsupported prediction_id_field={field!r}. "
            f"Expected one of: {', '.join(sorted(SUPPORTED_PREDICTION_ID_FIELDS))}"
        )
    return _safe_int(prediction.get(field), -1)


def _stats(values: Iterable[float]) -> Dict[str, float]:
    seq = sorted(float(v) for v in values)
    if not seq:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p10": 0.0,
            "p90": 0.0,
        }

    n = len(seq)

    def pct(p: float) -> float:
        idx = int(round((n - 1) * p))
        idx = max(0, min(n - 1, idx))
        return float(seq[idx])

    return {
        "count": int(n),
        "mean": float(sum(seq) / n),
        "median": float(median(seq)),
        "min": float(seq[0]),
        "max": float(seq[-1]),
        "p10": pct(0.10),
        "p90": pct(0.90),
    }


def _bbox_xyxy(value: Any, *, context: str) -> np.ndarray:
    bbox = np.asarray(value, dtype=np.float32)
    if bbox.shape != (4,):
        raise ValueError(f"{context} bbox_xyxy must contain exactly 4 values.")
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError(f"{context} bbox_xyxy must have positive width and height.")
    return bbox


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _consecutive_run_lengths(indices: List[int]) -> List[int]:
    if not indices:
        return []
    out: List[int] = []
    run = 1
    prev = int(indices[0])
    for idx in indices[1:]:
        idx = int(idx)
        if idx == prev + 1:
            run += 1
        else:
            out.append(int(run))
            run = 1
        prev = idx
    out.append(int(run))
    return out


def _consecutive_windows(indices: List[int], fps: float) -> List[Dict[str, Any]]:
    if not indices:
        return []
    windows: List[Dict[str, Any]] = []
    run_start = int(indices[0])
    run_end = int(indices[0])
    for raw_idx in indices[1:]:
        idx = int(raw_idx)
        if idx == run_end + 1:
            run_end = idx
            continue
        windows.append(_window_payload(run_start, run_end, fps))
        run_start = idx
        run_end = idx
    windows.append(_window_payload(run_start, run_end, fps))
    windows.sort(
        key=lambda row: (
            -int(row["length_labeled_frames"]),
            int(row["start_frame_index"]),
        )
    )
    return windows


def _window_payload(start: int, end: int, fps: float) -> Dict[str, Any]:
    length = int(end) - int(start) + 1
    return {
        "start_frame_index": int(start),
        "end_frame_index": int(end),
        "length_labeled_frames": int(length),
        "start_sec": float(start / fps) if fps > 0 else 0.0,
        "end_sec": float(end / fps) if fps > 0 else 0.0,
        "duration_sec": float(length / fps) if fps > 0 else 0.0,
    }


def _load_detection_frames(
    detections_json: Path,
    *,
    score_min: Optional[float] = None,
) -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[str, Any]]:
    with detections_json.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    frames_payload = payload.get("frames")
    if not isinstance(frames_payload, list):
        raise ValueError(f"Detections JSON must contain a 'frames' list: {detections_json}")

    frames: Dict[int, List[Dict[str, Any]]] = {}
    for frame in frames_payload:
        if not isinstance(frame, dict):
            raise ValueError(f"Detection frame entry must be an object: {frame!r}")
        frame_index = _safe_int(frame.get("frame_index"), -1)
        if frame_index < 0:
            raise ValueError(f"Detection frame missing valid frame_index: {frame!r}")

        person_tracks: List[Dict[str, Any]] = []
        for raw_track in frame.get("tracks", []):
            if not isinstance(raw_track, dict):
                continue
            if str(raw_track.get("class_name", "")).lower() != "person":
                continue
            score = _safe_float(raw_track.get("score"), 0.0)
            if score_min is not None and score < float(score_min):
                continue
            bbox_value = raw_track.get("bbox_xyxy")
            if bbox_value is None:
                continue
            bbox = _bbox_xyxy(
                bbox_value,
                context=f"detection frame_index={frame_index}",
            )
            person_tracks.append(
                {
                    "frame_index": int(frame_index),
                    "local_track_id": _safe_int(raw_track.get("local_track_id"), -1),
                    "global_player_id": raw_track.get("global_player_id"),
                    "score": score,
                    "bbox_xyxy": bbox,
                    "raw": raw_track,
                }
            )
        frames[int(frame_index)] = person_tracks

    return frames, dict(payload.get("video_meta", {}))


def _load_gt_frames(gt_json: Path) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
    with gt_json.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    frames_payload = payload.get("frames")
    if not isinstance(frames_payload, list):
        raise ValueError(f"GT JSON must contain a 'frames' list: {gt_json}")

    gt_frames: Dict[int, Dict[str, Any]] = {}
    for item in frames_payload:
        if not isinstance(item, dict):
            raise ValueError(f"GT frame entry must be an object: {item!r}")
        frame_index = _safe_int(item.get("frame_index"), -1)
        if frame_index < 0:
            raise ValueError(f"GT frame entry missing valid frame_index: {item!r}")
        if frame_index in gt_frames:
            raise ValueError(f"Duplicate GT label for frame_index={frame_index}")

        status = str(item.get("status", "labeled")).strip().lower()
        if status not in SUPPORTED_FRAME_STATUSES:
            raise ValueError(
                f"Invalid frame status '{status}' for frame_index={frame_index}. "
                f"Expected one of: {', '.join(sorted(SUPPORTED_FRAME_STATUSES))}"
            )

        players_payload = item.get("players", [])
        if not isinstance(players_payload, list):
            raise ValueError(f"GT frame players must be a list for frame_index={frame_index}")

        players: List[Dict[str, Any]] = []
        seen_gt_ids: set[str] = set()
        for player_idx, player in enumerate(players_payload):
            if not isinstance(player, dict):
                raise ValueError(f"GT player entry must be an object: {player!r}")
            visibility = str(player.get("visibility", "visible")).strip().lower()
            if visibility not in SUPPORTED_PLAYER_VISIBILITIES:
                raise ValueError(
                    f"Invalid player visibility '{visibility}' for frame_index={frame_index}. "
                    f"Expected one of: {', '.join(sorted(SUPPORTED_PLAYER_VISIBILITIES))}"
                )
            gt_id = str(player.get("gt_id", "")).strip()
            if visibility != "todo" and not gt_id:
                raise ValueError(f"GT player missing gt_id for frame_index={frame_index}")
            if gt_id and gt_id in seen_gt_ids:
                raise ValueError(f"Duplicate gt_id '{gt_id}' in frame_index={frame_index}")
            if gt_id:
                seen_gt_ids.add(gt_id)

            bbox = None
            if player.get("bbox_xyxy") is not None:
                bbox = _bbox_xyxy(
                    player["bbox_xyxy"],
                    context=f"GT frame_index={frame_index} player[{player_idx}]",
                )
            if visibility == "visible" and not bool(player.get("ignore", False)) and bbox is None:
                raise ValueError(
                    f"Visible GT player '{gt_id}' in frame_index={frame_index} requires bbox_xyxy."
                )

            players.append(
                {
                    "gt_id": gt_id,
                    "visibility": visibility,
                    "bbox_xyxy": bbox,
                    "ignore": bool(player.get("ignore", False)),
                    "role": str(player.get("role", "player")),
                    "notes": str(player.get("notes", "")),
                }
            )

        ignore_regions = [
            _bbox_xyxy(region, context=f"GT frame_index={frame_index} ignore_regions_xyxy")
            for region in item.get("ignore_regions_xyxy", [])
        ]
        for player in players:
            if player["ignore"] and player["bbox_xyxy"] is not None:
                ignore_regions.append(player["bbox_xyxy"])

        gt_frames[int(frame_index)] = {
            "frame_index": int(frame_index),
            "status": status,
            "players": players,
            "ignore_regions_xyxy": ignore_regions,
            "notes": str(item.get("notes", "")),
        }

    metadata = {key: value for key, value in payload.items() if key != "frames"}
    return gt_frames, metadata


def _filter_ignored_predictions(
    predictions: List[Dict[str, Any]],
    ignore_regions: List[np.ndarray],
    ignore_overlap_threshold: float,
) -> Tuple[List[Dict[str, Any]], int]:
    if not ignore_regions:
        return predictions, 0

    kept: List[Dict[str, Any]] = []
    ignored_count = 0
    for pred in predictions:
        bbox = np.asarray(pred["bbox_xyxy"], dtype=np.float32)
        if any(_iou_xyxy(bbox, region) >= ignore_overlap_threshold for region in ignore_regions):
            ignored_count += 1
            continue
        kept.append(pred)
    return kept, ignored_count


def _match_frame(
    gt_players: List[Dict[str, Any]],
    predictions: List[Dict[str, Any]],
    iou_threshold: float,
    prediction_id_field: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    pairs: List[Tuple[float, int, int]] = []
    for gt_idx, gt in enumerate(gt_players):
        gt_bbox = np.asarray(gt["bbox_xyxy"], dtype=np.float32)
        for pred_idx, pred in enumerate(predictions):
            pred_bbox = np.asarray(pred["bbox_xyxy"], dtype=np.float32)
            iou = _iou_xyxy(gt_bbox, pred_bbox)
            if iou >= float(iou_threshold):
                pairs.append((float(iou), gt_idx, pred_idx))

    pairs.sort(key=lambda row: row[0], reverse=True)
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matches: List[Dict[str, Any]] = []

    for iou, gt_idx, pred_idx in pairs:
        if gt_idx in used_gt or pred_idx in used_pred:
            continue
        used_gt.add(gt_idx)
        used_pred.add(pred_idx)
        gt = gt_players[gt_idx]
        pred = predictions[pred_idx]
        matches.append(
            {
                "gt_id": str(gt["gt_id"]),
                "pred_track_id": _prediction_identity_id(pred, prediction_id_field),
                "pred_local_track_id": int(pred.get("local_track_id", -1)),
                "pred_global_player_id": pred.get("global_player_id"),
                "frame_index": int(pred["frame_index"]),
                "iou": float(iou),
                "score": float(pred.get("score", 0.0)),
            }
        )

    missed = [gt for idx, gt in enumerate(gt_players) if idx not in used_gt]
    false_positives = [pred for idx, pred in enumerate(predictions) if idx not in used_pred]
    return matches, missed, false_positives


def _identity_summary(
    matches: List[Dict[str, Any]],
    visible_gt_count: int,
) -> Dict[str, Any]:
    by_gt: Dict[str, List[Dict[str, Any]]] = {}
    pair_counts: Counter[Tuple[str, int]] = Counter()
    valid_identity_matches = 0

    for match in matches:
        gt_id = str(match["gt_id"])
        pred_id = int(match.get("pred_track_id", -1))
        by_gt.setdefault(gt_id, []).append(match)
        if pred_id >= 0:
            pair_counts[(gt_id, pred_id)] += 1
            valid_identity_matches += 1

    player_rows: List[Dict[str, Any]] = []
    id_switches_total = 0
    fragmentation_total = 0
    dominant_shares: List[float] = []

    for gt_id, rows in sorted(by_gt.items()):
        ordered = sorted(rows, key=lambda row: int(row["frame_index"]))
        pred_ids = [int(row["pred_track_id"]) for row in ordered if int(row["pred_track_id"]) >= 0]
        unique_pred_ids = sorted(set(pred_ids))
        id_switches = 0
        prev_pred_id: Optional[int] = None
        for pred_id in pred_ids:
            if prev_pred_id is not None and pred_id != prev_pred_id:
                id_switches += 1
            prev_pred_id = pred_id

        counts = Counter(pred_ids)
        dominant_pred_id = None
        dominant_share = 0.0
        if counts:
            dominant_pred_id, dominant_count = counts.most_common(1)[0]
            dominant_share = float(dominant_count / len(pred_ids))
            dominant_shares.append(dominant_share)

        fragmentation = max(0, len(unique_pred_ids) - 1)
        id_switches_total += int(id_switches)
        fragmentation_total += int(fragmentation)
        player_rows.append(
            {
                "gt_id": gt_id,
                "matched_frame_count": int(len(ordered)),
                "identity_evaluable_frame_count": int(len(pred_ids)),
                "unique_pred_track_ids": unique_pred_ids,
                "dominant_pred_track_id": int(dominant_pred_id) if dominant_pred_id is not None else None,
                "dominant_track_share": float(dominant_share),
                "id_switches": int(id_switches),
                "fragmentation_count": int(fragmentation),
            }
        )

    assigned_gt: set[str] = set()
    assigned_pred: set[int] = set()
    greedy_pairs: List[Dict[str, Any]] = []
    idtp = 0
    for (gt_id, pred_id), count in sorted(pair_counts.items(), key=lambda row: (-row[1], row[0][0], row[0][1])):
        if gt_id in assigned_gt or pred_id in assigned_pred:
            continue
        assigned_gt.add(gt_id)
        assigned_pred.add(pred_id)
        idtp += int(count)
        greedy_pairs.append(
            {
                "gt_id": str(gt_id),
                "pred_track_id": int(pred_id),
                "matched_frames": int(count),
            }
        )

    idfp = max(0, int(valid_identity_matches) - int(idtp))
    idfn = max(0, int(visible_gt_count) - int(idtp))
    id_precision = float(idtp / valid_identity_matches) if valid_identity_matches else 0.0
    id_recall = float(idtp / visible_gt_count) if visible_gt_count else 0.0
    idf1 = (
        float(2.0 * id_precision * id_recall / (id_precision + id_recall))
        if (id_precision + id_recall) > 0
        else 0.0
    )

    return {
        "matched_detection_count": int(len(matches)),
        "identity_evaluable_match_count": int(valid_identity_matches),
        "gt_id_count_with_matches": int(len(by_gt)),
        "pred_track_id_count_with_matches": int(len({pred_id for _gt, pred_id in pair_counts})),
        "id_switches_total": int(id_switches_total),
        "fragmentation_count_total": int(fragmentation_total),
        "mean_dominant_track_share": float(sum(dominant_shares) / len(dominant_shares)) if dominant_shares else 0.0,
        "identity_assignment_approx": {
            "idtp": int(idtp),
            "idfp": int(idfp),
            "idfn": int(idfn),
            "id_precision": id_precision,
            "id_recall": id_recall,
            "idf1": idf1,
            "greedy_pairs": greedy_pairs,
            "notes": (
                "Approximate IDF1 from greedy GT/pred track assignment; "
                "use TrackEval for formal MOTChallenge metrics."
            ),
        },
        "players": player_rows,
    }


def evaluate_run(
    detections_json: Path,
    gt_json: Path,
    *,
    iou_threshold: float = 0.5,
    score_min: Optional[float] = None,
    ignore_overlap_threshold: float = 0.5,
    prediction_id_field: str = "local_track_id",
) -> Dict[str, Any]:
    if prediction_id_field not in SUPPORTED_PREDICTION_ID_FIELDS:
        raise ValueError(
            f"Unsupported prediction_id_field={prediction_id_field!r}. "
            f"Expected one of: {', '.join(sorted(SUPPORTED_PREDICTION_ID_FIELDS))}"
        )
    detections_by_frame, video_meta = _load_detection_frames(detections_json, score_min=score_min)
    gt_frames, gt_metadata = _load_gt_frames(gt_json)

    fps = _safe_float(video_meta.get("fps"), _safe_float(gt_metadata.get("fps"), 30.0))
    labeled_frames = [
        frame
        for frame in sorted(gt_frames.values(), key=lambda row: int(row["frame_index"]))
        if str(frame["status"]) == "labeled"
    ]
    skipped_count = len(gt_frames) - len(labeled_frames)

    matches_all: List[Dict[str, Any]] = []
    missed_all: List[Dict[str, Any]] = []
    false_positive_count = 0
    ignored_prediction_count = 0
    ious: List[float] = []
    score_values: List[float] = []
    visible_counts_by_gt: Counter[str] = Counter()
    matched_counts_by_gt: Counter[str] = Counter()
    miss_indices_by_gt: Dict[str, List[int]] = {}
    false_positive_frame_indices: List[int] = []

    visibility_counts: Counter[str] = Counter()
    predicted_person_count = 0

    for frame in labeled_frames:
        frame_index = int(frame["frame_index"])
        players = list(frame.get("players", []))
        for player in players:
            visibility_counts[str(player["visibility"])] += 1

        visible_players = [
            player
            for player in players
            if str(player["visibility"]) == "visible" and not bool(player.get("ignore", False))
        ]
        for player in visible_players:
            visible_counts_by_gt[str(player["gt_id"])] += 1

        predictions = list(detections_by_frame.get(frame_index, []))
        predictions, ignored_count = _filter_ignored_predictions(
            predictions,
            list(frame.get("ignore_regions_xyxy", [])),
            ignore_overlap_threshold=float(ignore_overlap_threshold),
        )
        ignored_prediction_count += int(ignored_count)
        predicted_person_count += int(len(predictions))

        matches, missed, false_positives = _match_frame(
            visible_players,
            predictions,
            iou_threshold=float(iou_threshold),
            prediction_id_field=str(prediction_id_field),
        )
        matches_all.extend(matches)
        for match in matches:
            ious.append(float(match["iou"]))
            score_values.append(float(match["score"]))
            matched_counts_by_gt[str(match["gt_id"])] += 1

        for player in missed:
            miss_record = {
                "frame_index": frame_index,
                "gt_id": str(player["gt_id"]),
                "bbox_xyxy": [float(v) for v in np.asarray(player["bbox_xyxy"], dtype=np.float32)],
            }
            missed_all.append(miss_record)
            miss_indices_by_gt.setdefault(str(player["gt_id"]), []).append(frame_index)

        false_positive_count += int(len(false_positives))
        if false_positives:
            false_positive_frame_indices.append(frame_index)

    visible_gt_count = int(sum(visible_counts_by_gt.values()))
    true_positive_count = int(len(matches_all))
    false_negative_count = int(len(missed_all))
    precision = (
        float(true_positive_count / (true_positive_count + false_positive_count))
        if (true_positive_count + false_positive_count) > 0
        else 0.0
    )
    recall = float(true_positive_count / visible_gt_count) if visible_gt_count else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    miss_windows_by_gt: List[Dict[str, Any]] = []
    longest_miss_by_gt: Dict[str, int] = {}
    for gt_id, indices in sorted(miss_indices_by_gt.items()):
        unique_indices = sorted(set(int(idx) for idx in indices))
        windows = _consecutive_windows(unique_indices, fps=fps)
        longest = int(windows[0]["length_labeled_frames"]) if windows else 0
        longest_miss_by_gt[gt_id] = longest
        for window in windows:
            miss_windows_by_gt.append({"gt_id": gt_id, **window})
    miss_windows_by_gt.sort(
        key=lambda row: (
            -int(row["length_labeled_frames"]),
            str(row["gt_id"]),
            int(row["start_frame_index"]),
        )
    )

    identity = _identity_summary(matches_all, visible_gt_count=visible_gt_count)
    gt_rows = []
    for gt_id in sorted(visible_counts_by_gt):
        visible_count = int(visible_counts_by_gt[gt_id])
        matched_count = int(matched_counts_by_gt.get(gt_id, 0))
        gt_rows.append(
            {
                "gt_id": gt_id,
                "visible_frame_count": visible_count,
                "matched_frame_count": matched_count,
                "recall": float(matched_count / visible_count) if visible_count else 0.0,
                "longest_miss_streak_labeled_frames": int(longest_miss_by_gt.get(gt_id, 0)),
            }
        )

    report = {
        "detections_json": str(detections_json),
        "gt_json": str(gt_json),
        "settings": {
            "iou_threshold": float(iou_threshold),
            "score_min": float(score_min) if score_min is not None else None,
            "ignore_overlap_threshold": float(ignore_overlap_threshold),
            "prediction_id_field": str(prediction_id_field),
        },
        "tracker_info": {
            "fps": float(fps),
            "video_meta": video_meta,
        },
        "gt_info": {
            "frame_entry_count_total": int(len(gt_frames)),
            "evaluated_frame_count": int(len(labeled_frames)),
            "skipped_frame_count": int(skipped_count),
            "visibility_counts": dict(visibility_counts),
            "visible_gt_player_frames": int(visible_gt_count),
            "gt_id_count": int(len(visible_counts_by_gt)),
            "metadata": gt_metadata,
        },
        "detection_metrics": {
            "predicted_person_count": int(predicted_person_count),
            "ignored_prediction_count": int(ignored_prediction_count),
            "true_positives": int(true_positive_count),
            "false_positives": int(false_positive_count),
            "false_negatives": int(false_negative_count),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_frame_indices_head": sorted(set(false_positive_frame_indices))[:20],
        },
        "bbox_metrics": {
            "iou_stats": _stats(ious),
            "iou_at_0_25_count": int(sum(1 for score in ious if score >= 0.25)),
            "iou_at_0_50_count": int(sum(1 for score in ious if score >= 0.50)),
            "matched_score_stats": _stats(score_values),
        },
        "identity_metrics": identity,
        "continuity_metrics": {
            "gt_rows": gt_rows,
            "missed_player_frame_count": int(false_negative_count),
            "missed_player_frame_indices_head": sorted({int(row["frame_index"]) for row in missed_all})[:20],
            "top_miss_windows": miss_windows_by_gt[:20],
            "longest_miss_streak_labeled_frames": int(
                max(_consecutive_run_lengths(sorted(set(row["frame_index"] for row in missed_all))), default=0)
            ),
        },
        "notes": {
            "scope": "Single-camera player tracking evaluation against saved detections_*_tracks.json.",
            "identity_field": f"Identity metrics use prediction field '{prediction_id_field}'.",
            "formal_mot_metrics": "Use TrackEval/HOTA once a MOTChallenge export is added.",
        },
    }
    return report


def _print_report(report: Dict[str, Any]) -> None:
    detection = report["detection_metrics"]
    identity = report["identity_metrics"]
    bbox = report["bbox_metrics"]
    print("== Player Tracking GT Eval ==")
    print(
        f"frames={report['gt_info']['evaluated_frame_count']} "
        f"visible_gt={report['gt_info']['visible_gt_player_frames']} "
        f"predictions={detection['predicted_person_count']}"
    )
    print(
        f"recall={detection['recall']:.3f} "
        f"precision={detection['precision']:.3f} "
        f"f1={detection['f1']:.3f} "
        f"fp={detection['false_positives']} "
        f"fn={detection['false_negatives']}"
    )
    print(
        f"id_switches={identity['id_switches_total']} "
        f"fragments={identity['fragmentation_count_total']} "
        f"idf1_approx={identity['identity_assignment_approx']['idf1']:.3f}"
    )
    if int(bbox["iou_stats"]["count"]) > 0:
        print(
            f"bbox_iou_mean={bbox['iou_stats']['mean']:.3f} "
            f"iou@0.50={bbox['iou_at_0_50_count']}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate saved per-camera player detections/tracks against lightweight GT labels."
    )
    parser.add_argument("--detections-json", type=Path, required=True, help="detections_left/right_tracks.json path.")
    parser.add_argument("--gt-json", type=Path, required=True, help="Player tracking GT JSON path.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional report output path.")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="Minimum IoU for GT/prediction match.")
    parser.add_argument("--score-min", type=float, default=None, help="Optional detector score floor for predictions.")
    parser.add_argument(
        "--ignore-overlap-threshold",
        type=float,
        default=0.5,
        help="IoU threshold for suppressing predictions inside ignore regions.",
    )
    parser.add_argument(
        "--prediction-id-field",
        choices=sorted(SUPPORTED_PREDICTION_ID_FIELDS),
        default="local_track_id",
        help="Prediction field to use for identity metrics.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.detections_json.exists():
        raise FileNotFoundError(f"Detections JSON not found: {args.detections_json}")
    if not args.gt_json.exists():
        raise FileNotFoundError(f"GT JSON not found: {args.gt_json}")

    report = evaluate_run(
        detections_json=args.detections_json,
        gt_json=args.gt_json,
        iou_threshold=float(args.iou_threshold),
        score_min=args.score_min,
        ignore_overlap_threshold=float(args.ignore_overlap_threshold),
        prediction_id_field=str(args.prediction_id_field),
    )
    _print_report(report)

    out_json = args.out_json or args.detections_json.with_suffix(".player_tracking_gt_eval.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
