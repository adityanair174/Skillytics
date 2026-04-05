from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


def _sample_frame_indices(total_frames: int, n_samples: int = 10) -> List[int]:
    """Pick evenly spaced frame indices across the video."""
    if total_frames <= 0:
        return []
    if total_frames <= n_samples:
        return list(range(total_frames))
    step = total_frames / n_samples
    return [int(i * step) for i in range(n_samples)]


def _extract_torso_histogram(crop_bgr: np.ndarray, hue_bins: int = 30) -> np.ndarray:
    """Extract a normalized hue histogram from the upper 60% of a player crop (torso area)."""
    h, w = crop_bgr.shape[:2]
    if h < 4 or w < 4:
        return np.zeros(hue_bins, dtype=np.float32)

    # Upper 60% = torso (avoid shorts, shoes, grass at bottom)
    torso = crop_bgr[: int(h * 0.6), :]
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)

    # Mask out very dark pixels (shadows) and very bright pixels (sky/lines)
    v_channel = hsv[:, :, 2]
    s_channel = hsv[:, :, 1]
    mask = (v_channel > 30) & (v_channel < 240) & (s_channel > 20)
    mask = mask.astype(np.uint8)

    hist = cv2.calcHist([hsv], [0], mask, [hue_bins], [0, 180])
    hist = hist.flatten().astype(np.float32)

    total = hist.sum()
    if total > 0:
        hist /= total

    return hist


def _collect_player_histograms(
    detections: Dict[str, Any],
    video_path: Path,
    global_id_to_local: Dict[int, int],
    n_samples: int = 10,
    hue_bins: int = 30,
) -> Dict[int, np.ndarray]:
    """Collect average hue histograms for each global player ID from a single camera."""
    frames = detections.get("frames", [])
    total = len(frames)
    sample_indices = set(_sample_frame_indices(total, n_samples))

    # Collect local_track_id -> list of (frame_index, bbox) for sampled frames
    local_bboxes: Dict[int, List[Tuple[int, List[float]]]] = defaultdict(list)
    for frame in frames:
        fidx = int(frame.get("frame_index", -1))
        if fidx not in sample_indices:
            continue
        for track in frame.get("tracks", []):
            lid = track.get("local_track_id")
            bbox = track.get("bbox_xyxy")
            if lid is not None and bbox:
                local_bboxes[int(lid)].append((fidx, bbox))

    # Map global_id -> local_id (inverted from input)
    local_to_global = {}
    for gid, lid in global_id_to_local.items():
        if lid is not None and lid >= 0:
            local_to_global[int(lid)] = int(gid)

    # Open video and extract crops
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}

    histograms: Dict[int, List[np.ndarray]] = defaultdict(list)
    frames_needed: Dict[int, List[Tuple[int, List[float]]]] = defaultdict(list)

    for lid, entries in local_bboxes.items():
        gid = local_to_global.get(lid)
        if gid is None:
            continue
        for fidx, bbox in entries:
            frames_needed[fidx].append((gid, bbox))

    for fidx in sorted(frames_needed.keys()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame_bgr = cap.read()
        if not ok:
            continue
        fh, fw = frame_bgr.shape[:2]
        for gid, bbox in frames_needed[fidx]:
            x1 = max(0, int(bbox[0]))
            y1 = max(0, int(bbox[1]))
            x2 = min(fw, int(bbox[2]))
            y2 = min(fh, int(bbox[3]))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            crop = frame_bgr[y1:y2, x1:x2]
            hist = _extract_torso_histogram(crop, hue_bins)
            histograms[gid].append(hist)

    cap.release()

    # Average histograms per player
    averaged: Dict[int, np.ndarray] = {}
    for gid, hists in histograms.items():
        if hists:
            averaged[gid] = np.mean(hists, axis=0).astype(np.float32)

    return averaged


def detect_teams(
    left_detections: Dict[str, Any],
    right_detections: Dict[str, Any],
    left_video: Path,
    right_video: Path,
    global_track_map: List[Dict[str, Any]],
    n_samples: int = 10,
    hue_bins: int = 30,
) -> Dict[int, int]:
    """Assign each global_player_id to team 0 or 1 based on jersey color clustering.

    Returns a mapping of global_player_id -> team_id (0 or 1).
    """
    # Build global_id -> local_track_id mappings per camera
    left_gid_to_lid: Dict[int, int] = {}
    right_gid_to_lid: Dict[int, int] = {}
    for row in global_track_map:
        gid = int(row["global_player_id"])
        left_lid = row.get("left_track_id")
        right_lid = row.get("right_track_id")
        if left_lid is not None and int(left_lid) >= 0:
            left_gid_to_lid[gid] = int(left_lid)
        if right_lid is not None and int(right_lid) >= 0:
            right_gid_to_lid[gid] = int(right_lid)

    # Collect histograms from both cameras
    left_hists = _collect_player_histograms(
        left_detections, left_video, left_gid_to_lid, n_samples, hue_bins,
    )
    right_hists = _collect_player_histograms(
        right_detections, right_video, right_gid_to_lid, n_samples, hue_bins,
    )

    # Merge: prefer average of both cameras if available
    all_gids = sorted(set(left_hists.keys()) | set(right_hists.keys()))
    if not all_gids:
        return {}

    feature_matrix: List[np.ndarray] = []
    gid_order: List[int] = []

    for gid in all_gids:
        hists = []
        if gid in left_hists:
            hists.append(left_hists[gid])
        if gid in right_hists:
            hists.append(right_hists[gid])
        if hists:
            feature_matrix.append(np.mean(hists, axis=0).astype(np.float32))
            gid_order.append(gid)

    if len(gid_order) < 2:
        return {gid: 0 for gid in gid_order}

    # K-means clustering into 2 teams
    data = np.stack(feature_matrix, axis=0).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, labels, _ = cv2.kmeans(data, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    labels = labels.flatten()

    return {gid: int(labels[i]) for i, gid in enumerate(gid_order)}
